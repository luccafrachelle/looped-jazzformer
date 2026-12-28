// Inferencia token a token de G8/L4/G20 en WebAssembly SIMD, sin dependencias. Matrices en int8 (una escala por
// fila, de a 4 filas intercaladas cada 16 columnas para leer de corrido), activaciones cuantizadas a 14 bits en cada producto, todo lo demás en f32. Mismas cuentas que jazzloop/model.py.
#include <stdint.h>
#include <wasm_simd128.h>
#define X __attribute__((visibility("default")))
enum { D = 768, H = 12, HD = 64, FF = 2048, V = 676, MAXB = 32 };
typedef struct { const float *esc; const int8_t *w; int filas, cols; } Mat;
typedef struct { const float *n1, *n2, *qn, *kn; Mat qkv, out, gu, down; } Bloque;
extern unsigned char __heap_base;
static uint32_t libre;
static int nb, looped, tmax;               // bloques distintos; prelude 2 + núcleo 4 + coda 2 si es looped
static Bloque B[MAXB];
static Mat adap;
static const float *emb, *n_f, *n_e, *n_h;
static float *kv, *rc, *rs;                // caché [capa][K|V][H][tmax][HD]; tablas RoPE [tmax][HD]
static float x[D], e[D], h[D], t1[2 * FF], t2[D], qkv[3 * D], cc[2 * D], y[D], sc[2064], logits[V];
static int16_t xi[2 * FF];

X void *reservar(uint32_t n) {
  if (!libre) libre = (uint32_t)&__heap_base;
  uint32_t p = (libre + 63) & ~63u, fin = p + n;
  uint32_t hay = __builtin_wasm_memory_size(0) << 16;
  if (fin > hay && __builtin_wasm_memory_grow(0, (fin - hay + 65535) >> 16) == (unsigned long)-1) return 0;
  libre = fin;
  return (void *)p;
}
static float suma(v128_t v) {
  return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
static float dot(const float *a, const float *b, int n) {
  v128_t s = wasm_f32x4_splat(0), r = s;
  for (int i = 0; i < n; i += 8) {
    s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    r = wasm_f32x4_add(r, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
  }
  return suma(wasm_f32x4_add(s, r));
}
static v128_t vexp(v128_t v) {             // exp con error relativo ~1e-7
  v = wasm_f32x4_max(wasm_f32x4_min(v, wasm_f32x4_splat(88.f)), wasm_f32x4_splat(-87.f));
  v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(v, wasm_f32x4_splat(1.44269504f)));
  v128_t f = wasm_f32x4_sub(v, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693359375f)));
  f = wasm_f32x4_add(f, wasm_f32x4_mul(n, wasm_f32x4_splat(2.12194440e-4f)));
  static const float c[] = {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f};
  v128_t p = wasm_f32x4_splat(1.f / 5040);
  for (int i = 0; i < 7; i++) p = wasm_f32x4_add(wasm_f32x4_mul(p, f), wasm_f32x4_splat(c[i]));
  return wasm_f32x4_mul(p, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23));
}
static void rms(const float *a, const float *w, float *o, int n) {
  float k = 1.f / __builtin_sqrtf(dot(a, a, n) / n + 1e-6f);
  for (int i = 0; i < n; i++) o[i] = a[i] * k * w[i];
}
static void mv(const Mat *m, const float *a, float *o) {
  int n = m->cols;
  float mx = 0;
  for (int i = 0; i < n; i++) { float b = __builtin_fabsf(a[i]); if (b > mx) mx = b; }
  if (mx == 0) { for (int r = 0; r < m->filas; r++) o[r] = 0; return; }
  float s = mx / 8191.f, inv = 8191.f / mx;
  for (int i = 0; i < n; i += 8) {
    v128_t p = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(a + i), wasm_f32x4_splat(inv))));
    v128_t q = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_f32x4_splat(inv))));
    wasm_v128_store(xi + i, wasm_i16x8_narrow_i32x4(p, q));
  }
  for (int r = 0; r < m->filas; r += 4) {
    v128_t acc[4] = {wasm_i32x4_splat(0), wasm_i32x4_splat(0), wasm_i32x4_splat(0), wasm_i32x4_splat(0)};
    const int8_t *w = m->w + r * n;
    for (int i = 0; i < n; i += 16) {
      v128_t lo = wasm_v128_load(xi + i), hi = wasm_v128_load(xi + i + 8);
#define F(j) { v128_t q = wasm_v128_load(w + 4 * i + 16 * j); \
        acc[j] = wasm_i32x4_add(acc[j], wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(q), lo), \
                                                        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(q), hi))); }
      F(0) F(1) F(2) F(3)
    }
    for (int j = 0; j < 4; j++)
      o[r + j] = (wasm_i32x4_extract_lane(acc[j], 0) + wasm_i32x4_extract_lane(acc[j], 1) +
                  wasm_i32x4_extract_lane(acc[j], 2) + wasm_i32x4_extract_lane(acc[j], 3)) * s * m->esc[r + j];
  }
}
static void rope(float *a, const float *c, const float *s) {
  float b[HD];
  for (int i = 0; i < HD / 2; i++) { b[i] = -a[i + HD / 2]; b[i + HD / 2] = a[i]; }
  for (int i = 0; i < HD; i++) a[i] = a[i] * c[i] + b[i] * s[i];
}
static void bloque(const Bloque *b, float *u, int capa, int pos) {
  const float *c = rc + pos * HD, *s = rs + pos * HD;
  rms(u, b->n1, t1, D);
  mv(&b->qkv, t1, qkv);
  float *K = kv + (uint32_t)capa * 2 * H * tmax * HD, *Vv = K + H * tmax * HD;
  for (int j = 0; j < H; j++) {
    float *q = qkv + j * HD, *kj = K + j * tmax * HD, *vj = Vv + j * tmax * HD, *kp = kj + pos * HD;
    rms(q, b->qn, q, HD); rope(q, c, s);
    rms(qkv + D + j * HD, b->kn, kp, HD); rope(kp, c, s);
    for (int i = 0; i < HD; i++) vj[pos * HD + i] = qkv[2 * D + j * HD + i];
    float mx = -1e30f;
    for (int t = 0; t <= pos; t++) { sc[t] = dot(q, kj + t * HD, HD) * .125f; if (sc[t] > mx) mx = sc[t]; }
    for (int t = 0; t <= pos; t += 4) wasm_v128_store(sc + t, vexp(wasm_f32x4_sub(wasm_v128_load(sc + t), wasm_f32x4_splat(mx))));
    float z = 0;
    for (int t = 0; t <= pos; t++) z += sc[t];
    v128_t a[HD / 4];
    for (int i = 0; i < HD / 4; i++) a[i] = wasm_f32x4_splat(0);
    for (int t = 0; t <= pos; t++) {
      v128_t p = wasm_f32x4_splat(sc[t] / z);
      for (int i = 0; i < HD / 4; i++) a[i] = wasm_f32x4_add(a[i], wasm_f32x4_mul(p, wasm_v128_load(vj + t * HD + i * 4)));
    }
    for (int i = 0; i < HD / 4; i++) wasm_v128_store(y + j * HD + i * 4, a[i]);
  }
  mv(&b->out, y, t2);
  for (int i = 0; i < D; i++) u[i] += t2[i];
  rms(u, b->n2, t2, D);
  mv(&b->gu, t2, t1);
  for (int i = 0; i < FF; i += 4) {        // SiLU(g) * u
    v128_t g = wasm_v128_load(t1 + i), si = wasm_f32x4_div(g, wasm_f32x4_add(wasm_f32x4_splat(1), vexp(wasm_f32x4_neg(g))));
    wasm_v128_store(t1 + i, wasm_f32x4_mul(si, wasm_v128_load(t1 + FF + i)));
  }
  mv(&b->down, t1, t2);
  for (int i = 0; i < D; i++) u[i] += t2[i];
}
static const float *pf(const uint8_t **p, int n) { const float *r = (const float *)*p; *p += n * 4; return r; }
static Mat pm(const uint8_t **p, int f, int c) { Mat m = {pf(p, f), (const int8_t *)*p, f, c}; *p += f * c; return m; }

// pesos: el .bin tal cual (ver exportar_web.py). Devuelve los bytes leídos, o 0 si falta memoria.
X uint32_t iniciar(const uint8_t *pesos, int n_bloques, int es_looped, int t_max, int vueltas) {
  const uint8_t *p = pesos;
  nb = n_bloques; looped = es_looped; tmax = t_max;
  emb = pf(&p, V * D); n_f = pf(&p, D);
  for (int i = 0; i < nb; i++) {
    B[i].n1 = pf(&p, D); B[i].n2 = pf(&p, D); B[i].qn = pf(&p, HD); B[i].kn = pf(&p, HD);
    B[i].qkv = pm(&p, 3 * D, D); B[i].out = pm(&p, D, D); B[i].gu = pm(&p, 2 * FF, D); B[i].down = pm(&p, D, FF);
  }
  if (looped) { adap = pm(&p, D, 2 * D); n_e = pf(&p, D); n_h = pf(&p, D); }
  int capas = looped ? 4 + 4 * vueltas : nb;
  rc = reservar(t_max * HD * 4); rs = reservar(t_max * HD * 4);
  kv = reservar((uint32_t)capas * 2 * H * t_max * HD * 4);
  return rc && rs && kv ? p - pesos : 0;
}
X float *tabla_cos(void) { return rc; }
X float *tabla_sen(void) { return rs; }

X const float *paso(int tok, int pos, int vueltas) {
  if (pos < 0 || pos >= tmax || tok < 0 || tok >= V) return 0;
  float rd = __builtin_sqrtf((float)D);
  for (int i = 0; i < D; i++) x[i] = emb[tok * D + i] * rd;
  if (!looped) {
    for (int i = 0; i < nb; i++) bloque(&B[i], x, i, pos);
  } else {
    bloque(&B[0], x, 0, pos); bloque(&B[1], x, 1, pos);
    rms(x, n_e, e, D);
    for (int i = 0; i < D; i++) h[i] = e[i];
    for (int v = 0; v < vueltas; v++) {
      for (int i = 0; i < D; i++) { cc[i] = e[i]; cc[D + i] = h[i]; }
      mv(&adap, cc, x);
      for (int i = 0; i < 4; i++) bloque(&B[2 + i], x, 4 + 4 * v + i, pos);
      rms(x, n_h, h, D);
    }
    for (int i = 0; i < D; i++) x[i] = h[i];
    bloque(&B[6], x, 2, pos); bloque(&B[7], x, 3, pos);
  }
  rms(x, n_f, t2, D);
  for (int i = 0; i < V; i++) logits[i] = dot(emb + i * D, t2, D);
  return logits;
}
