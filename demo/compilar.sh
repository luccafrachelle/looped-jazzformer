#!/bin/sh
# Compila motor.c con zig (ZIG=ruta al ejecutable)
cd "$(dirname "$0")" && "${ZIG:-zig}" cc --target=wasm32-freestanding -mcpu=generic+simd128 -O3 -ffast-math -fno-builtin-memset -nostdlib \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,-z,stack-size=65536 -Wl,--max-memory=2147483648 -fvisibility=hidden motor.c -o ../web/motor.wasm
