# Preregistro — jazz-looped

- Fecha: 2026-12-24T22:22:31+00:00
- Commit del código (HEAD): `84d896801726e877d6db5662b382888062181747`; `results/`, `configs/`, `src/` y `scripts/` sin cambios sin commitear.
- PLAN.md: sha256 `019fb7d1193205bc9ac09bfecf8b6b7dd143b77bf99b15394104c1dfbc5cd5a9`.
- Test se corre **una sola vez**, después de commitear este archivo y `prereg.sha256`. La guardia de la capa de datos abre los splits de test sólo si el sha256 de este archivo coincide con `prereg.sha256`.

## 1. Corridas que se evalúan en test

PRE: los 5 modelos en Aria-test. FT: 4 brazos × 3 semillas + G8-s1; SCR: las corridas elegidas y sus semillas; SCR-32: L4 y G20 × 3 semillas (enmienda de §7.5); todas en PiJAMA-test (el test con título disjunto sale de las mismas filas) y JTD. Barrido de r en test: Lr-FT (3 semillas) con r ∈ {1, 2, 3, 4, 5, 6, 8, 12, 16, 24} ∪ {r*}; L4-FT s0 con r ∈ {2, 3, 4, 5, 6, 8}. Los reinicios con media LR (`_lr2`) reemplazan a la corrida divergida (P27).

| Régimen | Corrida | Directorio | Destino real | Splits | sha256 config.yaml | Checkpoint | sha256 checkpoint |
|---|---|---|---|---|---|---|---|
| pre | pre_G8 | `runs/pre_G8` | `runs/pre_G8` | aria_test | `eee93090c997d8f4072be0a02981289dc658269d16896128138f428608eba64e` | final.pt | `5caea2a25aece346d527e6871b67206dd833cd73ff91c5a7d5cc48c6ca275679` |
| pre | pre_L4 | `runs/pre_L4` | `runs/pre_L4` | aria_test | `5b4b876bf50c02f96bf33ca84823cc0d6ad94389b562e9320443f7ab360ccc1a` | final.pt | `1199a8d70c2e72ce36e9a411015858ca92945e858c300a65503b8d609ee3b18c` |
| pre | pre_G20 | `runs/pre_G20` | `runs/pre_G20` | aria_test | `53331c4a31515adb16631b71bbb96796d86bd70f2b015510e7fd431f65849dac` | final.pt | `c14bbe2671871ee2e89fe4a177d82f258d7b3427e7fbdf3dc5d15b61ad2eca7e` |
| pre | pre_Lr | `runs/pre_Lr` | `runs/pre_Lr` | aria_test | `a19bed85cbe04605937820c0f4d4122dfe99905c7eb5d6f52cd3dede39371eb1` | final.pt | `0f419aa789fb8402f26a681b690c0c3832d693c76f8e94e80151db158352dfdc` |
| pre | pre_G8s1 | `runs/pre_G8s1` | `runs/pre_G8s1` | aria_test | `7164626ff795a21ea8f1cabdb7521b96b71ff81436352d5416c671276b4ac2d0` | final.pt | `a2a375eba99ca876d59c8aab667694691f8a39f8512b99cef93f9cd82f01637b` |
| ft | ft_G8_s0 | `runs/ft_G8_s0` | `runs/ft_G8_lr0.3_do0` | test,jtd_eval | `7edfa938988a578241eec6e4da56444ff87701a422f3cc29af2b98da310413de` | best.pt | `070794a4c0df7082fc7e893b86b7017b372bbaacdb9fabb7d6b634e909edb50f` |
| ft | ft_G8_s1 | `runs/ft_G8_s1` | `runs/ft_G8_s1` | test,jtd_eval | `7730ff9d14b1e7cce0603af1ac72a6419a7eb0910fa20e267d11f5bdc2f62127` | best.pt | `6d6057747faf223f0050d7d886cc6cc0a184fa0bac3420db0ce0d55fbcfc4af9` |
| ft | ft_G8_s2 | `runs/ft_G8_s2` | `runs/ft_G8_s2` | test,jtd_eval | `d82f442adedb13251f94764646b734ad2ce8b890b6b521e57d98bb615dde0c6c` | best.pt | `6dd30b15b8918e66e355d944fdab112e1541942f286a620eea99c0652925f2b8` |
| ft | ft_L4_s0 | `runs/ft_L4_s0` | `runs/ft_L4_lr0.3_do0` | test,jtd_eval | `e5822052cdc1a4142bc4cea82fa6fb1216b3727259e5c35a6f62ab1fafe25c92` | best.pt | `4beaec91aa48d5dfa68b4b94b6eeb8081f26a935b1be36a574522d50adba2805` |
| ft | ft_L4_s1 | `runs/ft_L4_s1` | `runs/ft_L4_s1` | test,jtd_eval | `9492148f8f7ef2b65312f2812722e076ff9fa5a48f4d6ce9e4465830faa4cac0` | best.pt | `ea5baf3f9f9c60d0d6ad881b641f868a4d58527032954ebb74c824cb76047c9e` |
| ft | ft_L4_s2 | `runs/ft_L4_s2` | `runs/ft_L4_s2` | test,jtd_eval | `97f99de9b83d5e60237caa60d61e03f65bd29c32b88d1b808483c6c68042b224` | best.pt | `9301058b5b0702673e93a73c168e37c4d56c7bcd6959db7bf56a93e8352f2755` |
| ft | ft_G20_s0 | `runs/ft_G20_s0` | `runs/ft_G20_lr0.3_do0.1` | test,jtd_eval | `4c0d67fb9ad423f3c69531a82f3ae18c80178fb785b88e98604eba5e2b4eb586` | best.pt | `88ceb731fb31d07059b446d47e0b5c9d7d6f0780ef975099c8654b3183fd3cf0` |
| ft | ft_G20_s1 | `runs/ft_G20_s1` | `runs/ft_G20_s1` | test,jtd_eval | `ed72303c6a9f62cc82f01be2c8269fcbd80824e67917029fa39336fbcf4bc3ff` | best.pt | `1cf548969242ea4d41f268f9a8effc68e3484d9d8a517ff065a350355a80a7b4` |
| ft | ft_G20_s2 | `runs/ft_G20_s2` | `runs/ft_G20_s2` | test,jtd_eval | `a8ce447f1734e8935cb511dfc2cd694edc64d9b8a52626a7336da7a59b9576d4` | best.pt | `f5086cd85e0bab762d4d46f1a0c2c4ee1ec7fae2d3ffb4abec7c760a652ca7f3` |
| ft | ft_Lr_s0 | `runs/ft_Lr_s0` | `runs/ft_Lr_lr0.3_do0` | test,jtd_eval | `8091fef5c3ed143a57c73cfd8546bf70e9bd98959dcf1cf6c4c85818aad001a6` | best.pt | `8fe7d40e0e7422b8cc493723b8958856db68ac616dd7786b6154b5260227c14a` |
| ft | ft_Lr_s1 | `runs/ft_Lr_s1` | `runs/ft_Lr_s1` | test,jtd_eval | `903f72c91c6ca03a0dd0479fb6a2b768a269842440204208a9c08d25e93820f5` | best.pt | `3979bdde2524aefa8e4849414f9bc6c6bb0727c486489d1225e1571291f5e69c` |
| ft | ft_Lr_s2 | `runs/ft_Lr_s2` | `runs/ft_Lr_s2` | test,jtd_eval | `bf9efb02c159d6200ec51fdecb6c2395c7e36a10df6df09595c8a00e983e175f` | best.pt | `3639fb83a8b4811eb053d9ea0f84e4b72bad3abde6c3d107394bbcb1ee185b60` |
| ft | ft_G8s1 | `runs/ft_G8s1` | `runs/ft_G8s1` | test,jtd_eval | `2827254aeb09ec95f556a98ed516a0effa3cb6f2c04853195738230e5c1abe6e` | best.pt | `3f9baffd9b4d7a5a3aa8942bc63e0dc2e219501d9743b51b79602de303b3b4fd` |
| scr | scr_G8_s0 | `runs/scr_G8_s0` | `runs/scr_G8_lr1_do0.1` | test,jtd_eval | `1e3f3b892da6c26730433ce6d651a034a024831db79893558ad179553a20c57b` | best.pt | `ac30157914e0c6f33a0a1e6b67eb3b5f860a2f7d627d986b3059d916cef66c21` |
| scr | scr_L4_s0 | `runs/scr_L4_s0` | `runs/scr_L4_lr1_do0.1` | test,jtd_eval | `01d0738b1345f87ec49b3ac2d5c7dca4a4e0d9dc35d22f2940cb8dfeaa4cd015` | best.pt | `1e4752d65e5b3ae6650a2123869785e66573b73920604500ba913aad5fcdb28f` |
| scr | scr_G20_s0 | `runs/scr_G20_s0` | `runs/scr_G20_lr1_do0.3` | test,jtd_eval | `f1406d099fe8e93a0376a4d0135ff5834d0f7b408485d4bb4f2bfa82269c8bf5` | best.pt | `9b7394efd2ec514e52a80168c4f74ae286cb97fe1e5bae2350127441c7bdc729` |
| scr | scr_Lr_s0 | `runs/scr_Lr_s0` | `runs/scr_Lr_lr1_do0.1` | test,jtd_eval | `87ab94a38f62b21e7c1be16cba2d4a87b9ec18e964430304ff1d202420af056e` | best.pt | `39853a01b43e4c6c75dd6f4db7cfde9959dc28752fbd246f8e392848ce22cc9a` |
| scr | scr_G20_s1 | `runs/scr_G20_s1` | `runs/scr_G20_s1` | test,jtd_eval | `22afbb00d99f3ae77f4a9eceb92ae8c96eab1981e14699c7d4dc184a9195f6fb` | best.pt | `4a639354c008f4062c59c2353c97736b997849a1cfa82a16e1952dce6f3fbb50` |
| scr | scr_G20_s2 | `runs/scr_G20_s2` | `runs/scr_G20_s2` | test,jtd_eval | `81b9af23f784f32bf206992432faa26ce3223ac79223674adff20dcf376abb2d` | best.pt | `ebe186275201b09f42a4e1d8d9d07e5989292fddbb402251ab1b428c35b80120` |
| scr | scr_L4_s1 | `runs/scr_L4_s1` | `runs/scr_L4_s1` | test,jtd_eval | `82726ab146ea7ed6778be79ba45050902158165340f5b99933007dbd7e8885fd` | best.pt | `eb632879b8295010f790bc17fdbb820e206098a7ac476ea9dc4cc6511f8f8828` |
| scr | scr_L4_s2 | `runs/scr_L4_s2` | `runs/scr_L4_s2` | test,jtd_eval | `e9415850fde9d0e100f99535055cf316646eb8232a8304153411e7c3c24dd36c` | best.pt | `bb795d14029e59d63a36d23a8a86a84cf2f55e9241db642b5c631b3abd63c715` |
| scr32 | scr32_G20_s0 | `runs/scr32_G20_s0` | `runs/scr32_G20_s0` | test,jtd_eval | `6107db9dff99b3e1dfc179225e05cf2fc89c595d08a1ea00c390dade4e732d64` | best.pt | `2267b73c6e422af793912961aa3989c5c3c9a2f6ef6fbb044dd00f45d5f5043a` |
| scr32 | scr32_G20_s1 | `runs/scr32_G20_s1` | `runs/scr32_G20_s1` | test,jtd_eval | `e58ec74927def723c7b94e660341c727f8d0ee0c8146ca886386611a231733d6` | best.pt | `c47e81e297036cf064f088055255a3431eae1f40cd3fd93751341cc889d5661b` |
| scr32 | scr32_G20_s2 | `runs/scr32_G20_s2` | `runs/scr32_G20_s2` | test,jtd_eval | `d5710ac36d300f105b4ba2e845947000920ae0c7d4c521e322407bafe374e329` | best.pt | `bae73906a294c0a11cab4201ec2462eae89303dbb0c64614d0fa1d5c928a5a5a` |
| scr32 | scr32_L4_s0 | `runs/scr32_L4_s0` | `runs/scr32_L4_s0` | test,jtd_eval | `eaaa697f85f67832e4786c49daa43fc02c6f91137c91f79819e7465b40c10569` | best.pt | `c00262670934b1b942036275f153c174a107ac2e220f13dc6a7474166b8079ca` |
| scr32 | scr32_L4_s1 | `runs/scr32_L4_s1` | `runs/scr32_L4_s1` | test,jtd_eval | `d52989e239c07d5a71a5958f14af84a808ecfbe827b4fc94d1d0b23feac157de` | best.pt | `efa97c5cd42ae5c6511dfe1e5af3af29287b51a83e490e1e41d98eee0bde87ee` |
| scr32 | scr32_L4_s2 | `runs/scr32_L4_s2` | `runs/scr32_L4_s2` | test,jtd_eval | `dd10b4c87bce6aac08045ff827df2fb40625f8d47d7e37e67bf33c7f154ba81b` | best.pt | `56fab462af43774358bcc2473b94e023eb9d25ac7a61b040b9fb3daa214c7910` |

## 2. Elecciones en val

### lr_choice.json

```json
{
  "G8": 0.0008,
  "G20": 0.0008,
  "L4": 0.0004,
  "Lr": 0.0004,
  "plan": "original"
}
```

### ft_choice.json

```json
{
  "G8": {
    "run": "ft_G8_lr0.3_do0",
    "lr": 0.00024,
    "dropout": 0.0,
    "branch_epoch": 4,
    "val_bpn": 11.904716327570194,
    "tokens_seen": 100663296
  },
  "L4": {
    "run": "ft_L4_lr0.3_do0",
    "lr": 0.00012,
    "dropout": 0.0,
    "branch_epoch": 4,
    "val_bpn": 11.742538283966018,
    "tokens_seen": 100663296
  },
  "G20": {
    "run": "ft_G20_lr0.3_do0.1",
    "lr": 0.00024,
    "dropout": 0.1,
    "branch_epoch": 4,
    "val_bpn": 11.636702118544141,
    "tokens_seen": 100663296
  },
  "Lr": {
    "run": "ft_Lr_lr0.3_do0",
    "lr": 0.00012,
    "dropout": 0.0,
    "branch_epoch": 4,
    "val_bpn": 11.780177483224998,
    "tokens_seen": 100663296
  }
}
```

### scr_choice.json

```json
{
  "G8": {
    "run": "scr_G8_lr1_do0.1",
    "lr": 0.0008,
    "dropout": 0.1,
    "branch_epoch": 16,
    "val_bpn": 12.682559789476397,
    "tokens_seen": 402653184
  },
  "L4": {
    "run": "scr_L4_lr1_do0.1",
    "lr": 0.0004,
    "dropout": 0.1,
    "branch_epoch": 16,
    "val_bpn": 12.59616300800472,
    "tokens_seen": 402653184
  },
  "G20": {
    "run": "scr_G20_lr1_do0.3",
    "lr": 0.0008,
    "dropout": 0.3,
    "branch_epoch": 16,
    "val_bpn": 12.464887545034145,
    "tokens_seen": 402653184
  },
  "Lr": {
    "run": "scr_Lr_lr1_do0.1",
    "lr": 0.0004,
    "dropout": 0.1,
    "branch_epoch": 16,
    "val_bpn": 12.626254155259351,
    "tokens_seen": 402653184
  }
}
```

### sha256 de los configs elegidos

```json
{
  "configs/ft_G8_lr0.3_do0.yaml": "e7f2be4afa420ae0d5f3e2388a1c6cb4fb15135d039a4b6b5eedad66bac2f45a",
  "configs/ft_L4_lr0.3_do0.yaml": "942d6a7f0e19a262a09cd3bf5b7dfe10bff2f18d009350f37e2145a6407b4a4e",
  "configs/ft_G20_lr0.3_do0.1.yaml": "6def81d792adc89d63741c242d195b78e5c1c3f721b1280695eb54b44723ec1f",
  "configs/ft_Lr_lr0.3_do0.yaml": "4bf0f44a0964f095d434cc613ba1a55ecafe36a5cc1705da8c8e122515145dc0",
  "configs/scr_G8_lr1_do0.1.yaml": "e722c2bf28a1134bc032768ad490392c349f2e19b82d5d996bb374860e60ef24",
  "configs/scr_L4_lr1_do0.1.yaml": "49d05eb19ddc3d8d85b42442478d28ee3f11656b7a0281607a0d867b3705ddd9",
  "configs/scr_G20_lr1_do0.3.yaml": "0cf76d8c309451e6d0641f51b1a03f023b5f3e71710f7e8bbbb83d27325385fd",
  "configs/scr_Lr_lr1_do0.1.yaml": "c4a21fae86420d255d038dd983ae2817e6239302f3f600d5bfdbcd3830dbd8a3",
  "configs/pre_G8.yaml": "85f70daf321c5186d5db64aadd29bcf166f95632cd234c0b3c648459547eb59b",
  "configs/pre_L4.yaml": "b8cd5715299ca1431a236878a8c69ec3aba31b4b859c0782fdf71680d2e07456",
  "configs/pre_G20.yaml": "da36cc5469bed1dde57a3b10beeb7ca19fac5ab64e125b5f942faad302d5ca3e",
  "configs/pre_Lr.yaml": "2fd17cbdf72a0b076de52a9531b306dbd73ca7d503c2b4fefc53083a65718f8b",
  "configs/pre_G8s1.yaml": "60fe2cd38dbe914117ee6741574987d2e60a694842657d8d570f44b5c5537c65",
  "configs/ft_G8_s1.yaml": "bc7dfda1957844fd7d4cb1c714bad064389da90c5f4f28fde47aa01f5f18479a",
  "configs/ft_G8_s2.yaml": "242c448655f27d29282881174db7bd18a8d273e04f38936bd579ab4a9c4ff042",
  "configs/ft_L4_s1.yaml": "0d4025f5ee14cfdab213f1b58e2d7bfe2ebaadcd3bba402fe44e3fb4f91b9868",
  "configs/ft_L4_s2.yaml": "a9bdfc80bbfc73b5c140fca0ddb1138cc491ba311ca89be78ca337e166b67260",
  "configs/ft_G20_s1.yaml": "5a46611764dbe3214a0c7ba176300b3ba2e101a34e10ed399316ecc3f02a84a9",
  "configs/ft_G20_s2.yaml": "9cdcb7e6f777df2f6eff9d501d98bde5c7cbc7228547b01ac779da0b56413e91",
  "configs/ft_Lr_s1.yaml": "dcda2d942fcaa0a7454a27241075a4befd63174243a35a9c66cc3ef75ea587c9",
  "configs/ft_Lr_s2.yaml": "6ee2d8c41b9274a8c652624b27da31213b74019941e2e9afaf3133375deedaa7",
  "configs/ft_G8s1.yaml": "7044465bef4c9c68260b3fcf32b0711186ecc39b95e300f75dfa3dd5dde072ae",
  "configs/scr_G20_s1.yaml": "ff4d1e7e356b5b5af3a54323b33fc47e55cd60102821608e8824ed9373613f10",
  "configs/scr_G20_s2.yaml": "171ef7d4a7dca85eadf8ae651a1753c800b415cb723608ceb634974fb57619db",
  "configs/scr_L4_s1.yaml": "8936e1942f9a8ce611ff4524104564c09a45194e29ca3f97db07c51165fceb48",
  "configs/scr_L4_s2.yaml": "18b0f3cde5fba25f6b7c0b195a1ebcab731369cc72c018539f2e640030350f79",
  "configs/scr32_G20_s0.yaml": "d32c3205f3e8d5a4595f62f4e62c4384662d7ed956421cbd7dfa6c3b0304fdfb",
  "configs/scr32_G20_s1.yaml": "25e938adac5ca9ae3bf06f0cf312ebd36e209ddd45ecca6db729005f2f798824",
  "configs/scr32_G20_s2.yaml": "7533e67fa1fa00120ddc12865e5ec6afda1b3c5367278a5d76f3288d2bdc487b",
  "configs/scr32_L4_s0.yaml": "16e41528280f64049c76bcfd3f2f5ae29c3ebc156e737801d4d044e4a7cf0980",
  "configs/scr32_L4_s1.yaml": "1638251125c3f063c76e31675d4528c39e8634dd6753ef8edcd1ace8e7d06781",
  "configs/scr32_L4_s2.yaml": "f4bf047d75bd46c573beb15c97d69ed332726da06cc0112f5fec0fbcf5d95e73"
}
```

## 3. τ* y r*

### tau.json

```json
{
  "tau_star": 0.003836547954162356,
  "mean_depth": 4.000001095538638,
  "by_type": {
    "dur": 4.0031131538915785,
    "pitch": 4.497861067343723,
    "special": 4.388278388278389,
    "time": 4.345721100834853,
    "vel": 3.2480345494771043
  },
  "huginn": {
    "5e-4": {
      "mean_depth": 5.791287838535133,
      "by_type": {
        "dur": 5.8219814789113755,
        "pitch": 6.449635755552109,
        "special": 6.054945054945055,
        "time": 6.232896029763646,
        "vel": 4.781722738813464
      }
    },
    "1e-3": {
      "mean_depth": 5.141003856661185,
      "by_type": {
        "dur": 5.165870689819388,
        "pitch": 5.7442764502426025,
        "special": 5.487179487179487,
        "time": 5.55051681330963,
        "vel": 4.215598152789457
      }
    }
  },
  "convergence": {
    "mean_depth": 3.4983828023805326,
    "by_type": {
      "dur": 3.5064099947479135,
      "pitch": 4.068051258187676,
      "special": 3.8974358974358974,
      "time": 3.9442475453243024,
      "vel": 2.5970248154286164
    }
  },
  "target_mean": 4.0,
  "run": "runs/ft_Lr_s0",
  "split": "val",
  "r_max": 16,
  "n_tokens": 2738379
}
```

### rstar.json

```json
{
  "rstar": 4,
  "bpn_by_r": {
    "1": 12.124625353605188,
    "2": 11.872341147104493,
    "3": 11.801763480626732,
    "4": 11.780170026093485,
    "5": 11.772473527416436,
    "6": 11.769271835409688,
    "7": 11.76777895283502,
    "8": 11.76702098708331,
    "9": 11.76661406475635,
    "10": 11.766329486916158,
    "11": 11.766152363221972,
    "12": 11.766027698506317,
    "16": 11.765893067129635,
    "24": 11.765883272771926
  },
  "tol": 0.002,
  "r_cap": 12,
  "run": "ft_Lr_s0"
}
```

## 4. Recurrencia (PLAN §7.6 y §11)

Criterio: bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4), en L4 o Lr. Si se dispara al final del barrido con el plan B ya usado (`plan: "none"`, `recurrence_ignored`), o al final de PRE para un brazo (`recurrence_pre.json`), H1/H2 se reportan como "el looped no usó la recurrencia" y H4/H5 como "no interpretables" para ese brazo. Estas reglas se aplican solas en la agregación.

### recurrence_check.json (fin del barrido)

```json
{
  "plan": "original",
  "passes": true,
  "recurrence_ignored": false,
  "core_norm": "pre",
  "adapter_init": "identity_e",
  "arms": {
    "L4": {
      "lr": 0.0004,
      "bpn_r1": 14.45489496241655,
      "bpn_r4": 11.279687347772791,
      "rel_gap": 0.2814978391462874,
      "wh_we_ratio": 0.22409267723560333,
      "triggered": false
    },
    "Lr": {
      "lr": 0.0004,
      "bpn_r1": 11.738414641387665,
      "bpn_r4": 11.399918385164082,
      "rel_gap": 0.02969286663175631,
      "wh_we_ratio": 0.19922174513339996,
      "triggered": false
    }
  }
}
```

### recurrence_pre.json (fin de PRE, Aria-val)

```json
{
  "L4": {
    "bpn_r1": 13.772977704254677,
    "bpn_r4": 8.776903234936503,
    "rel_gap": 0.569229754001534,
    "ignored": false
  },
  "Lr": {
    "bpn_r1": 9.284174925836686,
    "bpn_r4": 8.835954893609193,
    "rel_gap": 0.0507268357098199,
    "ignored": false
  }
}
```

### Etiquetas de interpretación resultantes

```json
{
  "L4": {
    "recurrence_ok": true,
    "h1_h2_caveat": null,
    "h4_h5": null,
    "reasons": []
  },
  "Lr": {
    "recurrence_ok": true,
    "h1_h2_caveat": null,
    "h4_h5": null,
    "reasons": []
  }
}
```

Plan B de §11: no se usó (`plan: 'original'`).

## 5. H5: etiqueta, validación de HCDF y elecciones de análisis

Etiqueta fijada en la Fase 1, antes de cualquier corrida que no sea de humo: **confirmatory** (`results/h5_mode.json`, fecha 2026-12-12T13:50:27+00:00, commit `f66a4f8aaed9e0017ccec20e34fd14d8897f65be` del 2026-12-12T13:50:27+00:00, único commit del archivo).

```json
{
  "mode": "confirmatory",
  "date": "2026-12-12T13:50:27+00:00",
  "hcdf_validation_sha256": "ce409219ff148b60ae9886f44b542caf8fe3493d9f73b5cc5134526e2bd1ffd5"
}
```

### Historia de la validación de HCDF (PLAN §8.3)

- Criterio original (v2): en JTD, tasa de picos de HCDF a ±150 ms de un downbeat ≥ 1,2× la tasa fuera de esas ventanas. Medido por el crítico en las 1.294 piezas, sin modelos: **1,028** (falló; ninguna variante llegó a 1,2).
- El criterio nuevo (contraste contra clases de altura al azar con el mismo ritmo; pasa si la cota inferior del IC 95 % por pianistas es > 0) se fijó **conociendo** el número del crítico: **+0,076 [0,054; 0,100]** (`notes/research/scripts_critic/hcdf_jtd_paired.py`). La medición no usa modelos, así que no toca ninguna comparación entre brazos.

### hcdf_validation.json (Fase 1)

```json
{
  "ratio_real": 1.0436112145599097,
  "ratio_shuffled": 0.9643685672243067,
  "contrast": 0.07924264733560293,
  "lo": 0.06066119771432437,
  "hi": 0.09821611777711566,
  "n_pieces": 1294,
  "n_pianists": 34,
  "passes": true,
  "n_shuffles": 20,
  "n_boot": 10000,
  "n_boot_dropped": 0,
  "seed": 0,
  "ratio_ge_1_2": false,
  "n_skipped": 0,
  "criterion": "lo > 0 (contrast real - mean of random pitch classes)",
  "reference": {
    "ratio_real": 1.028,
    "ratio_shuffled": 0.952,
    "contrast": 0.076,
    "lo": 0.054,
    "hi": 0.1,
    "n_pianists": 29,
    "source": "critic round 2 (N2), 2,000 bootstrap resamples"
  }
}
```

Diferencias de implementación de `validate_hcdf.py` respecto de la referencia del crítico (`notes/research/scripts_critic/hcdf_jtd_paired.py`):
- la entrada son las notas del proyecto, cuantizadas a 10 ms por `clean()` y desplazadas por `t0` (no el MIDI crudo);
- piso entero exacto para el frame de 50 ms (la referencia usa un piso en coma flotante);
- 20 realizaciones con clases de altura al azar y 10.000 remuestreos (la referencia: 1 y 2.000);
- `min_notes` se cuenta después de `clean()`.

### Elecciones de análisis de H5 (`H5_ANALYSIS_CHOICES`, copia literal)

```json
{
  "sample": "Pitch-token rows (predicted token x_{t+1} is a Pitch) of PiJAMA-test, Lr-FT seed 0, teacher forcing up to r_max = 16; e_t = min{i >= 2 : KL(p_i || p_{i-1}) < tau*}, else 16; tau* from PiJAMA-val (mean e_t = 4)",
  "attribution": "position t's statistics belong to the predicted token x_{t+1} (row abs_index = t + 1)",
  "missing": "rows with any missing regressor (e.g. no G20 per-token bits) are dropped; coverage = kept / Pitch rows is reported",
  "standardization": "z(e) and the continuous covariates are z-scored over the kept Pitch rows before the piece fixed effects are absorbed (within-piece demeaning)",
  "regressors": "z: hcdf, g20_bits, log_freq, pos, density_2s, polyphony, register; unscaled: post_silence, first_in_group, n_in_group; decile dummies of entropy and surprise at r_max (deciles within token type, so over Pitch rows here); piece fixed effects",
  "hcdf": "HCDF (50 ms frames, chroma velocity-weighted, sigma 200 ms) of the stored notes quantized to 10 ms; value = the single 50 ms frame containing the note onset",
  "onset_groups": "30 ms tolerance: a group starts at a note more than 3 ticks after the group's first onset",
  "first_in_group": "the note is the group's first in (onset, pitch) order: earliest onset, lowest pitch on ties",
  "n_in_group": "number of notes in the note's onset group",
  "post_silence": "the note's onset-group IOI (from the previous group's first onset) >= the piece's 95th percentile of group IOIs; the first group counts as 0",
  "polyphony": "notes sounding at the onset time t (onset <= t < onset + dur), the note itself included",
  "density_2s": "onsets within +-1 s of t, divided by 2 s",
  "register": "mean pitch of the onsets within +-1 s of t",
  "log_freq": "log add-one relative frequency of the token in PiJAMA-train",
  "cluster_se": "CR1 clustered by album: G/(G-1)*(N-1)/(N-K), K = non-absorbed regressors (piece FE are nested in albums and not counted); CI with t(G-1) as reference",
  "p_wcb": "wild cluster bootstrap-t, null imposed (restricted fit without hcdf), Rademacher weights per album, n_wcb = 9999, seed 0, two-sided: mean(|t*| >= |t|)",
  "placebo": "99 circular shifts of each piece's HCDF series, uniform integer frame shift in [ceil(5 s / 50 ms), T - ceil(5 s / 50 ms)] (pieces too short: uniform nonzero shift), seed 0; p_perm = (1 + #(coef_placebo >= coef_real)) / 100",
  "decision": "passes iff HCDF validation passed, coef_hcdf >= 0.05, p_wcb < 0.05 and p_perm <= 0.05; Lr ignoring recurrence -> no interpretable"
}
```

## 6. Umbrales y reglas numéricas

```json
{
  "bootstrap": {
    "n_boot": 10000,
    "seed": 0,
    "ci": "95 % percentil",
    "grupos": "álbum (PiJAMA), archivo (Aria), pianista (JTD); por pieza como secundario"
  },
  "rho_text_band": [
    0.36,
    0.53
  ],
  "rho_min_gap_se": 2.0,
  "h4": {
    "rs": [
      1,
      2,
      3,
      4,
      5,
      6,
      8,
      12
    ],
    "flat_range": [
      6,
      12
    ],
    "rel_tol": 0.005,
    "r_min": "r de menor bpn en {1,2,3,4,5,6,8,12} ∪ {r*}, r ≤ 12"
  },
  "rstar": {
    "tol": 0.002,
    "r_cap": 12
  },
  "recurrence_rel": 0.01,
  "aria_subset_heldout_score_lt": 0.08,
  "pre_noise": "|bpn(G8-FT) − bpn(G8s1-FT)| > |Δ afirmado| / 2 → no robusta al ruido de PRE",
  "h3": "IC 95 % por álbum de Δ_SCR − Δ_FT < 0 y signo negativo en las 9 combinaciones (s, s′); decide SCR-32 (enmienda de §7.5) y se reporta siempre al lado el mismo criterio con SCR a 16 épocas",
  "h5": {
    "min_coef": 0.05,
    "p_wcb_lt": 0.05,
    "p_perm_le": 0.05,
    "n_wcb": 9999,
    "n_placebo": 99
  }
}
```

Dropout (FT y SCR): sólo en las salidas de las ramas residuales (atención y MLP) de cada bloque; no hay dropout sobre las probabilidades de atención ni sobre el embedding.

## 7. Texto preregistrado de PLAN.md (copia literal)

## 3. Preguntas, hipótesis y lectura de resultados

**Definiciones**
- **Brazos:** G8, G20, L4 y Lr (§6).
- **Regímenes:**
  - **PRE**: preentrenamiento en Aria.
  - **FT**: fine-tuning en PiJAMA desde PRE.
  - **SCR**: entrenamiento desde cero sólo con PiJAMA.
- **Métrica principal:** **bpn**, bits por nota en PiJAMA-test (§8.1).
- **Ratio de recuperación:** ρ = (bpn_G8 − bpn_L4) / (bpn_G8 − bpn_G20). Mide qué fracción de la ganancia de pasar de 8 a 20 capas *distintas* recupera el looped repitiendo 4 capas.

| | Pregunta | Comparación | Hipótesis (preregistrada) | Si sale al revés |
|---|---|---|---|---|
| H0 | Control | G20 vs G8 (PRE, FT) | bpn(G20) < bpn(G8) | Bug, datos insuficientes o LR mal elegida: **no seguir** hasta entenderlo (sin este gap, ρ no está definido). |
| H1 | ¿Iterar sirve a igual parámetros? | L4 vs G8 | bpn(L4) < bpn(G8) en PRE y en FT | Si L4 ≈ G8, la recurrencia no agrega capacidad útil en música. Si al final de PRE se dispara el criterio de recurrencia (§7.6), se reporta como "el looped no usó la recurrencia", no como "iterar no sirve en música". |
| H2 | ¿Cuánto cuesta compartir pesos a igual cómputo, comparado con texto? | L4 vs G20 | Se reporta ρ con IC y se lee contra la **referencia preregistrada ρ_texto ≈ 0,43 [0,36; 0,53]** (abajo): IC por encima de 0,53 → el looped rinde más en música que en texto; por debajo de 0,36 → rinde menos; superpuesto con la banda → como en texto | ρ ≥ 1: compartir no cuesta nada en música. ρ ≈ 0: el looped no aprovecha la profundidad. |
| H3 | ¿Con pocos datos, compartir pesos regulariza? | L4 vs G20, SCR contra FT | Diferencia en diferencias: con Δ_reg = bpn(L4) − bpn(G20) en cada régimen, **Δ_SCR < Δ_FT** (§8.2). Existe aunque G20 pierda contra G8 en SCR. Descriptivo: brecha train–val y ρ_SCR | Si no, la ventaja paramétrica no se traduce en generalización con ~21M tokens de jazz (también es un resultado). |
| H4 | ¿Profundidad elástica? | Lr-FT (3 semillas, bits promediados) con r ∈ {1, 2, 3, 4, 5, 6, 8, 12} (16 y 24, descriptivos) | bpn(r=4) < bpn(r=1), y para todo r ∈ [6, 12] la cota superior del IC de [bpn(r) − bpn_mín]/bpn_mín queda < 0,5 %, con bpn_mín el mínimo sobre r ≤ 12. L4 evaluado fuera de r = 4 empeora (descriptivo) | Si empeora para r > 8, no extrapola: se reporta el r óptimo. |
| H5 | ¿Dónde "piensa más"? | Lr-FT (semilla 0), profundidad de salida por token | Al predecir la altura de las notas que caen en **movimiento tonal** (HCDF alto), la profundidad de salida es mayor, con los controles de §8.3. Exige tres cosas: que HCDF reproduzca en JTD su validación por contraste; un coeficiente estandarizado ≥ 0,05 con p < 0,05 por wild cluster bootstrap por álbum; y que supere a los placebos con HCDF desplazado (p ≤ 0,05). Lo que habla de acordes (fin de acorde, nota del acorde, notas guía) es exploratorio. **Pendiente de decisión del usuario:** confirmatoria así (recomendado) o entera exploratoria (§16) | Si la entropía lo explica todo, "pensar más" es incertidumbre genérica, no estructura musical. Si HCDF no reproduce la validación, H5 es "no interpretable". |
| H6 (descriptiva) | ¿Se nota al generar? | G20, L4, Lr@4 y Lr@r* vs reales | Sin hipótesis direccional: métricas de generación con IC | Si el looped genera peor (por ejemplo, más repeticiones), se reporta. |

**Referencia de texto para H2.** La ley de Schwethelm et al. es L = E + A(N_once + r^φ·N_rec)^−α, con φ = 0,459 [0,41; 0,53]. Con ella, L4 equivale a N_eff = 4 + 4^φ·4 ≈ 11,6 capas distintas, y ρ = (8^−α − 11,6^−α)/(8^−α − 20^−α) da 0,40–0,46 con el φ central y 0,36–0,53 recorriendo el IC de φ y α ∈ [0,1; 0,5] (cálculo del crítico, verificado). Es una referencia aproximada: la ley se ajustó en texto y con otro optimizador (MuonH).

**Dónde se mide cada afirmación:**
- PRE (H0, H1 y ρ en PRE): **Aria-test** (§4.6), después del preregistro. Aria-val sólo elige la LR y hace de compuerta en la Fase 4.
- FT y SCR (H0–H4): **PiJAMA-test**, con la robustez del test con título disjunto (§8.2).
- H5: PiJAMA-test, con τ calibrado en PiJAMA-val.
- Fuera de distribución: JTD, descriptivo.

**Lectura de magnitudes.** En texto, a 50–1000M parámetros, el looped queda 0,03–0,12 nats/token detrás del iso-FLOP:
- Schwethelm et al. (2604.21106).
- Kolokolov (2611.29704): ~0,10 nats en una RTX 5080, con 46–110M parámetros y 2B tokens.

En cambio, queda claramente adelante del iso-parámetros. Con ~3,7 tokens por nota, 0,1 nats/token ≈ 0,5 bits/nota; eso calibra qué diferencias son "grandes".

**Qué es nuevo.** No hay LMs looped modernos (prelude/núcleo/coda, profundidad aleatoria) aplicados a música. Lo más cercano es **LSTUT** (2020): un Universal Transformer de 4 pasos en MAESTRO, con NLL comparable al vanilla usando la mitad de los parámetros (p = 0,61), sin barrido de profundidad ni análisis por token. También existe una conversión looped del Anticipatory Music Transformer sin entrenar (DangerLabs). Detalle en `notes/research/02_looped_transformers.md`.

### 7.5 Desde cero sólo con jazz (SCR, Fase 5)

- Los mismos brazos con inicialización aleatoria, entrenados en PiJAMA-train con los aumentos de §5.4.
- **Schedule:** warmup de 200 pasos y ramas en las épocas {2, 4, 8, 16} (§7.4): horizontes de 2,4 a 19,2 épocas.
- **G20 y L4**, los brazos de H3: grilla LR ∈ {1×; 0,5×} la LR de PRE del brazo, por dropout ∈ {0,1; 0,3}, con semilla 0.
  - La LR de PRE se eligió para 2B tokens sin repetir datos. Con ~21M tokens y hasta 20 épocas, el óptimo puede moverse distinto en cada brazo.
  - El dropout entra porque H3 es justamente sobre sobreajuste: G20 tiene que poder regularizarse con lo que mejor le sirva.
- **Semillas 1 y 2 de G20 y L4, siempre**, con el config elegido. Su desvío es la vara del ruido de SCR, que es mayor que el de FT porque cambia la inicialización.
- **G8 y Lr:** un solo config (LR de PRE, dropout 0,1), semilla 0. Son descriptivos (ρ_SCR y Lr en SCR).
- **Brecha train–val:** al final de cada rama, bpn sobre un subconjunto fijo de 2M tokens de PiJAMA-train, sin aumentos ni dropout.

**Enmienda del 2026-12-22: SCR-32.** Se decidió después de ver PiJAMA-val y antes del preregistro y de cualquier evaluación en test.
- **Motivo:** en los 4 brazos, la rama elegida de SCR fue la última (época 16), así que el horizonte quedó corto. L4 seguía mejorando más rápido: de la época 8 a la 16 bajó de 13,37 a 12,60 en val (semilla 0), contra 12,86 a 12,47 de G20. H3 comparaba así un brazo poco entrenado con otro casi terminado.
- **Qué se corre:** `scr32_L4_s{0,1,2}` y `scr32_G20_s{0,1,2}`, desde cero, con el config ya elegido en `scr_choice.json` y ramas en las épocas {2, 4, 8, 16, 32}. La regla de parada y la elección de rama no cambian.
- **Qué decide:** H3 se decide con SCR-32. El mismo criterio con las corridas de 16 épocas se reporta siempre al lado. Si las dos lecturas difieren, se reporta que H3 depende del horizonte de entrenamiento.
- **Lo que se sabía al decidir:** en val, a 16 épocas, Δ_SCR − Δ_FT ≈ −0,007, con signos mezclados en las 9 combinaciones: H3 no se cumpliría. La extensión puede favorecer a L4, y así se declara.
- **Límites:** LR y dropout se eligieron a 16 épocas y no se vuelven a elegir. El dropout de G20 (0,3) quedó en el borde de su grilla. FT no se extiende. G8 y Lr no se extienden, así que ρ_SCR sigue siendo a 16 épocas.
- **No hay más extensiones:** si a 32 épocas la mejor rama vuelve a ser la última, se reporta como no saturado.

### 7.6 Monitores, divergencia y recurrencia (en todas las corridas)

- **Siempre:** pérdida, bpn de val, LR, norma del gradiente, tok/s, y potencia, clock y temperatura (nvidia-smi cada 30 s, a un log).
- **Looped:**
  - ‖h_i‖ medio por iteración, antes de n_h.
  - Similitud coseno media entre los estados de distintos tokens. Si tiende a 1 hay colapso (Bad Run 1 de Huginn).
  - bpn de val a r = 1, 4 y 8 (§7.1). Si dan igual, el modelo ignora la recurrencia (Bad Run 2 de Huginn).
  - ‖W_h‖_F / ‖W_e‖_F del adaptador, **sólo descriptivo**. Arranca en 0 (§6.3), pero con AdamW crece ≈ 1.000·lr aunque el gradiente sobre W_h sea ruido puro: con lr = 2e-4 llega a ≈ 0,2 al final del barrido sin que el modelo use el estado (crítica N1, simulado y verificado a mano). No sirve como criterio.
- **Criterio de "ignora la recurrencia"** (preregistrado): bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4), en L4 o en Lr. Es el diagnóstico de Huginn para su Bad Run 2, que tenía la misma perplejidad a r = 1 y a r = 32. Se aplica en tres momentos:
  - **al final del barrido**, a la LR elegida: si se dispara, se aplica el plan B de §11;
  - **durante PRE**, como aviso pasivo: si se cumple en dos evaluaciones lentas seguidas después del 25 % de los tokens, la corrida escribe `ALERT_NORECUR` y sigue. El usuario lo ve en la mirada diaria y decide si la corta;
  - **al final de PRE**, sobre Aria-val, como regla de interpretación (`aggregate.py --phase pre` lo escribe en `results/recurrence_pre.json`; el preregistro y la agregación final lo aplican solos): si se dispara, H1 y H2 se reportan como "el looped no usó la recurrencia", no como "iterar no sirve en música", y H4 y H5 pasan a "no interpretables" para ese brazo.
- **Regla de divergencia, simétrica para los 4 brazos:**
  - **Disparadores** (fuera del warmup): NaN o Inf en la pérdida (`DIVERGED`), o un pico, con la pérdida por encima de 2× su EMA (vida media de 100 pasos), tras el cual la EMA no vuelve a ≤ 1,1× su valor previo al pico en 500 pasos (`SPIKE`). Las dos cortan la corrida con código 3.
  - **Acción en PRE:** reiniciar desde cero con la mitad de la LR (el valor inferior siguiente de la grilla) y reportarlo.
  - **En el barrido**, una LR que diverge es un punto fallido de la grilla. **En FT y SCR**, un config que diverge queda fuera de la selección; si diverge una semilla 1–2, se reinicia con la mitad de la LR.
  - `run_queue` encola el reinicio sola, escribe `runs/<corrida>/ALERT` y sigue con la cola. No hay monitoreo activo: alcanza con una mirada diaria opcional a `queues/*.log`.

### 8.1 NLL (métrica principal)

- **Preparación:** cada pieza de val o test se tokeniza entera, sin aumentos, con BOS y EOS.
- **Ventanas:** de 2048 tokens con paso 1024. En la primera ventana se puntúan todos los tokens; en las siguientes, sólo los últimos 1024. Así cada token tiene ≥ 1024 tokens de contexto, salvo al comienzo de la pieza.
- **bpn** = Σ NLL (en bits) / número de notas.
  - Se descompone en bpn_tiempo + bpn_altura + bpn_velocidad + bpn_duración (+ BOS/EOS).
  - También se reportan **nats/token**, para comparar con la literatura, y **bits por segundo** de música, que no dependen de la densidad de notas.
- **Agregado:** Σ sobre piezas / Σ notas (micro-promedio). Los valores por pieza se guardan en parquet para el bootstrap.
- **Conjuntos evaluados:**
  - **PiJAMA-test**, el principal: 269 temas.
  - **PiJAMA-test con título disjunto** (~195 temas), secundario y preregistrado (§4.3).
  - **JTD**, fuera de distribución: solos de piano de trío, separados de la mezcla y más densos (13,3 notas/s). Sólo se evalúan los extractos sin match de fingerprint con PiJAMA-train. Mide si el orden entre brazos se mantiene en otro dominio de jazz.
  - **Aria-test** (~15M tokens, §4.6), sólo para los modelos PRE: ahí se miden H0 y H1 en PRE. Aria-val sólo sirve para elegir.
- **Profundidades evaluadas:**
  - Lr: r ∈ {1, 2, 3, 4, 5, 6, 8, 12, 16, 24}. 16 y 24 están fuera de lo entrenado (tope 12) y son descriptivos;
  - L4: r ∈ {2, 3, 4, 5, 6, 8}, como contraste;
  - G8 y G20 no tienen r.
- **r\*** (preregistrado): el menor r ≤ 12 cuyo bpn en PiJAMA-val (Lr-FT, semilla 0) queda a ≤ 0,2 % del mínimo sobre r ∈ {1, …, 12}. Así no sale 16 o 24 por ruido, y la generación con Lr@r* no se encarece.
- **Pisos triviales** para chequear la cordura: unigrama por tipo de token y 4-grama con suavizado (Kneser–Ney) entrenados en PiJAMA-train.

### 8.2 Estadística y preregistro

- **IC principal: bootstrap por álbum.** Las 269 piezas de test salen de 29 pares pianista–álbum, y las de un mismo álbum comparten pianista, piano, toma y transcripción: remuestrearlas como independientes achica el IC. Se remuestrean los 29 álbumes con sus piezas (10.000 remuestreos, semilla fija) para Δbpn, ρ y los contrastes de H3 y H4. El bootstrap por pieza se reporta como secundario. En Aria-test se remuestrean archivos, y en JTD, pianistas (29).
- **Qué ruido controla cada réplica** (se escribe en el preregistro):
  - las 3 semillas de FT sólo controlan el ruido de FT, porque comparten el checkpoint de PRE;
  - las 3 semillas de SCR (G20 y L4) controlan el ruido de inicialización y de datos en SCR;
  - el ruido de PRE se acota con G8-s1 (§7.3): si la diferencia en bpn entre G8 y G8-s1 después del FT supera la mitad de un Δ afirmado, ese Δ se marca "no robusto al ruido de PRE". Con n = 2 es un chequeo de cordura, no una estimación.
- **Criterio para afirmar "A < B":**
  - en FT y SCR: el IC 95 % por álbum de Δ, sobre los bits por pieza promediados entre semillas, excluye 0, **y** el signo coincide en las 3 semillas;
  - en PRE: el IC 95 % de Δ en Aria-test excluye 0, **y** el signo coincide en el subconjunto de Aria-test con `heldout_score` < 0,08 (§4.6). Si no, se reporta como "no robusta a duplicados u obras compartidas".

  Si no, se dice "no distinguible".
- **ρ (H2):** se reporta sólo si bpn_G8 − bpn_G20 > 2 errores estándar, con IC por álbum, y se lee contra la banda de texto 0,36–0,53 (§3). ρ_SCR es descriptivo.
- **H3:** con Δ_reg = bpn(L4) − bpn(G20) por pieza, promediado entre las 3 semillas de cada régimen, H3 se cumple si el IC 95 % por álbum de Δ_SCR − Δ_FT queda por debajo de 0 y el signo de Δ_SCR,s − Δ_FT,s′ es negativo en las 9 combinaciones (s, s′). Emparejar la semilla s de SCR con la s de FT sería arbitrario, porque nada las vincula (crítica N6). Desde la enmienda de §7.5, Δ_SCR es el de SCR-32; el de 16 épocas se reporta al lado.
- **H4:** bootstrap por álbum de [bpn(r) − bpn(r_mín)]/bpn(r_mín) en Lr-FT, sobre los bits por pieza promediados entre las 3 semillas; cada curva por semilla se reporta. r_mín es el r de menor bpn en {1, 2, 3, 4, 5, 6, 8, 12} ∪ {r*}, siempre ≤ 12: 16 y 24 no lo mueven. Se cumple si bpn(r=4) < bpn(r=1) con IC, y si para todo r ∈ [6, 12] la cota superior del IC queda < 0,5 %.
- **H6** es descriptiva: métricas con IC por bootstrap de prompts, sin test.
- **Solapamiento de composiciones:** cuando versiones de una obra de test aparecen en train, el NLL de ese grupo baja hasta un 30 % (2611.28765, según el informe de tokenización).
  - Regla preregistrada: una afirmación sobre H1–H3 vale sólo si el signo de Δ es el mismo en el test completo (principal) y en el test con título disjunto (robustez). Si no, se reporta como "no robusta al solapamiento de composiciones".
  - **Diagnóstico de memorización por brazo:** bpn(temas de test con título en train) − bpn(temas sin título en train), con IC por bootstrap. Si G20 gana más que L4 con los títulos conocidos, parte de su ventaja es memorización. El diagnóstico es descriptivo, porque los dos grupos de temas no son comparables en todo lo demás.
- **Preregistro antes de tocar cualquier test** (PiJAMA-test, Aria-test, JTD y los prompts de test): `results/prereg.md` con
  - los configs y checkpoints elegidos en val;
  - las hipótesis, criterios y umbrales de este documento, incluidos ρ_texto, el umbral de tamaño y el placebo de H5, la validación de HCDF y la regla de r*;
  - la historia de la validación de HCDF: el criterio original (≥ 1,2) falló en JTD con 1,028, y el contraste se fijó conociendo +0,076 [0,054; 0,100] (§8.3);
  - `results/h5_mode.json` (confirmatoria o exploratoria), fijado y commiteado al terminar la Fase 1, antes de entrenar (§16, crítica N10);
  - las reglas de recurrencia de §7.6 y §11, con `recurrence_check.json` (barrido) y `recurrence_pre.json` (final de PRE);
  - si se usó el plan B de §11, que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo;
  - τ* y r* (§8.1, §8.3);
  - la lista de corridas que se evalúan en test (§10, Fase 6);
  - el commit del código, con `results/` y `configs/` ya commiteados.

  Su sha256 se anota en el informe; es el mismo protocolo que en ijepa-sphere y gaussreg-dr. Test se corre una sola vez. **La guardia está en la capa de datos:** pedir los ids de un split de test sin el preregistro levanta un error, use el script que use.

### 8.3 Profundidad por token (H5)

**Modelo.** Lr-FT con semilla 0. Las semillas 1 y 2 repiten el análisis como robustez: se reporta si el signo y el umbral se mantienen.

**Pasada con teacher forcing.** Lr recorre PiJAMA-val y PiJAMA-test iterando hasta r_max = 16 y leyendo los logits en cada iteración (§6.3). Por token se guardan, para i = 1…16: KL(p_i ‖ p_{i−1}) (desde i = 2), NLL_i y entropía H_i.

**Profundidad de salida.** e_t(τ) = mín{i ≥ 2 : KL(p_i ‖ p_{i−1}) < τ}, o 16 si nunca se cumple.
- El τ principal, τ*, se fija en PiJAMA-val de modo que la media de e_t sea ≈ 4 (la profundidad media de entrenamiento).
- También se reportan τ = 5e-4 y τ = 1e-3, los valores de Huginn (paper y código), y la profundidad de convergencia c_t = mín{i : KL(p_16 ‖ p_i) < τ*}.
- Los umbrales no se transfieren desde texto, porque dependen del tamaño del vocabulario y de la escala de entropía.

**Atribución.** La posición t calcula p(x_{t+1}), así que e_t se atribuye al token **predicho** x_{t+1}, no al de entrada.

**Grupos de onset con tolerancia.** En la grilla de 10 ms, el jitter de la transcripción parte los acordes: la brecha entre onsets distintos consecutivos es exactamente de 10 ms en el 21–27 % de los casos y de ≤ 30 ms en el 30–39 % (medido por el crítico en Kong y en Aria). Por eso los grupos de onset del análisis usan **tolerancia de 30 ms**: entran las notas cuyo onset está a ≤ 30 ms del primero del grupo.

**Covariables del token predicho:**
- tipo (tiempo, altura, velocidad o duración);
- **entropía y sorpresa a r_max, como efectos fijos por decil**, porque la salida por KL depende de la entropía de forma no lineal;
- **pérdida de G20 en ese token** (¿es difícil para un modelo normal?);
- log-frecuencia del token en train;
- posición en la ventana;
- densidad local (notas/s en ±1 s);
- polifonía y registro;
- **`first_in_group`** (la nota es la primera, o sea la más grave, de su grupo de onset) y **`n_in_group`**. Como las notas se ordenan por altura, la primera de un grupo en un cambio armónico suele ser el bajo, que es la decisión difícil; dado el bajo, las demás notas del acorde son casi deterministas;
- **HCDF** en el onset de la nota (§8.4);
- **post-silencio**: el IOI previo es ≥ el percentil 95 de la pieza.

**Validación previa de HCDF** (condición preregistrada). HCDF no está validado en piano jazz transcrito. La v2 pedía que, en JTD, la tasa de picos de HCDF a ±150 ms de un downbeat fuera ≥ 1,2× la tasa fuera de esas ventanas. El crítico la midió en las 1.294 piezas, sin modelos (ronda 2, N2):
- da **1,028**, y ninguna variante llega a 1,2: con ventana de anticipación da 1,12, y ni un detector puramente rítmico (densidad de onsets) pasa de 1,14;
- los downbeats de JTD no están anotados a mano: son **estimados automáticamente** (`metre_auto`);
- en un trío las raíces las toca el bajo, que no está en el MIDI, y los pianistas anticipan los cambios.

Pero HCDF sí **responde a las alturas**, de forma alineada con el compás: con las alturas reales, el cociente supera al de clases de altura al azar con el mismo ritmo por **+0,076, IC 95 % [0,054; 0,100]** (bootstrap sobre 29 pianistas). Leído así, HCDF mide **movimiento tonal** y es un detector débil de cambios de acorde en este material. Por eso H5 habla de movimiento tonal, y lo que habla de acordes es exploratorio.

**Criterio nuevo** (opción (a′), pendiente de la decisión del usuario, §16). `validate_hcdf.py` repite la medición con el código del proyecto en la Fase 1:
- calcula el cociente con las alturas reales, menos la media de 20 realizaciones con clases de altura al azar (mismos onsets, duraciones y velocidades);
- calcula el IC 95 % por bootstrap sobre pianistas (10.000 remuestreos);
- pasa si la cota inferior es > 0.

Si no lo reproduce, H5 es "no interpretable". El preregistro declara que este criterio se fijó conociendo el número; la medición no usa modelos, así que no toca ninguna comparación entre brazos. Con la opción (b), H5 entera pasa a exploratoria y nada más cambia.

**Modelo primario (preregistrado).** Sobre los tokens de **altura** de PiJAMA-test: OLS de e_t estandarizado contra las covariables (las continuas, estandarizadas), con efectos fijos por pieza y errores agrupados por **álbum** (29 clusters: las piezas de un álbum comparten pianista, piano y transcripción, como en §8.2). **H5 se cumple** si se dan las tres condiciones:
1. HCDF reprodujo su validación en JTD.
2. El coeficiente estandarizado de HCDF es ≥ 0,05 y su p por **wild cluster bootstrap** por álbum es < 0,05 (Rademacher, 9.999 réplicas, con la nula impuesta; con 29 clusters, el error estándar agrupado clásico puede rechazar de más). El IC CR1 con t(28) se reporta como referencia. Con ~728k tokens de altura, cualquier residuo de confusión daría un efecto significativo; el umbral separa un efecto musical de ese residuo.
3. **Placebo por permutación:** el mismo modelo con HCDF desplazado circularmente dentro de cada pieza (99 desplazamientos aleatorios entre 5 s y L − 5 s, semilla fija). El coeficiente real tiene que superar a los placebos con p = (1 + #placebos ≥ real)/100 ≤ 0,05. El desplazamiento circular conserva la autocorrelación y el ritmo armónico de cada pieza, así que un efecto que venga sólo del suavizado aparece también en los placebos.

**Tamaño interpretable** (descriptivo): diferencia media de e_t, en vueltas, entre tokens de altura en picos de HCDF y fuera de ellos, emparejados por decil de entropía × `first_in_group`.

**Análisis secundarios:**
- post-silencio;
- tokens de tiempo;
- **¿terminó el acorde?** (exploratorio): la decisión que sigue a un token Duration (TimeShift o Pitch), con "acorde terminado" = la próxima nota está a más de 30 ms;
- nota del acorde vs fuera del acorde, con acordes estimados (exploratorio);
- **notas guía** (exploratorio, de la conversación origen): ¿e_t es mayor cuando la altura predicha es la 3.ª o la 7.ª del acorde estimado que cuando es otra nota del acorde?
- contraste con c_t.

**Validación con decodificación adaptativa real.** En 20 ventanas de test, los tokens se procesan de a uno con caché KV:
- cada token sale en su propio e_t;
- los siguientes atienden a la KV más profunda disponible (política de Huginn).

Se reportan:
- la correlación entre e_t en lockstep y en adaptativo;
- la curva bpn vs profundidad media, comparando salida adaptativa contra profundidad fija con la misma profundidad media;
- tiempo de reloj con parada real.

### §11 (filas de recurrencia y HCDF)

| Riesgo | Señal | Acción |
|---|---|---|
| El looped ignora la recurrencia | El criterio de §7.6, al final del barrido | **Un solo plan B, la receta de Huginn en el núcleo**, igual en L4 y Lr: sandwich en los bloques del núcleo, adaptador A con inicialización aleatoria y h₀ = e. Se repite su barrido con la grilla {2,5e-5; 5e-5; 1e-4; 2e-4} y la regla de borde (≈ 11,4 h). Un adaptador aleatorio solo, con pre-norm, sería la configuración del Bad Run 2, así que no se prueba aparte. **Si el plan B también falla:** se vuelve a la configuración original, sin confound con GPT; H1/H2 se reportan como "el looped no usó la recurrencia" y H4/H5 como "no interpretables". **Si se usa:** vale para todas las fases siguientes (PRE, FT, SCR y semillas), y el preregistro declara que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo. Durante PRE y al final rige §7.6. |
| HCDF no mide cambios de acorde en este material | Ya pasó: 1,028 contra el ≥ 1,2 de la v2 (§8.3) | H5 pasa a hablar de movimiento tonal, con validación por contraste, y lo de acordes queda exploratorio. Si el contraste no se reproduce en la Fase 1, H5 es "no interpretable" y el análisis de profundidad queda descriptivo. |
