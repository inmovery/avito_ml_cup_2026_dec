# Wave 1 · Track D (`tD_gbdt_full`) — Experiment Log

- **Timestamp (UTC):** `2026-12-02T02:53:16Z`
- **Seed:** `951`
- **Late val labels used:** `False` (early 7,543 feeds ONLY)
- **Feature matrix:** `89` float32 features (Variant A, strictly causal)
- **Train size:** `3,151,208` feeds / `246,745,836` rows (`max_train_feeds=None`)

## Clean Exposure Model `e_hat(pos, M)` (D-Init on train ONLY)

- Impressions: `246,745,836`, Clicks: `5,446,872`, Global CTR: `0.022075`
- Global `e_hat`: pos 0: `1.0000`, pos 1: `0.6481`, pos 2: `0.5616`, pos 5: `0.4302`, pos 10: `0.3432`, pos 20: `0.2525`, pos 50: `0.1539`, pos 100: `0.1076`, pos 150: `0.0860`, pos 200: `0.0829`, pos 250: `0.0829`

## Early Val Metrics (`src/eval_ndcg.py`, 7,543 early feeds)

| Model / Blend | W1 | not_W4 | W4 | W4_clean | M > 150 | float32 ties | Delta vs Best Single |
|---|---:|---:|---:|---:|---:|---:|---:|
| `catboost` | `0.371116` ± `0.002682` | `0.361859` | `0.494350` | `0.492047` | `0.254197` | `41` | — |
| `lightgbm` | `0.372391` ± `0.002699` | `0.363082` | `0.496315` | `0.491814` | `0.252420` | `52` | — |
| `xgboost` | `0.372819` ± `0.002692` | `0.363326` | `0.499204` | `0.495853` | `0.256613` | `43` | — |
| **Blend (5-fold D36 OOF)** | `0.372070` ± `0.002679` | `0.362638` | `0.497644` | `0.493363` | `0.255417` | `26` | `-0.000749` (z=-1.35, D36=1/5) |
| **Blend (Final `val_pred_blend`)** | `0.372713` ± `0.002689` | `0.363240` | `0.498822` | `0.495450` | `0.255697` | `29` | `-0.000107` (z=-0.21, D36=2/5) |

## Blend Weights (`per_feed_zscore`, non-negative simplex)

- Source: `d36_oof_5fold_mean`
- Final weights: `{"catboost": 0.218, "lightgbm": 0.162, "xgboost": 0.62}`
- Full early-val reference weights: `{"catboost": 0.24, "lightgbm": 0.08, "xgboost": 0.68}`
- D36 per-fold weights: `{"fold_0": {"catboost": 0.5, "lightgbm": 0.08, "xgboost": 0.42}, "fold_1": {"catboost": 0.24, "lightgbm": 0.08, "xgboost": 0.68}, "fold_2": {"catboost": 0.07, "lightgbm": 0.06, "xgboost": 0.87}, "fold_3": {"catboost": 0.15, "lightgbm": 0.55, "xgboost": 0.3}, "fold_4": {"catboost": 0.13, "lightgbm": 0.04, "xgboost": 0.83}}`

## Training Diagnostics

- **`xgboost`**: `{"model": "xgboost", "objective": "rank:ndcg", "tree_method": "hist", "device": "cuda", "used_d_init": true, "seed": 951, "num_boost_round_max": 3000, "best_iteration": 1098, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 256, "chunk_rows": 8000000, "model_path": "data/tD/xgb_s951.ubj", "elapsed_sec": 3648.56}`
