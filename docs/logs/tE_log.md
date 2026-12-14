# Wave 1 · Track E (`tE_pretrain`) — Pretraining Log

- **Updated (UTC):** `2026-12-02T00:59:54Z`
- **Zero-Target-Leakage Invariant:** Verified — only raw history memmaps (`hist_*`, `item_emb_fp16`, `user_id`, `feed_id`) opened across `train`, `test`, and `val`.
- **Time Ordering:** Reversed to chronological `old -> new` (`age_pos = 0` at newest index `H - 1`), exact shared `state_dict` contract with Track B (`TransformerHistoryEncoder`) and Track C (`HSTUHistoryEncoder`).

## 1. Corpus & Deduplication (`user_id == 0` Guard)

| Metric | Value |
|---|---:|
| Raw feeds (`train + test`) | `3,179,803` |
| After `H >= 2` filter | `3,137,040` |
| After sequence-fingerprint dedup | `3,136,094` |
| Dedup keep ratio | `0.9997` |
| Known users (`user_id > 0`) before / after | `3,039,149` / `3,038,229` |
| Anonymous feeds (`user_id == 0`) before / after | `97,891` / `97,865` |

## 2. Pretrained Encoders & Held-Out `val` Last-Event Retrieval

| Arch | Params | `state_dict` Keys | Steps | `NaN/Inf` | Start -> End Loss | Val R@1 | Val R@10 | Val MRR | Cat Acc | ET Acc | Artifact |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `transformer` | `22,845,792` | `54` | `6,124` | `0` | `12.1298 -> 4.3596` | `0.59839` | `0.83896` | `0.68226` | `0.6712` | `0.7924` | `data/tE/pretrained_hist_transformer.pt` |
| `hstu` | `8,323,888` | `68` | `6,124` | `0` | `12.0720 -> 4.3786` | `0.60121` | `0.84228` | `0.68475` | `0.6699` | `0.8148` | `data/tE/pretrained_hist_hstu.pt` |

## 3. Artifacts

- `data/tE/pretrained_hist_transformer.pt`
- `data/tE/pretrained_hist_hstu.pt`
- `data/tE/pretrain_metrics.json`
