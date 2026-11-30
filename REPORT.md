# REPORT.md — Triplet-loss version vs Multi-Similarity-loss (MSL) version

A side-by-side record of **what each version is** and **how they scored** on the same test
data. All numbers are on the test split of `data/grayscale_processed/manifest.csv`
(1,267 genuine queries / 2,076 skilled forgeries / 35,206 random pairs, 64 signers,
`--references 5`), evaluated at the 3% FAR budget (`--target-far 0.03`).

---

## 0. TL;DR

| | Triplet version (OLD) | MSL version (NEW) |
| --- | --- | --- |
| Random-impostor separation | worse | **better** |
| Skilled-forgery separation | **better** | worse |
| FRR @ 3% FAR | **12.3%** | 41.4% |
| Verdict | **better overall for a cheque system** | improved the target case, but at a large FRR/skilled cost |

**Bottom line: the MSL version is a trade-off, not a win.** It improved the specific
"hard random" case it was built for, but **regressed skilled-forgery rejection and roughly
tripled the false-rejection rate**. On the metrics that matter operationally, the **triplet
version is better**.

---

## 1. Evaluation protocol (identical for both)

Both models were scored with the *same* command and the *same* data:

```bash
python -m training.evaluate \
  --checkpoint <model> \
  --manifest data/grayscale_processed/manifest.csv \
  --image-root data/grayscale_processed \
  --already-preprocessed --references 5 \
  --device mps --batch-size 64 \
  --target-far 0.03 \
  --fusion-config <fusion.json> --fusion-report <out.json>
```

- **Threshold rule:** largest threshold whose FAR on the **validation skilled forgeries** is
  ≤ 3% (`threshold_source: validation_target_far`). Test signers are never used for tuning.
- **Random negatives:** within-dataset (same script) — the harder, meaningful pool.
- **Metrics:** FAR at the threshold, FRR at the threshold, and EER (threshold-independent).
- OLD model = `ultimate_best_model.pt` + the repo's `fusion.json` **as-is**
  (fitted at `references=1`, threshold 0.8471).
- NEW model = the Kaggle `checkpoints/stage3_hard/best_model.pt` + the newly fitted
  `fusion.json` (fitted at `references=5`, threshold 0.8830).

---

## 2. Version A — Triplet loss (the previous version)

### 2.1 Objective

`triplet_loss` on L2-normalised embeddings. For each genuine anchor:

```
L = relu( hardest_positive_distance − closest_negative_distance + margin )
```

- **Space:** Euclidean distance `d = ‖a − b‖ ∈ [0, 2]`, **margin = 0.3**.
- **Mining:** two-phase — `semi-hard` in warm-up, `batch-hard` in fine-tune.
- **Negative pools (split):** the cross-signer genuine pool and the same-signer forgery pool
  are mined **separately** and the terms added (`(identity + w·forgery)/(1+w)`,
  `--forgery-loss-weight 1.0`).
- **Only the single closest negative** per pool contributes gradient per anchor.

### 2.2 Batch construction

- **P signers per batch** (`--signers-per-batch 12`), sampled **uniformly at random**
  (or dataset-balanced with `--balance-datasets`).
- **K genuine per signer** (`--genuine-per-signer 4`), drawn uniformly at random.
- **Up to F forgeries per signer** (`--forgeries-per-signer 2`), uniformly at random, used
  only as negatives.
- No stratification, no hard-pair mining, no positive mining, no curriculum.

### 2.3 Checkpoint selection

`--select-metric eer` → the checkpoint with the lowest **validation EER on skilled
forgeries** (`validation_eer_skilled`) is saved to `best_model.pt`.

### 2.4 Two-phase schedule

| Phase | Backbone | LR | Mining |
| --- | --- | --- | --- |
| warm-up (5 epochs) | frozen | 1e-3 | semi-hard |
| fine-tune (20 epochs) | last 2 stages unfrozen | 1e-4 | batch-hard |

### 2.5 Fusion

The repo's existing `fusion.json`: **weighted** rule, 8 handcrafted features
(`sim_zone_8x8/4x4/3x3`, `sim_orient_hist`, `sim_slant_std`, `h_proj`, `v_proj`,
`x_slant_diff`), deep weight 0.60 / hand 0.40, threshold **0.8471** (fitted at `references=1`).

---

## 3. Version B — Multi-Similarity Loss (the new version)

### 3.1 Objective

`multi_similarity_loss` (Wang et al., CVPR 2019) on L2-normalised embeddings. For each
genuine anchor:

```
L_i = (1/α)·log(1 + Σ_{j∈P(i)} exp(−α·(S_ij − λ)))      ← positives
    + (1/β)·log(1 + Σ_{k∈N(i)} exp(+β·(S_ik − λ)))      ← negatives
```

- **Space:** **cosine similarity** `S = embeddings @ embeddingsᵀ`, **λ (base) = 0.5**.
- **Temperatures:** `α = 2.0` (positives), `β = 40.0` (negatives). `β=40` is very peaked:
  the softmax inside the `logsumexp` weights each negative by `exp(β·(S−λ))`, so the hardest
  negatives dominate — but **every** negative still receives a gradient (unlike triplet,
  which uses only the single closest).
- **No mining mode:** `semi-hard` / `batch-hard` are ignored — the temperatures do that job.
- **Negative pools:** same split identity/forgery structure as triplet
  (`(identity + w·forgery)/(1+w)`, `--forgery-loss-weight 1.0`).

### 3.2 Batch construction (three batch types)

1. **Hard-pair batch** (`--hard-batch-probability 0.5`) — built around a mined anchor and
   its `k` hardest cross-signer impostors (`--mine-k 4`), so the confusable writer is
   **guaranteed** in the batch.
2. **Homogeneous batch** (`--homogeneous-batches 0.7`) — all `P` signers drawn from **one
   stratum** (same script + length band + stroke band), so the batch's identity negatives
   are all hard.
3. **Normal batch** — the old uniform/dataset-balanced path.

Plus:
- **Positive mining** (`--positive-mining hardest`) — the `K` genuine per signer are the
  most-spread samples, not a uniform random draw.
- **Curriculum** (`--curriculum`) — warm-up uses **normal batches only**; fine-tune turns on
  hard-pair + homogeneous.

### 3.3 Checkpoint selection

`--select-metric hard-random-eer` → the checkpoint with the lowest **validation EER on
same-stratum random impostors** (`validation_eer_hard_random`) is saved.

### 3.4 Two-phase schedule

| Phase | Backbone | LR | Batch types | Loss |
| --- | --- | --- | --- | --- |
| warm-up (5 epochs) | frozen | 1e-3 | normal only | MSL (same) |
| fine-tune (20 epochs) | last 2 stages unfrozen | 1e-4 | hard-pair + homogeneous + normal | MSL (same) |

Observed training (from the run log): train loss 0.729 → 0.493; `mean_identity_negative`
0.68 → 0.48 (writers pushed apart); `validation_eer_hard_random` 0.1166 (warm-up 1) →
0.0885 (warm-up 5) → 0.1706 (fine-tune 1 spike) → **0.0384 (fine-tune 10, the saved
checkpoint)**.

### 3.5 Fusion

Newly fitted `fusion.json`: **weighted**, same 8 features, threshold **0.8830** (fitted at
`references=5`).

---

## 4. Results — side by side

### 4.1 Deep (no fusion) — same test split, same protocol

| Metric (test) | Triplet (OLD) | MSL (NEW) | Δ (NEW − OLD) | Winner |
| --- | --- | --- | --- | --- |
| FAR skilled @ threshold | 4.77% | 3.37% | −1.40 pp | NEW |
| FAR random @ threshold | 2.93% | 0.29% | −2.64 pp | NEW |
| **FRR @ threshold** | **12.31%** | 41.36% | **+29.05 pp** | **OLD** |
| **EER skilled** | **7.33%** | 13.97% | **+6.64 pp** | **OLD** |
| EER random | 5.68% | 4.01% | −1.67 pp | NEW |
| Validation EER skilled | 6.64% | 13.01% | +6.37 pp | OLD |
| Threshold used | 0.8631 | 0.8069 | — | — |

### 4.2 Fused

| Metric (test) | Triplet (OLD) + old fusion | MSL (NEW) + new fusion | Δ (NEW − OLD) | Winner |
| --- | --- | --- | --- | --- |
| FAR skilled @ threshold | 2.07% | 2.50% | +0.43 pp | OLD |
| FAR random @ threshold | 0.94% | 0.17% | −0.77 pp | NEW |
| **FRR @ threshold** | **21.78%** | 37.96% | **+16.18 pp** | **OLD** |
| **EER skilled** | **6.62%** | 12.56% | **+5.94 pp** | **OLD** |
| EER random | 4.51% | 2.70% | −1.81 pp | NEW |
| Validation EER skilled | 6.97% | 13.73% | +6.76 pp | OLD |
| Threshold used | 0.8471 (config, ref 1) | 0.8830 (config, ref 5) | — | — |

---

## 5. Interpretation

**The MSL version is a trade-off, not a win.**

1. **It improved the case it was built for.** Random-impostor separation is better in the
   MSL version: `eer_random` 5.68% → 4.01% (deep) and 4.51% → 2.70% (fused), and random FAR
   at the operating point fell ~10×. So the "hard random" direction moved the right way.

2. **It regressed skilled-forgery rejection.** `eer_skilled` is **threshold-independent**,
   and it went 7.33% → 13.97% (deep) and 6.62% → 12.56% (fused) — a genuine model
   regression, not a calibration artifact. The MSL pipeline (split pools + hard-negative
   mining + `β=40`) made the model focus on **identity separation** and it **lost
   forgery-rejection / authenticity signal** in the process. This is the same
   "identity vs forgery" tension flagged in the repo's own `FINAL.md` (problem P7), now
   swinging the other way.

3. **FRR roughly tripled.** At the same 3%-FAR rule, the MSL model rejects **41.4%** of
   genuine signatures (deep) / **38.0%** (fused) versus **12.3%** / **21.8%** for the
   triplet model. For a cheque system this is the most damaging change.

4. **Fusion helps both versions** — in every column, fused beats deep within each version —
   but fusion does not close the gap; the triplet+fused model still has far lower FRR and
   lower skilled EER than MSL+fused.

**Why the FRR gap is real, not just calibration:** the MSL model's threshold (0.8069) is
*lower* than the triplet model's (0.8631), yet its FRR is *higher* — meaning the MSL model's
genuine-genuine cosine similarities are systematically lower. The model compressed genuine
pairs while pushing impostors apart.

---

## 6. Caveats

1. **Fused comparison is slightly unfair to the triplet model.** The old `fusion.json`
   threshold (0.8471) was fitted at `references=1` but applied at `references=5`, so the
   script warned it "will not transfer". The **EER** numbers are threshold-independent and
   still favour the triplet model, so the conclusion holds; the fused FAR/FRR gap is partly
   that mismatch.
2. **The hard-stratum test number is not in either output.** Both `eer_random` values are the
   *within-dataset* pool, not the hard stratum. The metric that directly answers "did the
   hard-random case improve" is `far_hard_at_target` from
   `scripts/analyze_feature_separation.py`. That audit was **not** run here for the MSL model
   (its checkpoint lives in Kaggle); it can be run locally for the triplet model.
3. **Checkpoint selection differs.** The triplet model was selected on **skilled** EER; the
   MSL model on **hard-random** EER. So the MSL model may be a different epoch than its
   best-skilled epoch — part of the skilled regression could be the selection metric, not the
   training.
4. **Earlier documented numbers** in `FINAL.md` / `summary.md` were recorded at
   `references=1` (1,523 genuine queries), so they are **not** directly comparable to either
   column above. The tables here are the fair, same-protocol comparison.

---

## 7. Recommendation

**Keep the triplet version** (the old model + old fusion) unless a hard-stratum audit shows a
large gain in `far_hard_at_target` for the MSL model — which is unlikely given the random
EER only moved 5.7% → 4.0%.

If you want to salvage the MSL pipeline, change in this order:

1. **`--select-metric eer`** instead of `hard-random-eer` (so the checkpoint is chosen for
   the metric you deploy on).
2. **Soften the loss:** `--ms-beta 10` (or 20) instead of 40 — weights more negatives rather
   than only the hardest, which reduces over-tightening.
3. **Reduce mining aggressiveness:** `--hard-batch-probability 0.3`, `--mine-k 2`,
   `--homogeneous-batches 0.5`.
4. **Re-check FRR and skilled EER** after each change; if FRR stays high, the pipeline is not
   worth deploying.

---

## 8. Reproduce

**Triplet (OLD) — this run:**

```bash
python -m training.evaluate \
  --checkpoint ultimate_best_model.pt \
  --manifest data/grayscale_processed/manifest.csv \
  --image-root data/grayscale_processed \
  --already-preprocessed --references 5 --device mps --batch-size 64 \
  --target-far 0.03 --fusion-config fusion.json \
  --fusion-report /tmp/old_eval_ref5.json
```

**MSL (NEW)** — same command with `--checkpoint checkpoints/stage3_hard/best_model.pt` and
the newly fitted `fusion.json` (produced by Cell 6 of
`kaggle/train_evaluate_fusion.ipynb`).

**Hard-stratum audit (the missing number), for either model:**

```bash
python -m scripts.analyze_feature_separation \
  --checkpoint <model> \
  --manifest data/grayscale_processed/manifest.csv \
  --image-root data/grayscale_processed --already-preprocessed \
  --split test --references 5 --length-ratio 0.9 --target-far 0.03 \
  --fusion-config <fusion.json> --output feature_separation_<name>.csv
```

Compare the `DEEP_cosine` and `fused_config` rows' `far_hard_at_target`.

---

## 9. Raw numbers

**Triplet (OLD), deep:** FAR_skilled 0.04769 · FAR_random 0.02934 · FRR 0.12313 ·
EER_skilled 0.07331 · EER_random 0.05683 · threshold 0.86313 · val_EER_skilled 0.06639.

**Triplet (OLD), fused:** FAR_skilled 0.02071 · FAR_random 0.00943 · FRR 0.21784 ·
EER_skilled 0.06615 · EER_random 0.04509 · threshold_used 0.84711 · val_EER_skilled 0.06965.

**MSL (NEW), deep:** FAR_skilled 0.03372 · FAR_random 0.00287 · FRR 0.41358 ·
EER_skilled 0.13970 · EER_random 0.04007 · threshold 0.80690 · val_EER_skilled 0.13014.

**MSL (NEW), fused:** FAR_skilled 0.02505 · FAR_random 0.00170 · FRR 0.37964 ·
EER_skilled 0.12561 · EER_random 0.02697 · threshold_used 0.88295 · val_EER_skilled 0.13731.


