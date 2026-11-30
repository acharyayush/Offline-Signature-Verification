# Summary of changes

Goal: **reduce random false accepts without increasing FRR**, by making the handcrafted
branch carry real writer signal, then updating the learned fusion and the score rule.

All measurements below are on the held-out **test split with 1 reference per pair** (the
evaluation protocol), at a **3% FAR budget calibrated on in-script random impostors**, with
the **hard stratum** = impostors that match the reference in script, length and stroke
(ink-aspect ratio >= 0.9 and ink-density ratio >= 0.9).

## TL;DR

* Hard-stratum random **FAR 6.0% -> 4.7%** and **FRR 20.1% -> 19.1%** (hard FRR 15.6% ->
  13.2%) at the same 3% budget. Both went the right way.
* The fix was the **feature vector**, not the score rule: five features were retired because
  they measured the document or the pen rather than the writer, and five layout/orientation
  features were promoted.
* A `min` (veto) fusion rule was **added and tested, but deliberately not deployed** — with
  the leaky features gone it loses to the learned weighted rule on both FAR and FRR.
* **269/269 tests pass.** The Ultimate Test Signs report site and its CSV were regenerated,
  and the Streamlit app was updated and run.

## 1. Diagnostics: measure at the operating point, not AUC

`scripts/analyze_feature_separation.py`

AUC averages over every threshold, so it hid the failure mode (same-length impostors above
the deployed threshold). Added:

* `--target-far` (default `0.03`) and six operating-point columns per feature:
  * `far_at_target` / `frr_at_target` — threshold calibrated on **all** in-script impostors;
  * `far_hard_at_target` / `frr_hard_at_target` — that **same** threshold applied to the
    hard stratum (the tail leak);
  * `far_hard_own` / `frr_hard_own` — threshold recalibrated on the hard impostors alone
    (the honest hard-case error rate).
* Composed rows so a feature change can be judged end to end:
  `hand_mean_retired`, `hand_mean_current`, `fusion_retired`, `fusion_weighted`,
  `fusion_min`, plus `--fusion-config` to score with the deployed rule.
* `retired_similarities()` recomputes the retired feature vector from the cached absolute
  scalars, so before/after numbers stay reproducible without an older checkout.

Tests: `tests/test_analyze_feature_separation.py` (`OperatingPointTests`,
`RetiredVectorTests`).

## 2. Feature vector re-selected

`scoring/handcrafted_features.py` (+ `Streamlit app/scoring/handcrafted_features.py`)

Retired (they measure the document or the pen, not the writer):

| Retired feature | Hard-stratum AUC | Hard FAR @ 3% |
| --- | --- | --- |
| `sim_ink_aspect_similarity` | 0.53 | ~15% |
| `sim_density_similarity` | 0.53 | ~14% |
| `sim_hu_similarity` | 0.66 | — |
| `x_endpoints_ratio` | 0.69 | — |
| `x_junctions_ratio` | 0.70 | — |

The two size ratios are symmetric ratios of *absolute* size, so a same-length impostor
**scores highly on them** — they were the largest single contributor to the random
false-accept rate (the retired hand mean leaked 15.2% of hard impostors; the new one leaks
4.5%).

Promoted, keeping the vector at 8 dimensions (7 similarities + 1 distance):

| New feature | Hard-stratum AUC |
| --- | --- |
| `sim_zone_8x8` / `sim_zone_4x4` / `sim_zone_3x3` | 0.88 / 0.89 / 0.89 |
| `sim_orient_hist` | 0.87 |
| `sim_slant_std` | 0.73 |

Kept: `h_proj`, `v_proj`, `x_slant_diff`.

Implementation: new `SignatureDescriptors` fields (`slant_std`, `orient_hist`,
`zone_coarse`, `zone_medium`, `zone_fine`) and new helpers `_gradients`, `_ink_region`,
`_slant_stats`, `_orientation_histogram`, `_zone_histogram`. One Sobel pass feeds the slant
statistics, the orientation histogram and the spread. The absolute scalars (`aspect`,
`density`, `endpoint_density`, `junction_density`, `hu`) are still computed and cached so
the audit can recompute the retired vector.

## 3. Scoring: `min` (veto) rule and fused-only evaluation

`scoring/fusion.py` (+ Streamlit copy), `training/fit_fusion.py`, `training/evaluate.py`

* `FusionType = weighted | logistic | min`, where
  `min` is `Final = min(S_deep, mean(H_hand))` — a veto with no free parameters.
* `fit_min_fusion()`, and `--fusion-type all` in the fitter (weighted + logistic + min).
* The rule exists so a high deep score cannot carry weak hand evidence over the threshold;
  `min`/`logistic` are applied per reference pair and then averaged, matching
  `score_queries`, so the threshold is calibrated in the space the scorer actually produces.
* `training/evaluate.py` gained `--fused-only` (report only the fused block) and
  `--split {both,test}` (read only the test split). Together they give a fused-only test
  report that needs no validation split, because the threshold comes from the config or
  `--threshold`. The deep embedding is still computed: the fused score is a function of it.
  Default behaviour (neither flag) is unchanged.

Tests: `MinFusionTests` in `tests/test_score_fusion.py`.

## 4. Fusion refit

Re-ran `training.fit_fusion` on the **validation** split with the new vector:

```
--references 1 --fusion-type all --target-far 0.03
```

Result written to `fusion.json` (+ `Streamlit app/fusion.json`):

| field | old | new |
| --- | --- | --- |
| type | weighted | **weighted** |
| features | aspect/density/endpoint/junction/slant/Hu | zone x3, orient_hist, slant_std, h_proj, v_proj, x_slant_diff |
| weights | deep 0.70 / hand 0.30 | **deep 0.60 / hand 0.40** |
| threshold | 0.8689 | **0.8471** |
| references | 2 | 1 |
| out-of-fold FAR (skilled) | — | 0.0299 (budget 0.03) |

All three rules hit the 3% budget out of fold; `weighted` was selected. The hand weight went
**up** (0.30 -> 0.40), i.e. the new features earned weight rather than being down-weighted.
The threshold had to move because the fused score distribution changed — the stored cut is
only meaningful for the vector it was fitted with.

## 5. Measurements

### 5.1 Test split, matched 3% FAR budget (the decisive comparison)

Pools: 25,886 in-script random impostor pairs (1,198 in the hard stratum), 1,523 genuine
(340 hard).

| score | hard random FAR | FRR (all genuine) | hard FRR (own calib.) | AUC hard |
| --- | --- | --- | --- | --- |
| `fusion_retired` (old vector, 0.7/0.3) | 0.060 | 0.201 | 0.156 | 0.979 |
| `fusion_weighted` (new vector, same 0.7/0.3) | 0.044 | 0.204 | 0.126 | 0.981 |
| **`fused_config` (deployed: new vector, 0.6/0.4)** | **0.047** | **0.191** | **0.132** | **0.982** |
| `fusion_min` (veto) | 0.053 | 0.255 | 0.159 | 0.975 |
| `DEEP_cosine` | 0.043 | 0.267 | 0.203 | 0.974 |
| `hand_mean_retired` | 0.152 | 0.464 | 0.429 | 0.925 |
| `hand_mean_current` | 0.045 | 0.360 | 0.253 | 0.942 |

Read: random FAR down, FRR down, and the hand mean's hard leak fell 3.4x.

**The veto was not needed.** With the impostor-helping features removed, `fusion_min` is
worse than the deployed weighted rule on both metrics (0.053 vs 0.047 hard FAR; 0.255 vs
0.191 FRR). It stays in the codebase, fitted and tested, but is not deployed.

### 5.2 Ultimate Test Signs benchmark (450 pairs)

`training/evaluate_ultimate.py` on `Ultimate Test Signs/manifest_ultimate.csv`
(150 genuine-genuine, 150 genuine-forge, 150 genuine-random).

| | deep | fusion OLD (0.8689) | fusion NEW (0.8471) | fusion NEW @ OLD thr |
| --- | --- | --- | --- | --- |
| tp / fp / tn / fn | 130/27/273/20 | 102/5/295/48 | **113/6/294/37** | 102/5/295/48 |
| FAR | 0.0900 | 0.0167 | **0.0200** | 0.0167 |
| FRR | 0.1333 | 0.3200 | **0.2467** | 0.3200 |
| accuracy | 0.8956 | 0.8822 | **0.9044** | 0.8822 |
| FAR skilled | 0.1133 | 0.0333 | 0.0400 | 0.0333 |
| FAR random | 0.0667 | 0.0000 | 0.0000 | 0.0000 |

Per dataset (new fusion): `bhsig260` FAR 0.0200 / FRR 0.2133, `cedar` 0.0000 / 0.2083,
`sigresize` 0.0294 / 0.3137 (its deep random FAR is 0.1176 — the weak script).

**Honest caveat.** At a *matched* threshold (0.8689) the new vector gives **identical
decisions on all 450 pairs**. On this benchmark the gain comes from the recalibrated
threshold, not from the feature change crossing that cut; the new fused scores are
systematically higher (+0.01 to +0.09, verified pair by pair; deep scores are identical).
This benchmark also cannot test the hard random case — both configs score random FAR 0.000.

## 6. Docs updated

* `README.md` — new feature table with the retirement rationale, "Three fusion rules".
* `docs/score_fusion.md` — feature contract, "Why this vector, and what was retired",
  zone-layout and orientation sections, a new "Fusion rules" section.
* `FINISHED.md` — the Stage 4 pipeline description now matches the code.
* `scripts/analyze_feature_separation.py` — module docstring covers the operating point,
  `--fusion-config` and the composed rows.

## 7. Ultimate Test Signs report site

Regenerated both the data and the site:

```
python -m scripts.export_ultimate_pairs --checkpoint ultimate_best_model.pt \
    --manifest "Ultimate Test Signs/manifest_ultimate.csv" \
    --image-root "Ultimate Test Signs" --fusion-config fusion.json \
    --output ultimate_pairs_grayscale_fusion.csv

python -m scripts.build_report_site --csv ultimate_pairs_grayscale_fusion.csv \
    --image-root "Ultimate Test Signs" --model ultimate_best_model.pt \
    --site-dir ultimate_report_site
```

* `ultimate_pairs_grayscale_fusion.csv` — 450 pairs, fused threshold 0.8471; the summary
  block records `far_fused` 0.0200, `frr_fused` 0.2467, `far_random_fused` 0.0.
* `ultimate_report_site/` — `data/pairs.csv` and `data/data.js` regenerated (verified in
  sync with the CSV), images and checkpoint copied, `README.txt` updated with this run's
  commands and headline metrics. No threshold is hardcoded in `index.html`/`app.js`, so the
  page reads whatever the CSV carries.
* Re-zip `ultimate_report_site/` to share it (`ultimate_report_site.zip` is a stale build).

## 8. Streamlit app

`Streamlit app/` is a standalone repo (its own `.git`) bundling copies of the scoring
modules, the preprocessing module, `fusion.json` and the checkpoint. Updated to match:

* `scoring/handcrafted_features.py`, `scoring/fusion.py`, `scoring/metrics.py` and
  `fusion.json` — re-copied from the repo; the app still had the previous feature vector and
  the pre-refit config.
* `preprocessing/signature_preprocessing.py` — re-copied. The app's copy was an older fork
  (`normalize_polarity`, no background whitening), so the app preprocessed uploads
  differently from the way the model and the handcrafted features were built. The app only
  calls `preprocess_signature(image, binarize=...)`, which the current module still accepts,
  so the swap is API-compatible. **This changes app behaviour** (toward the trained
  pipeline) — flagged rather than done silently.
* `streamlit_app.py` — the fused slider now **starts from the threshold stored in
  `fusion.json`** (0.8471) instead of a hardcoded 0.80; 0.80 survives only as the fallback
  for a config with no threshold. Stale comments referencing the old 0.7/0.3 weights and the
  old 0.8689 threshold were corrected.
* `README.md` — described weights/thresholds now match the shipped config, and the `min`
  rule is listed.

Verified by running it: `streamlit run streamlit_app.py` boots and serves HTTP 200, and a
headless `streamlit.testing.v1.AppTest` session scored a real pair (`paras.png` vs
`yogesh.png`) end to end with no exceptions:

| app reading | value |
| --- | --- |
| Scoring mode | fused |
| Threshold | 0.8471 |
| Cosine similarity | 0.9517 |
| Match percentage | 81.61% (fused 0.8161) |
| Pairs matched | 0/1 |

Identical to `compare_sign.py` on the same pair, so the app and the batch path agree with
the new features and the refitted config.

## 9. Test suite

`python -m unittest discover -s tests -q` -> **269 tests OK** (was 252). New/updated tests:

* `tests/test_handcrafted_features.py` — retired features must not return; promoted features
  must be present; new descriptor shapes; histograms L1-normalised.
* `tests/test_score_fusion.py` — `MinFusionTests` (portability, weaker-modality rule, veto,
  matrix/score agreement, input validation) and the updated descriptor fixture.
* `tests/test_analyze_feature_separation.py` — operating-point columns, NaN safety, tail
  leak, hard-stratum calibration, retired-vector helper.

## 10. Caveats

* Headline numbers are from **one test split at references=1**; treat the direction as solid
  and the exact percentages as approximate.
* The **CNN was not retrained** — "learned feature part" here means the learned fusion
  coefficients. Keeping the embedding fixed is what makes the feature-change comparison clean.
* `fit_fusion` selects the rule by out-of-fold FAR on **skilled** forgeries; the random-FAR
  benefit was verified separately at matched FAR.
* The `cand_*` rows in `feature_separation.csv` now duplicate the promoted production
  features — expected, kept for traceability.
* Three things changed together (feature vector, fitted weights, reference count). The
  matched-3%-FAR table in 5.1 isolates the vector as far as the available data allows.


