# Offline Signature Verification — Architecture

This document is the full technical reference for the repository. It is written so a new
reader can understand **what** the system does, **how** each stage works, **why** the key
design choices were made, and **where** each piece is implemented. For installation, data
preparation, and the exact commands to train and evaluate, see
[`SETUP.md`](./SETUP.md).

---

## 1. What this project is

This is an **offline signature verification (OSV)** project for bank cheques. Given a
signature cropped from a scanned cheque, it answers one question: *does this signature match
the account holder's stored reference signatures, or is it likely a forgery?*

It does **not** classify signatures into identity classes. Instead it learns an
**embedding space**: a shared-weight neural network maps every signature to a
512-dimensional vector, and signatures written by the same person land close together while
signatures from other people (and forgeries) land farther apart. Verification is then a
similarity comparison (cosine similarity) between the cheque signature and one or more
stored references.

Key facts a first-time reader must know:

- **No images and no trained weights are shipped.** This is a *code* repository. You supply
  your own dataset and describe it with a small CSV **manifest**. `data/` and `checkpoints/`
  are git-ignored.
- **The pipeline has four stages, and only part of it lives here.** Signature detection and
  artifact cleaning are **upstream** (e.g. YOLO) and outside this repo. Implemented here:
  preprocessing (Stage 2.2), the metric-learning model and training (Stage 3), and
  scoring/evaluation (Stage 4).
- **This is a decision-support / research tool, not a production fraud system.** A similarity
  score is not a calibrated probability, and decision thresholds must be calibrated on
  representative, signer-disjoint data before any operational use.

### The pipeline at a glance

| Stage | Responsibility | Status |
| --- | --- | --- |
| 1. Signature extraction | Detect and crop the signature from the cheque (e.g. YOLO). | Upstream, outside this repo |
| 2.1 Artifact cleaning | Remove stamps, printed lines and noise from the crop. | Upstream, outside this repo |
| 2.2 Image preprocessing | Grayscale normalization, background whitening, tight ink crop, aspect-aware resize to `384 × 192`. | [`preprocessing/`](../preprocessing) |
| 3. Deep metric learning | Train a ConvNeXt-Tiny Siamese encoder that outputs L2-normalized 512-D embeddings. | [`training/`](../training) |
| 4. Scoring & verification | Cosine similarity; optional handcrafted-feature fusion; FAR / FRR / EER. | [`training/evaluate.py`](../training/evaluate.py), [`scoring/`](../scoring) |

---

## 2. Repository layout

```text
Signature-Verification/
├── README.md                 Project overview (quick orientation)
├── requirements.txt          torch, torchvision, timm, opencv-python, scikit-learn, albumentations
├── compare_sign.py           Single-pair CLI: deep cosine + 8 handcrafted features (+ fused score)
├── fusion.json               Shipped, fitted fusion config (weighted, deep 0.6 / hand 0.4, thr 0.8471)
├── docs/
│   ├── SETUP.md              Environment, data prep, training, evaluation, Kaggle, app
│   └── DOCS.md               This file: full architecture
├── preprocessing/            Stage 2.2 (see §3)
│   ├── signature_preprocessing.py  Grayscale normalize + background whiten + crop + resize
│   ├── augmentation.py            Training-only augmentation (four transforms)
│   ├── build_manifests.py         Per-dataset signer-disjoint manifests + merge
│   ├── preprocess_dataset.py      Raw dataset -> 192x384 PNGs + processed manifest
│   ├── demo_outputs.py            Demo: preprocess the sample JPEGs
│   └── demo_augmentations.py      Demo: per-transform augmentation contact sheet
├── training/                 Stage 3 + 4 (see §4, §6)
│   ├── stage3_metric_learning.py  Model, dataset, PK sampler, triplet loss, manifest loader
│   ├── train_siamese.py           Training CLI (two-phase warm-up + fine-tune)
│   ├── evaluate.py                FAR / FRR / EER, deep + optional fused blocks
│   ├── evaluate_per_dataset.py    Per-dataset (per-script) breakdown
│   ├── evaluate_ultimate.py       Benchmark on the "Ultimate Test Signs" set
│   └── fit_fusion.py              Fit a fusion config on the validation split
├── scoring/                  Stage 4 scoring helpers (import-light, no PyTorch)
│   ├── handcrafted_features.py    Ink mask, thinning, 8 geometric pair features
│   ├── fusion.py                  Weighted / logistic / min rules, enrollment, pair matrix
│   └── metrics.py                 Shared FAR / FRR / EER helpers
├── scripts/                  Analysis and reporting tools (see §8)
├── tests/                    Unit tests (see §10)
├── kaggle/                   Ready-to-run Kaggle notebooks + guide
├── sample_images/            Two sample signature JPEGs for the preprocessing demo
└── Streamlit app/            Standalone demo web app (its own git repo; see §9)
```

Generated / private assets are **not** committed: `data/`, `checkpoints/`, `*.pt`, the
`Ultimate Test Signs/` benchmark PNGs, `ultimate_report_site/`, `augmentation_samples/` and
`preprocessed_outputs/`.

---


## 3. Stage 2.2 — preprocessing (`preprocessing/signature_preprocessing.py`)

**Input contract (from Stage 2.1, upstream):** a single signature crop as a `uint8` array,
grayscale (`H × W`) or 3-channel BGR, any size/aspect ratio, **dark ink on a white or
whitish background**. Empty crops (no ink) raise `ValueError` so they can be routed to human
review instead of being scored.

**Output:** a `192 × 384` (H × W) `uint8` grayscale image, dark ink on pure white, ready for
Stage 3 — plus `to_model_input`, which turns it into the `3 × 192 × 384` ImageNet-normalized
tensor the model consumes.

Signatures are wide, so a square canvas wastes most of the input area and forces heavy
downscaling of thin strokes. The agreed input is a **wide-aspect 2:1 canvas of `384 × 192`**
(73,728 px, divisible by 32 = the ConvNeXt total stride, so the fully-convolutional backbone
needs no change). A larger `512 × 256` canvas was tried (it avoids downscaling — a 3.5 px
stroke stays ~2.1 px there) at ~1.8× the compute, but `384 × 192` is the default. A dataset and
checkpoint produced at that earlier `512 × 256` canvas are still usable by exporting
`SIGNATURE_TARGET_SIZE=512x256` (`resolved_target_size` in
`preprocessing/signature_preprocessing.py`), which makes the shared loader expect `256 × 512`
files; see [`SETUP.md` §6](./SETUP.md).

`preprocess_signature` runs four steps:

1. **Grayscale normalization** (`to_grayscale` + `whiten_background`). Grayscale values are
   **retained** — no binarization — so stroke pressure and ink flow survive. `whiten_background`
   estimates the paper background with a morphological closing and forces it to pure white
   while returning every **ink pixel byte-for-byte unchanged** (it does not rescale ink by the
   local background). The tolerance is derived from the local background level
   (`max(8, 0.08 × background)`) rather than fixed, because scanned paper is grey and textured;
   a fixed cut left ~14% background grey on CEDAR, the derived one ~0.5%, with 100% of ink kept.
   The legacy `ink` argument is accepted for compatibility but ignored (the pipeline assumes
   dark ink). The previous flat-field correction is still reachable via
   `background_mode="flatten"`, kept for ablation only.
2. **Tight ink crop** (`crop_to_ink`): bounding box of the ink plus a 5% margin. Required —
   in the observed upstream output the signature occupies only ~427 × 188 px of a 512 × 512
   canvas, so resizing the whole square would shrink it to ~160 × 70 px with 1 px strokes.
   Tight cropping recovers ~5× more ink pixels on the same canvas.
3. **Aspect-aware resize** (`aspect_aware_resize`): uniform scale
   `min(W_target / w, H_target / h)` (no stretching), `INTER_AREA` when shrinking and
   `INTER_CUBIC` when enlarging, centered on a `384 × 192` white canvas. The canvas is whitened
   once more after resizing to remove the anti-aliasing halo resampling leaves around strokes.
4. **Model tensor** (`to_model_input`): replicate the single channel to 3 and normalize with
   ImageNet mean/std, so pretrained weights are used unchanged.

> **Train/serve contract.** The exact same Stage 2.2 path must run at training and inference
> time. Any difference (threshold method, padding value, interpolation) is train/serve skew.
> Augmentation is applied *before* this step, on the training split only.

### Augmentation (`preprocessing/augmentation.py`, training only)

Because Stage 2.2 always tight-crops and uniformly rescales, translation and absolute scale
are already removed. Augmentation therefore targets only what survives, with **exactly four
transforms, one per real-world cause of variation**: rotation (cheque tilt, up to ±20° for
`standard`), pen stroke width, ink contrast (pen pressure) and blur (scan quality) — all
background-preserving so the pure-white background cannot become grey. Shear, perspective,
elastic warping, gamma and noise were removed: gamma duplicated ink contrast, and the others
added variation these datasets do not exhibit.

Augmentation applies to the **training split only** (validation/test are never augmented,
because the checkpoint is selected by the validation EER). Each augmented image is re-whitened
and re-fitted through the same crop + resize as inference, so the representation contract is
unchanged, and the draw is deterministic for a fixed `(seed, epoch, index)`.
`preprocessing/demo_augmentations.py` renders a per-transform contact sheet.

---


## 4. Stage 3 — deep metric learning (`training/stage3_metric_learning.py`, `training/train_siamese.py`)

Rather than classifying identities, the network learns an embedding space where genuine
signatures from the same person are close and dissimilar signatures are far apart. It is
trained with **triplet loss and hard mining** and used pairwise at inference.

### Model

- **Backbone:** `convnext_tiny` from `timm`, ImageNet-pretrained by default (fully
  convolutional, `global_pool="avg"`, `num_classes=0`).
- **Projection head:** `Linear → LayerNorm → ReLU → Dropout(0.2) → Linear`. LayerNorm is used
  because signer-structured PK batches make batch statistics unreliable; it acts per sample,
  so it behaves identically in training and inference.
- **Embedding:** 512 dimensions, **L2-normalized**. `SiameseSignatureModel.compare(ref, query)`
  returns pairwise cosine similarities (a score, not a probability).

### Sampling and loss

Batches are **signer-balanced (PK sampling)**: sample `P` signers, `K` genuine signatures each,
and up to `F` skilled forgeries that imitate each signer (default `P=12, K=4, F=2` → 72 images).
Genuine signatures are anchors/positives; genuine signatures of other signers and skilled
forgeries of the same signer are negatives. **Forgeries are never anchors or positives.**

The loss is triplet loss over L2-normalized embeddings with margin `m` (default `0.3`).
Distances are computed for the whole batch as one pairwise matrix, so mining adds no extra
forward passes. For unit vectors `d² = 2 − 2·cos`, so ranking by Euclidean distance during
training is identical to ranking by cosine similarity at inference.

- **Phase 1 (warm-up, default 5 epochs):** freeze the backbone, train the projection head with
  **semi-hard** mining, lr `1e-3`.
- **Phase 2 (fine-tune, default 20 epochs):** unfreeze the last two ConvNeXt stages, switch to
  **batch-hard** mining, lr `1e-4`.

Semi-hard first avoids the embedding collapse that hard mining can cause early on. The best
checkpoint is selected by **signer-disjoint validation loss** (always computed with batch-hard
mining so phases are comparable) and written to `checkpoints/stage3/best_model.pt`. The
checkpoint stores `model_state_dict`, `embedding_dim`, validation loss, epoch/phase, seed and
preprocessing settings.

Training can be augmented with `--augment --augment-strength light|standard|strong` (see §3),
and `--balance-datasets` gives each source dataset an equal share of every batch.

---

## 5. Data and the manifest

Training/evaluation data is described by a CSV **manifest** with four columns:

| Column | Meaning |
| --- | --- |
| `image_path` | Path to an image; absolute, or relative to the manifest directory unless `--image-root` is given. |
| `signer_id` | Signer identifier. For a skilled forgery, the id of the signer **being imitated**. |
| `is_forgery` | `true`/`false` or `1`/`0`. |
| `split` | `train`, `val` (or `validation`), or optional `test`. |

```csv
image_path,signer_id,is_forgery,split
signatures/signer_001/genuine_01.png,signer_001,false,train
signatures/signer_002/forged_01.png,signer_002,true,train
signatures/validation/signer_101/genuine_01.png,signer_101,false,val
```

Keep signers **disjoint** across train/validation/test (never split by image). Validation needs
at least two distinct signers with two genuine images each. `test` rows are not used for
training or validation; the loader checks them for signer overlap.

**Preparing public datasets** (done once, locally):

- `preprocessing/build_manifests.py` writes one signer-disjoint manifest per raw dataset
  (BHSig260, CEDAR, SigResize, Thai) under `data/manifests/`, then merges them into
  `data/manifest.csv`.
- `preprocessing/preprocess_dataset.py` writes Stage 2.2 output PNGs plus a processed manifest.
  By default it writes pure black/white (`0/255`) PNGs (BHSig260 is already binary); pass
  `--grayscale` to keep grayscale strokes so pen pressure is preserved. **Training and
  inference must use matching preprocessing.**

For already-preprocessed `192 × 384` grayscale files, pass `--already-preprocessed` so the
downstream code does not re-run Stage 2.2 (re-preprocessing doubles the work and skews the
distribution).

---


## 6. Stage 4 — scoring, fusion and evaluation

### 6.1 Deep cosine scoring

At inference the cheque signature and the stored references are embedded and compared by
cosine similarity:

```
Similarity(v_ref, v_test) = (v_ref · v_test) / (‖v_ref‖ ‖v_test‖)      ∈ [-1, 1]
```

Because the embeddings are L2-normalized, cosine similarity is just the dot product. Multiple
references are compared and **aggregated** (the evaluator averages the per-reference scores),
and a decision is made against a threshold. The rescaled value `(sim + 1)/2 × 100` is a
*similarity score*, **not** a calibrated probability.

### 6.2 Handcrafted features (`scoring/handcrafted_features.py`)

The deep cosine score is strong on random forgeries but can saturate on **skilled** forgeries
(the writer imitates the reference). Cheap, interpretable geometric evidence is complementary
and is fused at the **score level**, so each modality keeps its own representation. Every
feature is computed from the *same* Stage 2.2 `uint8` grayscale image the CNN consumes (shared
loader → no train/serve skew). All eight values are bounded to `[0, 1]`; seven are similarities
(larger = more alike) and `x_slant_diff` is a distance (smaller = more alike).

| Feature | Direction | Meaning |
| --- | --- | --- |
| `sim_zone_8x8` | similarity | `1 − 0.5·L1` between 8×8 ink-fraction layouts over the ink bbox |
| `sim_zone_4x4` | similarity | Same, on a 4×4 grid |
| `sim_zone_3x3` | similarity | Same, on a 3×3 grid |
| `sim_orient_hist` | similarity | `1 − 0.5·L1` between 12-bin magnitude-weighted gradient-orientation histograms |
| `sim_slant_std` | similarity | Symmetric ratio of the stroke-orientation spread (circular std) |
| `h_proj` | similarity | `1 − 0.5·L1` between L1-normalized horizontal ink profiles |
| `v_proj` | similarity | `1 − 0.5·L1` between L1-normalized vertical ink profiles |
| `x_slant_diff` | distance | Normalized angular difference of dominant slant |

**Why this vector.** The vector was re-selected with `scripts/analyze_feature_separation.py`,
which measures each feature at the **deployed operating point** inside a *hard stratum* of
impostors that match the reference in script, length and stroke. AUC alone hid the failure
mode (same-length impostors above the threshold). Five features were **retired** because they
measure the document or the pen rather than the writer:

| Retired feature | Reason |
| --- | --- |
| `sim_ink_aspect_similarity` | symmetric ratio of *absolute* size → a same-length impostor scores highly (~15% hard leak) |
| `sim_density_similarity` | same (absolute size), ~14% hard leak |
| `sim_hu_similarity` | almost no within-script writer signal (hard AUC 0.66) |
| `x_endpoints_ratio` | hard AUC 0.69 |
| `x_junctions_ratio` | hard AUC 0.70 |

Mean stroke width was retired even earlier: it is an absolute pen property, so two writers
sharing a pen look alike while one writer using two pens looks different. The absolute scalars
(`aspect`, `density`, `endpoint_density`, `junction_density`, `hu`) are still computed/cached so
the audit can recompute the retired vector.

**Implementation notes.** Zone grids are laid over the *tight ink bbox*, so the feature measures
*where* the ink sits rather than how large the signature is — three nested resolutions are kept
because the coarse grid is robust to stroke jitter and the fine grid is sensitive to it.
Skeletonization prefers `cv2.ximgproc.thinning` and otherwise falls back to a **pure-NumPy
Zhang–Suen** implementation (no extra dependency). Endpoints/junctions are counted from the
**Rutovitz crossing number** (a plain 8-neighbour count miscounts diagonal strides as junctions).
Slant is a doubled-angle circular mean over Sobel gradients restricted to a dilated ink region;
one Sobel pass feeds `sim_slant_std` and `sim_orient_hist`. An image with no ink raises
`ValueError` so a blank crop is routed to review.

### 6.3 Fusion rules (`scoring/fusion.py`)

Three rules combine `S_deep` with `mean(H_hand)` (the "higher is more similar" handcrafted
vector, with `x_slant_diff` inverted first):

| Rule | Score | Fitted parameters |
| --- | --- | --- |
| `weighted` | `w1·S_deep + w2·mean(H_hand)`, `w1 + w2 = 1` | `w1`, grid-searched |
| `logistic` | `sigmoid(c0·S_deep + Σ ci·H_hand_i + b)` | all coefficients (plain JSON, no pickled estimator) |
| `min` | `min(S_deep, mean(H_hand))` | none — a parameter-free veto |

`min`/`logistic` are applied **per reference pair and then averaged**, matching the deep
baseline's protocol (`scoring.fusion.score_queries`). Near-duplicate features (`|r| ≥ 0.95`) are
dropped deterministically before a logistic fit. The `min` rule targets same-length random
false accepts — a high deep score cannot carry weak hand evidence over the threshold — but after
the leaky features were retired it lost to the deployed `weighted` rule, so it exists, fitted
and tested, but is **not deployed**.


### 6.4 The shipped config (`fusion.json`)

The deployed config is **weighted**, deep `0.6` / hand `0.4`, **threshold `0.8471`** (an
out-of-fold threshold calibrated to a **3% FAR budget on skilled forgeries** over the validation
signers). It is mirrored into `Streamlit app/fusion.json`. Running `evaluate.py` or
`fit_fusion.py` **without** `--fusion-config` takes the deep-only path and leaves the baseline
unchanged (descriptors are not even computed).

### 6.5 Evaluation protocol and metrics (`training/evaluate.py`)

The evaluator mimics deployment: for each test signer it enrolls `N` genuine signatures as
references (`--references`). Which ones are chosen is set by `--reference-selection`
(default `medoid`; also `first` and `quality`): `medoid` enrolls the most representative
genuine image and then greedily adds the images that best cover the rest of the signer's
genuine distribution, while `first` takes the leading manifest rows. It then scores every
held-out query against them and aggregates. Queries are drawn from three categories,
**reported separately**:

| Category | Expected | Meaning |
| --- | --- | --- |
| Genuine | accept | Held-out genuine signatures of the enrolled signer |
| Random forgery | reject | Genuine signatures of *other* signers (impostor separation) |
| Skilled forgery | reject | Deliberate imitations of the enrolled signer (the hardest case) |

Reported metrics: FAR (random and skilled), FRR, EER, and the count of each query family, at a
threshold chosen on the **validation** split and applied unchanged to the test split. One run
prints the deep baseline block and, when a fusion config is supplied, a `fusion` block next to
it. `--fused-only` and `--split test` combine into a fused-only test report that needs no
validation split (the threshold then comes from the config or `--threshold`). The evaluator also
warns if `--already-preprocessed` disagrees with the config's recorded provenance (train/serve
skew guard).

`training/evaluate_per_dataset.py` gives the same breakdown **per dataset** (`--group-depth`
names a dataset as the leading N path components under `--image-root`; use `1`), so a regression
in one script cannot hide behind the pooled number. It honours `--reference-selection` too
(default `medoid`), so every slice is enrolled with the identical protocol as the pooled report,
and it prints the same train/serve-skew warning when the fusion config's recorded
`reference_selection` disagrees with the flag.

---


## 7. Fitting the fusion config (`training/fit_fusion.py`)

The fitter runs on the **validation split only**. `--cv-folds` (default 5) measures the fused
score out-of-fold with signer-grouped folds, so the stored threshold is not the optimistic
in-sample one, and the **test split is never touched**. `--fusion-type weighted|logistic|min|all`
selects the rule(s); `all` fits all three and keeps the best out-of-fold rule.
`--target-far` calibrates the stored threshold to a FAR budget (default operating point is the
EER). The saved config records its full provenance in `metadata` (`already_preprocessed`,
`references`, `reference_selection`, `fusion_type`, `cv_folds`, `out_of_fold_eer`, signer/pair counts, checkpoint and
manifest paths), which the evaluator uses to detect train/serve skew.

The config is serialized as **plain JSON** (no pickled estimator), so it is portable and
auditable.

---

## 8. Scripts (`scripts/`)

| Script | Purpose |
| --- | --- |
| `analyze_feature_separation.py` | Per-feature audit at the operating point (hard stratum, FAR-budget columns, composed rows, `--fusion-config`). |
| `analyze_genuine_random.py` | Reviews genuine-vs-genuine-of-another-signer pairs from a per-pair CSV; writes CSV + a self-contained base64 HTML report. |
| `analyze_random_false_accepts.py` | Replays the enrollment protocol on the test split; logs random false accepts, classifies them (`single_reference` / `all_refs_similar` / `mixed`) and reports hub signers. |
| `export_ultimate_pairs.py` | Runs the Ultimate Test Signs benchmark and writes a per-pair CSV (deep + optional fused columns). |
| `build_report_site.py` | Builds the offline HTML report site (images + `data.js`) from that CSV. |
| `build_ultimate_test_signs.py` | Builds the 450-pair Ultimate Test Signs image set (~450 `384 × 192` PNGs); `--from-processed ROOT` builds the same set at the dataset's canvas (e.g. 512 × 256) from an already-preprocessed dataset. |

`compare_sign.py` (repo root) is a single-pair CLI: it prints `S_deep`, the eight handcrafted
features and, with `--fusion-config fusion.json`, the fused score — useful as a one-pair sanity
check that the app and the batch path agree.

---

## 9. Shipped artifacts and tools

### `fusion.json` (repo root)

The fitted, deployed fusion config: `type: weighted`, deep `0.6` / hand `0.4`,
`threshold: 0.8471`, feature list of the eight current features. Read by the Streamlit app,
`compare_sign.py`, the Ultimate Test Signs export, and the notebooks.

### Streamlit app (`Streamlit app/`)

A **standalone git repository** (its own `.git`; the parent `.gitignore` excludes
`*Streamlit*/`). It bundles copies of the inference modules (`model.py` = the encoder trimmed
from `stage3_metric_learning.py`, `preprocessing/signature_preprocessing.py`, the `scoring/`
package), the fitted `fusion.json` and `best_model.pt` (~114 MB, tracked with Git LFS). It
compares up to 2 references × 4 tests (≤8 pairs), reports the deep cosine score and the fused
score for each pair, and defaults its sliders to the shipped thresholds (deep `0.82`, fused
`0.8471`). It re-copies from the main repo when the feature vector or config changes — keep the
copies in sync.

### Ultimate Test Signs benchmark + report site

`Ultimate Test Signs/` (git-ignored) is a 450-pair set (150 genuine-genuine, 150
genuine-forge, 150 genuine-random). `scripts.export_ultimate_pairs` scores it into
`ultimate_pairs_grayscale_fusion.csv` (committed, alongside the deep-only and old-threshold
variants), and `scripts.build_report_site` renders an offline site into `ultimate_report_site/`
(git-ignored) with the pairs, images and a deep-vs-fused table.

A 512 × 256 twin of the same set is built with
`python -m scripts.build_ultimate_test_signs --from-processed data/grayscale_processed_512x256 --output "Ultimate Test Signs 512x256"`;
it holds *identical* signers and pairing (only the canvas differs), so it is what the current
`ultimate_report_site/` renders alongside the 512 × 256 checkpoint.

---

## 10. Tests (`tests/`)

Run the focused suite with `python -m unittest discover -s tests -t .` (see `SETUP.md`). The
suite covers: Stage 2.2 preprocessing and augmentation; PK batch composition and triplet mining;
handcrafted features (retired features must not return, histograms normalized, descriptor
shapes); fusion scoring, the `min` rule, and EER helpers; the analysis/export/site scripts; and
the per-dataset and Ultimate evaluators. These are implementation checks — synthetic/sample data
does not establish recognition quality.

---

## 11. Limitations and caveats

- **No data and no pretrained checkpoint are shipped.** Without a manifest, training and
  evaluation will not run. `fusion.json` describes a rule fitted on a specific checkpoint and
  preprocessing; it is only meaningful with matching inputs.
- **A similarity score is not a calibrated probability.** Calibrate thresholds on
  representative, signer-disjoint data; consider Platt/isotonic calibration if a probability is
  needed downstream.
- **Evaluation must stay signer-disjoint.** Splitting by image leaks identities and inflates
  every metric. Thresholds must be chosen on validation, never tuned on the test split.
- **The handcrafted branch assumes dark ink on a white/whitish background.** A dark-mode scan or
  a heavy stamp yields a bad ink mask and a misleading feature vector.
- **Upstream Stages 1 and 2.1 are outside this repo.** Until they are wired in, the pipeline is
  valid only on already-cropped, already-cleaned signatures.
- **One test split at references=1 drives the headline fusion numbers** — treat the direction as
  solid and the exact percentages as approximate.

