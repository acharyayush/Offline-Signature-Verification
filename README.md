# Offline Signature Verification

## What this repository does (start here)

This is an **offline signature verification (OSV)** project for bank cheques. Given a
signature cropped from a scanned cheque, it answers one question: *does this signature
match the account holder's known reference signatures, or is it likely a forgery?*

It does **not** classify signatures into identity classes. Instead it *learns an
embedding space*: a shared-weight neural network maps every signature to a
512-dimensional vector, and signatures written by the same person end up close
together while signatures from different people (and forgeries) land farther apart.
Verification is then just a similarity comparison (cosine similarity) between the
cheque signature and one or more stored reference signatures.

### Key facts for a first-time reader

- **No images or trained weights are included.** This repository is code only. You
  supply your own signature dataset and describe it with a small CSV *manifest*.
- **The pipeline has four stages, and only part of it lives here.** Signature
  detection and artifact cleaning are done *upstream* (for example with YOLO) and are
  outside this repo. What is implemented here is preprocessing (stage 2.2), the
  metric-learning model and training (stage 3), and evaluation (stage 4).
- **This is a decision-support / research tool, not a production fraud system.** A
  similarity score is not a calibrated probability, and the decision thresholds must be
  calibrated on representative, signer-disjoint data before any operational use.

### The pipeline at a glance

| Stage | Responsibility | Status |
| --- | --- | --- |
| 1. Signature extraction | Detect and crop the signature from the cheque (e.g. YOLO). | Upstream, outside this repo |
| 2.1 Artifact cleaning | Remove stamps, printed lines, and noise from the crop. | Upstream, outside this repo |
| 2.2 Image preprocessing | Grayscale normalization, tight ink crop, aspect-aware resize to `384 × 192`. | Implemented in [`preprocessing/`](./preprocessing) |
| 3. Deep metric learning | Train a ConvNeXt-Tiny Siamese encoder that outputs L2-normalized 512-D embeddings. | Implemented in [`training/`](./training) |
| 4. Scoring & verification | Compare embeddings with cosine similarity; optionally fuse handcrafted geometric features; evaluate FAR / FRR / EER. | Implemented in [`training/evaluate.py`](./training/evaluate.py) and [`scoring/`](./scoring) |

### Repository layout

```text
Signature-Verification/
├── README.md             This file: project overview + Stage 3 details
├── requirements.txt      PyTorch, torchvision, timm, OpenCV, scikit-learn, Albumentations
├── docs/
│   ├── SETUP.md                     Install, prepare data, train, evaluate, Kaggle, the app
│   └── DOCS.md                      Full architecture: pipeline, model, scoring, evaluation
├── scoring/
│   ├── __init__.py
│   ├── handcrafted_features.py      Ink mask, thinning, 8 geometric similarity features
│   ├── fusion.py                    Weighted / logistic fusion, enrollment protocol, pair matrix
│   └── metrics.py                   Shared FAR / FRR / EER helpers
├── preprocessing/
│   ├── signature_preprocessing.py   Stage 2.2: grayscale normalize + aspect-aware resize
│   ├── augmentation.py              Training-only augmentation (tilt, pen width, warp, photometric)
│   ├── build_manifests.py           Build the BHSig260 manifest and merge per-dataset manifests
│   ├── preprocess_dataset.py        One-time: raw dataset -> 192x384 PNGs + processed manifest
│   └── demo_outputs.py              Demo: preprocess the sample JPEGs
├── training/
│   ├── stage3_metric_learning.py    Model, dataset, PK batch sampler, triplet loss
│   ├── train_siamese.py             Training CLI (two-phase warm-up + fine-tune)
│   ├── evaluate.py                  FAR / FRR / EER on signer-disjoint splits
│   └── fit_fusion.py                Fit a fusion config on the validation split
├── tests/
│   ├── test_signature_preprocessing.py  Tests for whitening + augmentation
│   ├── test_stage3_metric_learning.py   Focused tests for sampling and triplet mining
│   ├── test_handcrafted_features.py     Tests for ink mask, thinning, and pair features
│   └── test_score_fusion.py             Tests for fusion scoring and EER helpers
└── sample_images/         Two sample signature JPEGs used by the preprocessing demo
```

### How it works, step by step

1. **Preprocess (stage 2.2).** `preprocess_signature` converts a crop to grayscale
   (dark ink on white, keeping grayscale stroke intensity), forces the estimated paper
   background to pure white while leaving every ink pixel byte-for-byte unchanged,
   crops tightly to the ink with a small margin, and resizes without
   stretching onto a `384 × 192` white canvas. `to_model_input` then replicates the
   single channel to 3 channels and applies ImageNet normalization, producing the
   `3 × 192 × 384` tensor the model expects. Empty crops raise `ValueError` so they can
   be routed to human review.
2. **Train (stage 3).** `python -m training.train_siamese` reads a signer-disjoint CSV
   manifest and trains the encoder in two phases: first the ConvNeXt backbone is frozen
   and only the projection head is trained with semi-hard triplet mining; then the last
   two backbone stages are unfrozen and training continues with batch-hard mining.
   Batches are signer-balanced (`P` signers, `K` genuine signatures each, plus up to `F`
   skilled forgeries of that signer). Skilled forgeries are only ever used as *negatives*.
3. **Score (stage 4).** At inference, the cheque signature and the stored references are
   embedded and compared by cosine similarity. `SiameseSignatureModel.compare` returns
   these pairwise similarities. Multiple references are aggregated (for example, averaged).
4. **Evaluate.** `python -m training.evaluate` enrolls `N` genuine signatures of each
   signer as references (`--references`). Which ones are chosen is set by
   `--reference-selection` (default `medoid`; also `first` and `quality`): `medoid`
   enrolls the most representative genuine image and then greedily adds the images that
   best cover the rest of the signer's genuine distribution, rather than taking the
   leading manifest rows. It reports FAR, FRR, and EER separately for genuine queries,
   random forgeries, and skilled forgeries. The threshold is chosen at the EER on the
   validation signers and applied unchanged to the test signers.


### Quick start

```bash
# 1. Create the environment (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2. Try the preprocessing demo on the bundled sample images
python -m preprocessing.demo_outputs        # writes preprocessed_outputs/

# 3. Run the focused unit tests
python -m unittest discover -s tests -t .

# 4. Train (requires your own signer-disjoint manifest; see the Manifest section below)
python -m training.train_siamese \
  --manifest data/manifest.csv \
  --output-dir checkpoints/stage3
```

### Important limitations

- The repository ships **no signature data and no pretrained checkpoint**; the manifest
  is required before training or evaluation will run.
- Public datasets such as **BHSig260** are prepared with
  `preprocessing/build_manifests.py` and `preprocessing/preprocess_dataset.py`; training
  and inference must use the **same** preprocessing settings or you will get train/serve skew.
- Evaluation must be **signer-disjoint** (never split by image), and thresholds must be
  chosen on validation data, never tuned on the test set.

For the setup, data preparation, training and evaluation commands, see
[`docs/SETUP.md`](./docs/SETUP.md); for the full architecture, the manifest format, the model,
the scoring/fusion design and the evaluation protocol, see [`docs/DOCS.md`](./docs/DOCS.md).


## Stage 3: ConvNeXt-Tiny metric learning

Stage 3 is implemented as a shared-weight ConvNeXt-Tiny encoder with a normalized
512-dimensional projection head, signer-balanced batches, and semi-hard then
batch-hard triplet mining. Training data is described by a CSV manifest; the
repository does not include signature images.

### Environment

Use Python 3.11 and an isolated virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` as the workspace interpreter. `--device
auto` selects CUDA when available and otherwise CPU. You can explicitly pass
`--device mps` on Apple Silicon, but the MPS forward pass crashed with the
installed PyTorch build during validation here; use CPU unless MPS works on
your macOS/PyTorch combination. The first pretrained run may download
ConvNeXt weights.

### Manifest

Create a CSV with the required columns:

```csv
image_path,signer_id,is_forgery,split
signatures/signer_001/genuine_01.png,signer_001,false,train
signatures/signer_001/genuine_02.png,signer_001,false,train
signatures/signer_002/forged_01.png,signer_002,true,train
signatures/validation/signer_101/genuine_01.png,signer_101,false,val
```

Relative image paths are resolved from the manifest's directory (or
`--image-root`). `signer_id` on a skilled forgery must identify the signer being
imitated. Keep each signer in exactly one split; optional `test` rows are not
used for training or validation. Include at least two distinct validation
signers with two genuine images each, and enough training signers with the
requested number of genuine images for each batch.

The **corrected audit manifest** used for the public-dataset runs
(`manifest_labels_corrected_v2.csv`) is also supported and is detected automatically from its
header. There a forgery row leaves `signer_id` blank and names the imitated writer in
`target_signer_id`, with `target_mapping_status` recording the evidence. A forgery is kept
only when its mapping is `verified` and the target writer has a genuine sample in the same
split; unverified, unknown and malformed mappings are excluded. The kept target is regrouped
onto `signer_id`, so every consumer (training, evaluation, fusion) works unchanged.

By default, images are read as Stage 2.1 outputs and passed through
`preprocess_signature` using the same Stage 2.2 path as inference. Stage 2.2
preserves the signature's true grayscale stroke intensity so pressure and ink flow
are not lost: `whiten_background` forces the estimated paper background to pure
white while returning every ink pixel **unchanged** (it does not rescale ink by the
local background). For already preprocessed 192x384
grayscale images, pass `--already-preprocessed`. The preprocessing assumes dark
signatures on a white or whitish background. The legacy `--ink` option remains
accepted for compatibility but is ignored. Pass `background_mode="flatten"` to
`preprocess_signature` to use the previous flat-field correction instead (kept for
ablation only).

Training can be augmented with `--augment` (and `--augment-strength light|standard|strong`).
Augmentation applies to the **training split only** and is limited to four transforms, one
per real-world cause of variation: rotation (up to 20° for `standard` -- the cheque tilt),
pen stroke width, ink contrast (pen pressure) and blur (scan quality). Shear, perspective,
elastic warping, gamma and noise were removed: gamma duplicated ink contrast, and the
others added variation these datasets do not exhibit. Each augmented image is re-whitened
and re-fitted through the same crop + resize as inference, so the representation contract
is unchanged.

### Train

```bash
python -m training.train_siamese \
  --manifest data/manifest.csv \
  --output-dir checkpoints/stage3
```

Defaults follow the plan: 5 frozen-backbone warm-up epochs with semi-hard
mining, then 20 epochs with the final two backbone stages unfrozen and
batch-hard mining. The default batch uses 12 signers, 4 genuine samples per
signer, and up to 2 skilled forgeries per signer. Adjust batch size and epoch
counts for available data and hardware. Checkpoints are selected by
signer-disjoint validation loss (always computed with batch-hard mining so
warm-up and fine-tune losses are comparable) and written to `checkpoints/stage3/best_model.pt`.

Run the focused checks with:

```bash
python -m unittest discover -s tests -t .
```

## Stage 4: Score-level fusion (optional)

The deep cosine score alone is already a strong baseline. On skilled forgeries it can
still be improved by fusing in cheap, interpretable handcrafted evidence computed from
the same preprocessed `384 × 192` grayscale image. The fusion module lives in
[`scoring/`](./scoring) and is entirely optional: without `--fusion-config` the deep
baseline numbers are unchanged.

### What is fused

Eight handcrafted features per `(reference, query)` pair, all in `[0, 1]`:

| Feature | Meaning |
| --- | --- |
| `sim_zone_8x8` | `1 - 0.5 * L1` between 8x8 ink-fraction layouts over the ink bbox |
| `sim_zone_4x4` | Same, on a 4x4 grid |
| `sim_zone_3x3` | Same, on a 3x3 grid |
| `sim_orient_hist` | `1 - 0.5 * L1` between 12-bin magnitude-weighted orientation histograms |
| `sim_slant_std` | Symmetric ratio of the orientation spread (circular std) of the strokes |
| `h_proj` | `1 - 0.5 * L1` between L1-normalised horizontal ink profiles |
| `v_proj` | `1 - 0.5 * L1` between L1-normalised vertical ink profiles |
| `x_slant_diff` | Normalised angular difference of dominant slant (distance, not similarity) |

The vector was re-selected with `scripts/analyze_feature_separation.py`, which measures each
feature at the deployed operating point inside a *hard* stratum of impostors matching the
reference in script, length and stroke. Five features were retired because they measure the
document or the pen rather than the writer: `sim_ink_aspect_similarity` and
`sim_density_similarity` are ratios of *absolute* size, so a same-length impostor scores
highly on them (they leaked ~15% of the hard impostors at a 3% budget), and
`sim_hu_similarity`, `x_endpoints_ratio` and `x_junctions_ratio` carried almost no
within-script writer signal (hard AUC ≤ 0.70). Mean stroke width is likewise excluded: it is
an absolute pen property, so two writers sharing a pen look alike while one writer using two
pens looks different.

Skeleton topology uses `cv2.ximgproc.thinning` when the OpenCV contrib build is present
and otherwise falls back to a pure-NumPy Zhang–Suen thinning implementation, so no extra
dependency (`opencv-contrib-python`, `scikit-image`) is required. Endpoints and junctions
are counted from the **Rutovitz crossing number** of each skeleton pixel, so a closed loop
and an ordinary diagonal stride are not miscounted as junctions. See
[`docs/DOCS.md`](./docs/DOCS.md) for the full design.

### Three fusion rules

* **weighted** — `Final = w1 * S_deep + w2 * mean(H_hand)` with `w1 + w2 = 1`. The deep
  weight is grid-searched on the validation split; ties are broken toward `w1 = 0.5` so
  the deep score is not silently discarded.
* **logistic** — a logistic regression over `[S_deep, *H_hand]`, stored as plain JSON
  coefficients (no pickled estimator). Near-duplicate features (`|r| >= 0.95`) are
  dropped deterministically before fitting.
* **min** — `Final = min(S_deep, mean(H_hand))`, a veto with no free parameters: the weaker
  modality decides, so a high deep score cannot carry weak hand evidence over the
  threshold. This is the rule that rejects a same-length random impostor whose deep score is
  high but whose geometry is not the enrolled writer's. `--fusion-type all` fits all three
  and keeps the best out-of-fold rule.

Fusion is computed **per reference pair and then averaged**, matching the protocol the
deep baseline uses.

### Fit a fusion config

```bash
python -m training.fit_fusion \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/processed/manifest.csv \
  --already-preprocessed \
  --output checkpoints/fusion/fusion.json
```

The fitter runs on the **validation split only**. `--cv-folds` (default 5) measures the
fused score out-of-fold with signer-grouped folds, so the stored threshold is not the
optimistic in-sample one. `--fusion-type both` fits both rules and keeps the one with
the lower out-of-fold EER. The test split is never touched during fitting.

### Evaluate with fusion

```bash
python -m training.evaluate \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/processed/manifest.csv \
  --already-preprocessed \
  --fusion-config checkpoints/fusion/fusion.json
```

The report prints the deep baseline block unchanged and a `fusion` block next to it, so
one run shows both results side by side. Fused decisions use the threshold stored in the
config when present; otherwise they fall back to the validation EER threshold.

Add `--fused-only` to report just the `fusion` block, and `--split test` to read only the
test split. The two combine into a fused-only test report that does not need the validation
split at all, because the threshold then comes from the config (or `--threshold`):

```bash
python -m training.evaluate \
  --checkpoint ultimate_best_model.pt \
  --manifest data/grayscale_processed/manifest.csv \
  --already-preprocessed --references 1 \
  --fusion-config fusion.json --split test --fused-only
```

The deep embedding is still computed in that mode — the fused score is a function of it, so
only the *handcrafted* descriptors and the deep *reporting* are affected.

### Which features actually carry writer signal

Fusion only helps if the handcrafted features separate *writers* rather than *scripts*.
`scripts/analyze_feature_separation.py` audits that: it replays the enrolment protocol on
the test split and ranks every production feature next to candidate features, against
three impostor families — `random_other` (a different script), `random_same` (the same
script, a different signer) and `skilled` (a deliberate forgery).

```bash
python -m scripts.analyze_feature_separation \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/processed/manifest.csv \
  --already-preprocessed --split test --references 5 \
  --length-ratio 0.9 --target-far 0.03 \
  --output feature_separation.csv
```

AUC alone hides the failures that matter, so two extras make the tail visible:

* `--length-ratio` (default `0.9`) restricts the in-script impostors to those whose ink
  aspect ratio **and** ink density are within 10% of the reference — the "same script,
  same length, similar stroke" case. Those pairs form the **hard stratum**, reported in
  the `auc_same_hard` column.
* the operating point (`--target-far`, default `0.03`, the deployed budget) adds six
  columns: `far_at_target` / `frr_at_target` calibrate the threshold on all in-script
  impostors; `far_hard_at_target` / `frr_hard_at_target` apply that *same* threshold to
  the hard stratum (the tail leak); `far_hard_own` / `frr_hard_own` recalibrate on the
  hard impostors alone and are the honest hard-case error rate. A feature with a high AUC
  but a high `frr_hard_own` is separating length, not writer identity.
