# Setup

Everything needed to install, prepare data, train, and evaluate the offline signature
verification pipeline. For the architecture behind these commands, see
[`DOCS.md`](./DOCS.md).

---

## 1. Prerequisites

- **Python 3.11** (the project was developed on 3.11).
- **git** and, for the Streamlit app, **Git LFS** (`git lfs install`) to fetch
  `best_model.pt`.
- A CUDA GPU is recommended for training; CPU works for tests and small runs.

## 2. Local environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the core stack: `torch`, `torchvision`, `timm`, `opencv-python`,
`scikit-learn`, `albumentations`.

In VS Code, select `.venv/bin/python` as the workspace interpreter.

**Device selection.** `--device auto` uses CUDA when available and CPU otherwise. On Apple
Silicon an MPS device can be forced with `--device mps`, but the installed PyTorch build
crashed during an MPS ConvNeXt forward pass, so use CPU (or CUDA) unless MPS is confirmed on
your machine. The first pretrained run may download ConvNeXt weights.

## 3. Prepare data

The repo ships **no images**. You describe your dataset with a CSV **manifest**
(`image_path, signer_id, is_forgery, split` — see [`DOCS.md` §5](./DOCS.md#5-data-and-the-manifest)).
Keep signers disjoint across `train`/`val`/`test`.

### 3a. Build manifests for public datasets (BHSig260, CEDAR, SigResize, Thai)

```bash
mkdir -p data/manifests          # build_manifests.py expects this folder to exist
python -m preprocessing.build_manifests     # writes data/manifests/*.csv + data/manifest.csv
```

### 3b. Preprocess into Stage 2.2 output

```bash
# Grayscale strokes (keeps pen pressure) -> data/grayscale_processed/
python -m preprocessing.preprocess_dataset \
  --manifest data/manifest_three.csv \
  --image-root data \
  --output-dir data/grayscale_processed \
  --grayscale
```

Drop `--grayscale` for pure black/white (`0/255`) output (BHSig260 is already binary). The
output always uses the current Stage 2.2 preprocessing: white background, true grayscale ink
(if `--grayscale`), `192 × 384` canvas.

Sanity check:

```bash
python - <<'PY'
import csv, collections
rows = list(csv.DictReader(open("data/grayscale_processed/manifest.csv")))
print("rows   ", len(rows))
print("splits ", collections.Counter(r["split"] for r in rows))
print("datasets", collections.Counter(r["image_path"].split("/")[0] for r in rows))
PY
```

`data/` is git-ignored — nothing here is committed.

## 4. Run the tests

```bash
python -m unittest discover -s tests -t .
```

The suite is CPU-only and fast. You can also try the preprocessing demo on the bundled sample
images (it writes the git-ignored `preprocessed_outputs/`):

```bash
python -m preprocessing.demo_outputs
```

## 5. Train (Stage 3)

```bash
python -m training.train_siamese \
  --manifest data/grayscale_processed/manifest.csv \
  --already-preprocessed \
  --output-dir checkpoints/stage3 \
  --device cuda \
  --augment --augment-strength standard
```

Defaults: 5 frozen-backbone warm-up epochs (semi-hard mining), then 20 epochs with the last two
backbone stages unfrozen (batch-hard mining); batch = 12 signers × 4 genuine + up to 2 skilled
forgeries. The best checkpoint is chosen by signer-disjoint validation loss and saved to
`checkpoints/stage3/best_model.pt`.

Useful flags: `--phase1-epochs`, `--phase2-epochs`, `--signers-per-batch`,
`--genuine-per-signer`, `--forgeries-per-signer`, `--margin`, `--workers`, `--seed`,
`--no-pretrained`, `--balance-datasets`. Drop `--signers-per-batch` to 8 on CUDA OOM.

Quick CPU smoke run (validates the CLI, not model quality):

```bash
python -m training.train_siamese \
  --manifest data/grayscale_processed/manifest.csv --already-preprocessed \
  --output-dir checkpoints/stage3-smoke \
  --device cpu --no-pretrained --phase1-epochs 1 --phase2-epochs 0
```

## 6. Fit the fusion config (Stage 4)

Fits on the **validation split only** with signer-grouped cross-validation.

```bash
python -m training.fit_fusion \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/grayscale_processed/manifest.csv \
  --already-preprocessed \
  --fusion-type all \
  --cv-folds 5 \
  --output checkpoints/fusion/fusion.json
```

`--fusion-type weighted|logistic|min|all` (`all` fits all three and keeps the best out-of-fold
rule). `--target-far` calibrates the threshold to a FAR budget instead of the EER.

### Canvas selection (512x256 default, 384x192 opt-in)

The shipped Stage 2.2 canvas is **512x256**. A dataset and checkpoint produced at that canvas
(for example `data/grayscale_processed_512x256/`, whose `best_model.pt` records
`preprocessing.target_size = [512, 256]`) are read with no extra flags: the shared loader expects
256x512 files and `preprocess_signature` writes that canvas. The commands below export
`SIGNATURE_TARGET_SIZE=512x256` explicitly for reproducibility and to keep the loader, the
checkpoint provenance and the report in agreement:

```bash
SIGNATURE_TARGET_SIZE=512x256 python -m training.fit_fusion \
  --checkpoint data/grayscale_processed_512x256/best_model.pt \
  --manifest data/grayscale_processed_512x256/manifest.csv \
  --already-preprocessed --fusion-type all --cv-folds 5 --target-far 0.03 \
  --output fusion_512x256.json

SIGNATURE_TARGET_SIZE=512x256 python -m training.evaluate \
  --checkpoint data/grayscale_processed_512x256/best_model.pt \
  --manifest data/grayscale_processed_512x256/manifest.csv \
  --already-preprocessed --references 5 --target-far 0.03 \
  --fusion-config fusion_512x256.json --fusion-report report_512x256.json
```

`SIGNATURE_TARGET_SIZE` is read by every CLI (train, fit, evaluate, the export scripts). At the
default canvas it is optional; to read the earlier **384x192** artefacts instead, export
`SIGNATURE_TARGET_SIZE=384x192`. Its value must be `WIDTHxHEIGHT` with both sides a multiple of
32 (ConvNeXt's total stride); see
`preprocessing.signature_preprocessing.resolved_target_size`.

## 7. Evaluate

```bash
# Deep baseline + fused block in one run
python -m training.evaluate \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/grayscale_processed/manifest.csv \
  --already-preprocessed \
  --fusion-config checkpoints/fusion/fusion.json \
  --fusion-report checkpoints/fusion/report.json
```

Per-dataset breakdown:

```bash
python -m training.evaluate_per_dataset \
  --checkpoint checkpoints/stage3/best_model.pt \
  --manifest data/grayscale_processed/manifest.csv --already-preprocessed \
  --references 2 --group-depth 1 \
  --fusion-config checkpoints/fusion/fusion.json \
  --report checkpoints/fusion/per_dataset.json
```

Fused-only test report (needs no validation split; threshold from the config):

```bash
python -m training.evaluate \
  --checkpoint best_model.pt \
  --manifest data/grayscale_processed/manifest.csv --already-preprocessed \
  --references 1 --fusion-config fusion.json --split test --fused-only
```

## 8. Single-pair comparison

```bash
python compare_sign.py a.png b.png --checkpoint best_model.pt
python compare_sign.py a.png b.png --already-preprocessed --fusion-config fusion.json
```

## 9. Ultimate Test Signs benchmark + report site

```bash
python -m scripts.build_ultimate_test_signs          # writes "Ultimate Test Signs/" (git-ignored)

python -m scripts.export_ultimate_pairs --checkpoint ultimate_best_model.pt \
    --manifest "Ultimate Test Signs/manifest_ultimate.csv" \
    --image-root "Ultimate Test Signs" --fusion-config fusion.json \
    --output ultimate_pairs_grayscale_fusion.csv

python -m scripts.build_report_site --csv ultimate_pairs_grayscale_fusion.csv \
    --image-root "Ultimate Test Signs" --model ultimate_best_model.pt \
    --site-dir ultimate_report_site
```

Both `Ultimate Test Signs/` and `ultimate_report_site/` are git-ignored; the resulting CSV is
committed.

### 512x256 variant of the same benchmark

`--from-processed` rebuilds the same 50 signers, per-class counts and random-negative pairing
as an already Stage 2.2 dataset at *its* canvas (here 512x256), so it lines up with the 512x256
checkpoint. It copies the PNGs instead of re-preprocessing them and requires an explicit
`--output` (otherwise it would overwrite the default set):

```bash
python -m scripts.build_ultimate_test_signs --from-processed data/grayscale_processed_512x256 \
    --output "Ultimate Test Signs 512x256"

SIGNATURE_TARGET_SIZE=512x256 python -m scripts.export_ultimate_pairs \
    --checkpoint data/grayscale_processed_512x256/best_model.pt \
    --manifest "Ultimate Test Signs 512x256/manifest_ultimate.csv" \
    --image-root "Ultimate Test Signs 512x256" \
    --fusion-config fusion_512x256.json \
    --output ultimate_pairs_grayscale_512x256_fusion.csv

python -m scripts.build_report_site --csv ultimate_pairs_grayscale_512x256_fusion.csv \
    --image-root "Ultimate Test Signs 512x256" \
    --model data/grayscale_processed_512x256/best_model.pt \
    --site-dir ultimate_report_site
```

`export_ultimate_pairs` validates the images against the active canvas
(`SIGNATURE_TARGET_SIZE`), so the variable must be set for the 512x256 set. `build_report_site`
overwrites `data/` but leaves the static `index.html`/`app.js`/`styles.css` in place, so remove
a stale `images/` (and `model/`) first when the new run reuses the same relative paths.

## 10. Streamlit app (standalone)

The app lives in `Streamlit app/` (its own git repo). It needs `best_model.pt` and `fusion.json`
beside `streamlit_app.py`.

```bash
cd "Streamlit app"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the printed URL (default http://localhost:8501) and upload references + tests. If
`best_model.pt` shows an LFS error, run `git lfs install && git lfs pull`.

## 11. Kaggle

Kaggle provides a free GPU. `data/` and `checkpoints/` are git-ignored, so the dataset is not
pushed through git: preprocess **once locally**, upload the processed output as a **private
Kaggle dataset**, and attach it read-only.

1. Package a **flat** upload zip (`manifest.csv` at the root, image folders beside it):

   ```bash
   python - <<'PY'
   import zipfile
   from pathlib import Path
   src, out = Path("data/grayscale_processed").resolve(), Path("data/grayscale-upload.zip")
   with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
       zf.write(src / "manifest.csv", "manifest.csv")
       for path in sorted(src.rglob("*.png")):
           zf.write(path, path.relative_to(src).as_posix())
   print("wrote", out, round(out.stat().st_size / 2**20, 1), "MiB")
   PY
   ```

2. Upload it as a private dataset (e.g. `signature-verification-processed`); it mounts at
   `/kaggle/input/signature-verification-processed/`.
3. In a notebook, clone the repo, install only the missing extras (**do not**
   `pip install -r requirements.txt` on Kaggle — it can break the preinstalled CUDA torch), and
   run the same CLIs as above with `--manifest {PROCESSED}/manifest.csv --already-preprocessed`.

Ready-to-run notebooks are in [`kaggle/`](../kaggle) (`train_and_evaluate.ipynb`,
`genuine_random_review.ipynb`, `random_false_accepts_review.ipynb`, `evaluate_stage3_models.ipynb`).

## 12. Gotchas

- **Match preprocessing between training and inference.** Feeding already-preprocessed PNGs
  without `--already-preprocessed` silently re-runs Stage 2.2 and skews the distribution.
- **Never split by image.** Splits must be signer-disjoint; validate thresholds on validation
  only.
- **Keep the seed, manifest, preprocessing flags, device and versions fixed** for reproducible
  runs. CPU/supported CUDA enable deterministic Torch algorithms; MPS does not.
- `preprocessing/build_manifests.py` needs `data/manifests/` to exist (it is a script, not an
  argparse CLI) — hence the `mkdir -p`.

