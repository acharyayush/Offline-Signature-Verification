"""Build the "Ultimate Test Signs" evaluation set from the raw datasets.

For a fixed number of *test-split* signers (from the per-dataset manifests in
``data/manifests/``) this script applies the Stage 2.2 preprocessing to the raw
signature images and writes the resulting ``384 x 192`` PNGs into a self-contained
folder tree. Strokes are grayscale by default; pass ``--binarize`` for pure black on
white (``0``/``255``).

    Ultimate Test Signs/
        Signer_001/
            Genuine/  3 genuine signatures of signer 001
            Forged/   3 skilled forgeries imitating signer 001
            Random/   3 genuine signatures of a *different* signer (negative)
        Signer_002/
        ...

Only signers whose manifest ``split`` column is ``test`` are eligible, so the set
is disjoint from the training and validation signers. The selection is
dataset-balanced and deterministic (``SEED``), and every written file is recorded
in ``Ultimate Test Signs/manifest_ultimate.csv``.

Preprocessing is :func:`preprocessing.signature_preprocessing.preprocess_signature`
-- the same function training and inference use -- so the benchmark cannot drift from
the model. The evaluation reads the stored images directly, so run it with
``python -m training.evaluate_ultimate ...`` (there is no preprocessing step at evaluation
time).

"Random" negatives are drawn from another test signer of the **same dataset**
(the repository's default ``--random-negatives within-dataset`` scope), and the
random signer is guaranteed to differ from the target signer.

An alternative source. Pass ``--from-processed ROOT`` (for example
``data/grayscale_processed_512x256``, which holds ``manifest.csv`` and the Stage 2.2 PNGs)
to assemble the *same* set from an already-preprocessed dataset instead of the raw images.
The selection, folder layout and random-negative scope are identical to the raw build, but
the PNGs are copied as-is (no re-preprocessing), so the set matches the canvas the model was
trained on. Pass an explicit ``--output`` in that mode (the raw build would otherwise
overwrite ``Ultimate Test Signs/``). Use ``--manifest-name`` when the manifest file is not
called ``manifest.csv`` -- for example ``manifest_labels_corrected_v2.csv``, the corrected
audit manifest, whose unverified forgeries are excluded and whose writers without enough
verified forgeries (SigResize) are skipped.

Usage:
    python scripts/build_ultimate_test_signs.py
    python scripts/build_ultimate_test_signs.py --num-signers 50 --per-class 3
    python scripts/build_ultimate_test_signs.py --from-processed data/grayscale_processed_512x256 \\
        --output "Ultimate Test Signs 512x256"
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2

from preprocessing.signature_preprocessing import preprocess_signature
from training.stage3_metric_learning import read_split

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
DEFAULT_OUT = REPO / "Ultimate Test Signs"

# Raw datasets with a manifest and raw images available locally.
DATASETS = ["bhsig260", "cedar", "sigresize"]
SEED = 42


def load_test_pool() -> dict[str, dict]:
    """Map each test signer to its dataset and its genuine/forgery file paths."""
    pool: dict[str, dict] = {}
    for name in DATASETS:
        manifest = DATA / "manifests" / f"{name}.csv"
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["split"] != "test":
                    continue
                entry = pool.setdefault(
                    row["signer_id"], {"dataset": name, "genuine": [], "forged": []}
                )
                bucket = "forged" if row["is_forgery"] == "true" else "genuine"
                entry[bucket].append(DATA / row["image_path"])
    for entry in pool.values():
        entry["genuine"].sort()
        entry["forged"].sort()
    return pool


def dataset_of(signer_id: str) -> str:
    """Map a processed-manifest ``signer_id`` to its dataset label.

    The processed layout stores one signer id per script, so BHSig260's two scripts
    (``bhsig_bn``, ``bhsig_hi``) collapse onto the single ``bhsig260`` label the raw build
    uses; the other datasets already match one-to-one (``cedar``, ``sigresize``, ``thai``).
    """
    prefix = signer_id.rsplit("_", 1)[0] if "_" in signer_id else signer_id
    return "bhsig260" if prefix in {"bhsig_bn", "bhsig_hi"} else prefix


def dataset_label(record) -> str:
    """Return the canonical dataset label for a processed-schema record.

    The corrected audit manifest carries an explicit ``dataset`` column, which is used
    directly. The simple processed manifest has no such column, so the label is recovered
    from the ``signer_id`` layout via :func:`dataset_of`. Both results are lower-cased to
    match :data:`DATASETS`.
    """
    if record.dataset.strip():
        return record.dataset.strip().lower()
    return dataset_of(record.signer_id)


def load_processed_pool(root: Path, manifest_name: str = "manifest.csv") -> dict[str, dict]:
    """Map each test signer of an already-preprocessed dataset to its dataset and file paths.

    ``root`` is a directory holding ``manifest_name`` (``manifest.csv`` by default) and the
    Stage 2.2 PNGs it points to -- the layout :mod:`preprocessing.preprocess_dataset`
    writes, e.g. ``data/grayscale_processed_512x256/``. A corrected audit manifest such as
    ``manifest_labels_corrected_v2.csv`` is read through the shared, schema-aware
    :func:`training.stage3_metric_learning.read_split`, so a forgery's blank ``signer_id`` is
    resolved to its verified ``target_signer_id`` and unverified forgeries are excluded.
    Only rows whose ``split`` is ``test`` and whose dataset is one of :data:`DATASETS` are
    kept, so the set stays disjoint from training and validation and mirrors the raw
    builder's dataset coverage.
    """
    root = root.expanduser().resolve()
    manifest = root / manifest_name
    if not manifest.is_file():
        raise SystemExit(f"processed manifest not found: {manifest}")
    pool: dict[str, dict] = {}
    for record in read_split(manifest, root, {"test"}):
        dataset = dataset_label(record)
        if dataset not in DATASETS:
            continue
        entry = pool.setdefault(
            record.signer_id,
            {"dataset": dataset, "genuine": [], "forged": []},
        )
        bucket = "forged" if record.is_forgery else "genuine"
        entry[bucket].append(record.image_path)
    for entry in pool.values():
        entry["genuine"].sort()
        entry["forged"].sort()
    return pool


def select_signers(pool: dict[str, dict], num: int, rng: random.Random) -> list[str]:
    """Pick ``num`` signers, keeping every dataset represented.

    Every signer of the two smaller datasets is kept and the remainder is filled
    from BHSig260, so a 50-signer set does not silently drop CEDAR/SigResize.
    """
    by_dataset: dict[str, list[str]] = {name: [] for name in DATASETS}
    for signer, entry in pool.items():
        by_dataset[entry["dataset"]].append(signer)

    selected: list[str] = []
    for name in DATASETS:
        selected.extend(sorted(by_dataset[name]))
    if len(selected) < num:
        raise SystemExit(
            f"only {len(selected)} test signers available, cannot build {num}"
        )

    # Keep the smaller datasets whole; trim the largest (BHSig260) first.
    overflow = len(selected) - num
    for name in sorted(DATASETS, key=lambda n: len(by_dataset[n]), reverse=True):
        if overflow <= 0:
            break
        drop_pool = [s for s in selected if pool[s]["dataset"] == name]
        rng.shuffle(drop_pool)
        drop = set(drop_pool[:overflow])
        selected = [s for s in selected if s not in drop]
        overflow -= len(drop)
    return sorted(selected)


def _filter_eligible(pool: dict[str, dict], per_class: int) -> tuple[dict[str, dict], int]:
    """Keep signers with at least ``per_class`` genuine and ``per_class`` forged images.

    A signer without enough skilled forgeries -- for example the SigResize writers, whose
    forgeries are unverified and dropped by the corrected manifest -- cannot fill a ``Forged``
    folder, so it is removed before selection. Returns the filtered pool and the number of
    signers that were skipped.
    """
    kept = {
        signer: entry
        for signer, entry in pool.items()
        if len(entry["genuine"]) >= per_class and len(entry["forged"]) >= per_class
    }
    return kept, len(pool) - len(kept)


def preprocess_files(
    paths: list[Path], dest: Path, count: int, *, binarize: bool = False
) -> list[Path]:
    """Preprocess ``count`` raw signatures into ``dest`` as Stage 2.2 PNGs.

    Every chosen file is read as a color image, passed through
    :func:`preprocessing.signature_preprocessing.preprocess_signature` (the same step
    training and inference use), and written as a ``384 x 192`` PNG. With ``binarize`` the
    strokes are pure black on white (``0``/``255``); otherwise the grayscale strokes are
    kept. The returned paths are the files that were written.

    Raises:
        SystemExit: If there are too few files, an image cannot be read, or it lacks ink.
    """
    dest.mkdir(parents=True, exist_ok=True)
    chosen = paths[:count]
    if len(chosen) < count:
        raise SystemExit(f"not enough files for {dest}: need {count}, have {len(paths)}")
    written = []
    for src in chosen:
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"could not read raw signature {src}")
        try:
            processed = preprocess_signature(image, binarize=binarize)
        except ValueError as error:
            raise SystemExit(f"could not preprocess {src}: {error}") from error
        target = dest / src.with_suffix(".png").name
        if not cv2.imwrite(str(target), processed):
            raise SystemExit(f"could not write preprocessed signature {target}")
        written.append(target)
    return written


def copy_files(paths: list[Path], dest: Path, count: int) -> list[Path]:
    """Copy ``count`` already Stage 2.2 PNGs into ``dest``, keeping their file names.

    Used by the ``--from-processed`` build: the pixels are copied instead of being
    re-preprocessed, so the files carry the same pixels as the dataset the model was trained
    and evaluated on. The returned paths are the files that were written.

    Raises:
        SystemExit: If there are too few files or an image cannot be read.
    """
    dest.mkdir(parents=True, exist_ok=True)
    chosen = paths[:count]
    if len(chosen) < count:
        raise SystemExit(f"not enough files for {dest}: need {count}, have {len(paths)}")
    written = []
    for src in chosen:
        image = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise SystemExit(f"could not read preprocessed signature {src}")
        target = dest / src.with_suffix(".png").name
        if not cv2.imwrite(str(target), image):
            raise SystemExit(f"could not write signature {target}")
        written.append(target)
    return written


def build(
    num: int,
    per_class: int,
    out_dir: Path,
    *,
    binarize: bool = False,
    pool: dict[str, dict] | None = None,
    copy: bool = False,
) -> None:
    """Assemble the set: select signers, place their images, and write the manifest.

    ``pool`` overrides the raw-dataset pool (used by ``--from-processed``). When ``copy`` is
    true the images are copied as-is rather than re-preprocessed, so ``pool`` must already
    point at Stage 2.2 PNGs.
    """
    rng = random.Random(SEED)
    if pool is None:
        pool = load_test_pool()
    pool, skipped = _filter_eligible(pool, per_class)
    if skipped:
        print(
            f"Skipped {skipped} signer(s) with fewer than {per_class} genuine and "
            f"{per_class} skilled-forgery images (e.g. datasets without verified forgeries)"
        )
    selected = select_signers(pool, num, rng)

    def place(paths: list[Path], dest: Path, count: int) -> list[Path]:
        if copy:
            return copy_files(paths, dest, count)
        return preprocess_files(paths, dest, count, binarize=binarize)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rows: list[dict[str, str]] = []
    for index, signer in enumerate(selected, start=1):
        entry = pool[signer]
        signer_dir = out_dir / f"Signer_{index:03d}"

        genuine = place(entry["genuine"], signer_dir / "Genuine", per_class)
        forged = place(entry["forged"], signer_dir / "Forged", per_class)

        # Random negatives: genuine signatures of a different signer in the same dataset.
        candidates = [
            s
            for s in selected
            if s != signer and pool[s]["dataset"] == entry["dataset"]
        ]
        if not candidates:
            raise SystemExit(f"no random-negative signer for {signer}")
        random_signer = rng.choice(candidates)
        random_files = place(
            pool[random_signer]["genuine"], signer_dir / "Random", per_class
        )

        for kind, files in (
            ("genuine", genuine),
            ("forged", forged),
            ("random", random_files),
        ):
            source_signer = signer if kind != "random" else random_signer
            for target in files:
                rows.append(
                    {
                        "folder": signer_dir.name,
                        "class": kind,
                        "source_dataset": entry["dataset"],
                        "source_signer": source_signer,
                        "image_path": target.relative_to(out_dir).as_posix(),
                    }
                )

    with (out_dir / "manifest_ultimate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "folder",
                "class",
                "source_dataset",
                "source_signer",
                "image_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Built {len(selected)} signers under {out_dir}")
    style = "binarized" if binarize else ("preprocessed" if copy else "grayscale")
    print(f"Wrote {len(rows)} {style} rows to {out_dir / 'manifest_ultimate.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-signers", type=int, default=50)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--binarize",
        action="store_true",
        help="Write pure black-on-white (0/255) PNGs instead of grayscale strokes.",
    )
    parser.add_argument(
        "--from-processed",
        type=Path,
        default=None,
        metavar="ROOT",
        help=(
            "Build from an already Stage 2.2 dataset root (holding manifest.csv and its "
            "PNGs, e.g. data/grayscale_processed_512x256) instead of the raw datasets. The "
            "PNGs are copied as-is, so the root's canvas must match the model. Requires an "
            "explicit --output so the default set is not overwritten."
        ),
    )
    parser.add_argument(
        "--manifest-name",
        default="manifest.csv",
        help=(
            "Manifest file name inside --from-processed ROOT. Defaults to manifest.csv; use "
            "manifest_labels_corrected_v2.csv for the corrected audit dataset."
        ),
    )
    args = parser.parse_args()
    if args.from_processed is not None:
        if args.binarize:
            parser.error("--binarize only applies to the raw-dataset build")
        if args.output == DEFAULT_OUT:
            parser.error(
                "--from-processed needs an explicit --output; the default would overwrite "
                f"{DEFAULT_OUT}"
            )
        pool = load_processed_pool(args.from_processed, args.manifest_name)
        build(args.num_signers, args.per_class, args.output, pool=pool, copy=True)
        return
    build(args.num_signers, args.per_class, args.output, binarize=args.binarize)


if __name__ == "__main__":
    main()
