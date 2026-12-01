"""Tests for the "Ultimate Test Signs" builder, including its ``--from-processed`` mode.

:mod:`scripts.build_ultimate_test_signs` assembles the benchmark from the raw datasets. The
``--from-processed`` mode assembles the *same* set from an already Stage 2.2 dataset (for
example ``data/grayscale_processed_512x256``), copying the PNGs instead of re-preprocessing
them. These tests pin the parts that mode relies on: the signer-id -> dataset mapping, the
test-only/supported-dataset filtering, the verbatim file copy, and the folder layout and
manifest the build writes.
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.build_ultimate_test_signs import (
    build,
    copy_files,
    dataset_of,
    load_processed_pool,
)


def _write_png(path: Path) -> None:
    """Write a 256x512 dark-on-white test image so shape and ink are both present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((256, 512), 255, dtype=np.uint8)
    image[100:120, 120:400] = 0
    assert cv2.imwrite(str(path), image)


def _processed_root(directory: str) -> Path:
    """Create a tiny processed dataset root and return its path.

    Two ``bhsig260`` signers with three genuine and three forged test signatures each, plus a
    train row and a ``thai`` row that the pool must ignore.
    """
    root = Path(directory)
    rows: list[dict[str, str]] = []
    for signer in ("bhsig_bn_001", "bhsig_bn_002"):
        for kind, flag in (("gen", "false"), ("forg", "true")):
            for index in range(1, 4):
                relative = f"BHSig260/{signer}/{kind}_{index}.png"
                _write_png(root / relative)
                rows.append(
                    {
                        "image_path": relative,
                        "signer_id": signer,
                        "is_forgery": flag,
                        "split": "test",
                    }
                )
    _write_png(root / "BHSig260/bhsig_bn_001/train_only.png")
    rows.append(
        {
            "image_path": "BHSig260/bhsig_bn_001/train_only.png",
            "signer_id": "bhsig_bn_001",
            "is_forgery": "false",
            "split": "train",
        }
    )
    _write_png(root / "Thai/thai_003/g.png")
    rows.append(
        {
            "image_path": "Thai/thai_003/g.png",
            "signer_id": "thai_003",
            "is_forgery": "false",
            "split": "test",
        }
    )
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["image_path", "signer_id", "is_forgery", "split"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return root


class DatasetOfTests(unittest.TestCase):
    def test_maps_each_script_to_its_dataset_label(self) -> None:
        self.assertEqual(dataset_of("bhsig_bn_002"), "bhsig260")
        self.assertEqual(dataset_of("bhsig_hi_051"), "bhsig260")
        self.assertEqual(dataset_of("cedar_018"), "cedar")
        self.assertEqual(dataset_of("sigresize_007"), "sigresize")
        self.assertEqual(dataset_of("thai_003"), "thai")


class LoadProcessedPoolTests(unittest.TestCase):
    def test_keeps_only_test_rows_of_supported_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pool = load_processed_pool(_processed_root(directory))

        self.assertEqual(set(pool), {"bhsig_bn_001", "bhsig_bn_002"})
        entry = pool["bhsig_bn_001"]
        self.assertEqual(entry["dataset"], "bhsig260")
        self.assertEqual(len(entry["genuine"]), 3)
        self.assertEqual(len(entry["forged"]), 3)

    def test_missing_manifest_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                load_processed_pool(Path(directory))


class CopyFilesTests(unittest.TestCase):
    def test_copies_the_requested_count_and_keeps_the_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for index in range(4):
                path = root / f"sig_{index}.png"
                _write_png(path)
                sources.append(path)
            dest = root / "out"

            written = copy_files(sources, dest, 3)

            self.assertEqual(len(written), 3)
            self.assertEqual(
                sorted(path.name for path in dest.glob("*.png")),
                ["sig_0.png", "sig_1.png", "sig_2.png"],
            )
            for name in ("sig_0.png", "sig_1.png", "sig_2.png"):
                np.testing.assert_array_equal(
                    cv2.imread(str(dest / name), cv2.IMREAD_GRAYSCALE),
                    cv2.imread(str(root / name), cv2.IMREAD_GRAYSCALE),
                )

    def test_too_few_files_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sig.png"
            _write_png(path)
            with self.assertRaises(SystemExit):
                copy_files([path], root / "out", 3)


class BuildFromPoolTests(unittest.TestCase):
    def test_writes_the_expected_layout_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _processed_root(directory)
            pool = load_processed_pool(root)
            out = Path(directory) / "set"

            build(2, 3, out, pool=pool, copy=True)

            with (out / "manifest_ultimate.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2 * 9)
            self.assertEqual(
                {row["folder"] for row in rows}, {"Signer_001", "Signer_002"}
            )
            self.assertEqual({row["source_dataset"] for row in rows}, {"bhsig260"})
            counts: dict[str, dict[str, int]] = {}
            for row in rows:
                counts.setdefault(row["folder"], {}).setdefault(row["class"], 0)
                counts[row["folder"]][row["class"]] += 1
            for folder in counts:
                self.assertEqual(counts[folder], {"genuine": 3, "forged": 3, "random": 3})

            self.assertEqual(len(list(out.rglob("*.png"))), 2 * 9)
            sample = next((out / "Signer_001" / "Genuine").glob("*.png"))
            self.assertEqual(
                cv2.imread(str(sample), cv2.IMREAD_GRAYSCALE).shape, (256, 512)
            )


if __name__ == "__main__":
    unittest.main()
