"""Focused tests for signer stratification and hard-negative mining."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from training.hard_mining import (
    mine_hard_negatives,
    order_positives,
    pair_is_hard,
    record_shape_stats,
    signer_strata,
)
from training.stage3_metric_learning import SignatureRecord


def _normalize(rows: list[list[float]]) -> np.ndarray:
    array = np.asarray(rows, dtype=np.float64)
    return array / np.linalg.norm(array, axis=1, keepdims=True)


class _ImageFixture(unittest.TestCase):
    """Writes a solid ink bar on a white 192x384 canvas and returns a record."""

    def _write(self, path: Path, *, width: int, height: int = 60) -> None:
        image = np.full((192, 384), 255, dtype=np.uint8)
        top = (192 - height) // 2
        left = (384 - width) // 2
        image[top : top + height, left : left + width] = 0
        self.assertTrue(cv2.imwrite(str(path), image))

    def _record(
        self, directory: str, signer: str, *, width: int, height: int = 60
    ) -> SignatureRecord:
        path = Path(directory) / f"{signer}.png"
        self._write(path, width=width, height=height)
        return SignatureRecord(image_path=path, signer_id=signer, is_forgery=False)


class RecordShapeStatsTests(_ImageFixture):
    def test_measures_the_ink_box(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = self._record(directory, "a", width=120, height=60)
            aspect, density = record_shape_stats(record, already_preprocessed=True)
            self.assertAlmostEqual(aspect, 2.0, places=5)
            # A solid bar fills its bounding box.
            self.assertAlmostEqual(density, 1.0, places=5)


class SignerStrataTests(_ImageFixture):
    def _two_script_records(self, directory: str):
        records = []
        script_of: dict[str, str] = {}
        for script in ("latin", "devanagari"):
            for index, width in enumerate((120, 160, 240, 320)):
                signer = f"{script}_{index}"
                records.append(self._record(directory, signer, width=width))
                script_of[signer] = script
        return records, script_of

    def test_separates_scripts_and_lengths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            records, script_of = self._two_script_records(directory)
            strata = signer_strata(
                records, script_of=script_of, bands=2, already_preprocessed=True
            )
            # Different scripts never share a stratum.
            self.assertNotEqual(
                strata["latin_0"].split("|")[0], strata["devanagari_0"].split("|")[0]
            )
            # The shortest and longest signers of one script land in different length bands.
            self.assertNotEqual(strata["latin_0"], strata["latin_3"])

    def test_bands_one_is_script_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            records, script_of = self._two_script_records(directory)
            strata = signer_strata(
                records, script_of=script_of, bands=1, already_preprocessed=True
            )
            self.assertEqual(len({strata[f"latin_{i}"] for i in range(4)}), 1)
            self.assertEqual(len({strata[f"devanagari_{i}"] for i in range(4)}), 1)

    def test_uses_median_of_genuine_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            records = [
                self._record(directory, "a", width=120),
                self._record(directory, "a", width=120),
                self._record(directory, "b", width=320),
            ]
            strata = signer_strata(records, bands=2, already_preprocessed=True)
            self.assertNotEqual(strata["a"], strata["b"])

    def test_rejects_zero_bands(self) -> None:
        with self.assertRaises(ValueError):
            signer_strata([], bands=0)


class PairIsHardTests(unittest.TestCase):
    def test_requires_both_ratios_within_tolerance(self) -> None:
        self.assertTrue(pair_is_hard((2.0, 0.5), (2.1, 0.51), tolerance=0.1))
        # Length differs by 50% -> not hard even though the stroke matches.
        self.assertFalse(pair_is_hard((2.0, 0.5), (3.0, 0.5), tolerance=0.1))
        # Stroke differs by 2x -> not hard even though the length matches.
        self.assertFalse(pair_is_hard((2.0, 0.5), (2.0, 1.0), tolerance=0.1))


class MineHardNegativesTests(unittest.TestCase):
    def _records(self):
        return [
            SignatureRecord(Path("a0.png"), "a", False),
            SignatureRecord(Path("a1.png"), "a", False),
            SignatureRecord(Path("b0.png"), "b", False),
            SignatureRecord(Path("b1.png"), "b", False),
            SignatureRecord(Path("af.png"), "a", True),
        ]

    def _embeddings(self) -> np.ndarray:
        return _normalize(
            [
                [1.0, 0.0],  # 0  a0 anchor
                [0.99, 0.14],  # 1  a1 same signer
                [0.98, 0.2],  # 2  b0 closest cross-signer
                [0.0, 1.0],  # 3  b1
                [1.0, 0.0],  # 4  a forgery (never a candidate)
            ]
        )

    def test_picks_the_hardest_cross_signer_genuine(self) -> None:
        mined = mine_hard_negatives(
            self._embeddings(), self._records(), k=2, same_stratum_only=False
        )
        # Only b's genuine are candidates: a1 (same signer) and the forgery are excluded,
        # and b0 (most similar) is harder than b1.
        self.assertEqual(mined[0], [2, 3])

    def test_same_stratum_only_filters_candidates(self) -> None:
        strata = {"a": "s1", "b": "s2"}
        mined = mine_hard_negatives(
            self._embeddings(), self._records(), k=2, strata=strata, same_stratum_only=True
        )
        # b lives in another stratum, so a's anchors have no candidate.
        self.assertNotIn(0, mined)
        self.assertNotIn(1, mined)

    def test_forgeries_are_never_anchors(self) -> None:
        mined = mine_hard_negatives(
            self._embeddings(), self._records(), k=2, same_stratum_only=False
        )
        self.assertNotIn(4, mined)

    def test_rejects_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            mine_hard_negatives(self._embeddings(), self._records()[:2], k=1)


class OrderPositivesTests(unittest.TestCase):
    def _records(self):
        return [
            SignatureRecord(Path("a0.png"), "a", False),
            SignatureRecord(Path("a1.png"), "a", False),
            SignatureRecord(Path("a2.png"), "a", False),
        ]

    def test_hardest_is_farthest_from_centroid(self) -> None:
        embeddings = _normalize([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
        hardest = order_positives(embeddings, self._records(), mode="hardest")
        easy = order_positives(embeddings, self._records(), mode="easy-positive")
        # Index 2 sits farthest from the signer's centroid.
        self.assertEqual(hardest["a"][0], 2)
        self.assertEqual(easy["a"][-1], 2)

    def test_random_mode_keeps_the_natural_order(self) -> None:
        embeddings = _normalize([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
        ordered = order_positives(embeddings, self._records(), mode="random")
        self.assertEqual(ordered["a"], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
