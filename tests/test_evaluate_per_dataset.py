"""Regression tests for the per-dataset breakdown's handling of unscorable slices.

``training.evaluate_per_dataset`` runs the shared verification protocol on each dataset
slice and turns the result into a FAR / FRR / EER block. A slice is only comparable when
it holds all three query kinds: the signer's remaining genuine signatures, forgeries of
that signer, and genuine signatures of other signers. A grouping finer than a dataset --
for example ``{dataset}/{Genuine|Forgery}`` with ``--group-depth 2`` -- yields a
Genuine-only slice with no skilled forgeries and a Forgery-only slice with no genuine
images.

Before the fix the Genuine-only slice reached ``training.evaluate._metrics`` with an empty
``deep_skilled`` array and crashed the whole run inside ``rates_at_threshold``. These tests
pin down that ``_slice_scores`` reports it as a ``ValueError`` instead, so ``_collect`` can
skip the slice and the run finishes.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from training import evaluate_per_dataset
from training.evaluate_per_dataset import (
    _fused_threshold,
    _missing_query_kinds,
    _slice_scores,
)
from scoring.fusion import (
    FusionConfig,
    enroll_and_build_queries,
    score_queries,
)
from training.stage3_metric_learning import SignatureRecord


def _record(signer: str, is_forgery: bool) -> SignatureRecord:
    kind = "F" if is_forgery else "G"
    return SignatureRecord(Path(f"/tmp/{signer}_{kind}.png"), signer, is_forgery)


def _slice(genuine_per_signer: int, forgery_per_signer: int) -> tuple[list, np.ndarray]:
    """Two signers with the requested counts, plus unit-length toy embeddings."""
    records: list[SignatureRecord] = []
    for signer in ("signer_a", "signer_b"):
        for _ in range(genuine_per_signer):
            records.append(_record(signer, False))
        for _ in range(forgery_per_signer):
            records.append(_record(signer, True))
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(len(records), 8))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return records, embeddings


class MissingQueryKindTests(unittest.TestCase):
    def test_reports_only_the_empty_kinds(self) -> None:
        scores = {
            "deep_genuine": np.array([0.5]),
            "deep_skilled": np.array([]),
            "deep_random": np.array([0.1]),
        }
        self.assertEqual(_missing_query_kinds(scores), ["skilled"])

    def test_reports_nothing_for_a_complete_slice(self) -> None:
        scores = {
            key: np.array([0.5])
            for key in ("deep_genuine", "deep_skilled", "deep_random")
        }
        self.assertEqual(_missing_query_kinds(scores), [])


class SliceScoresTests(unittest.TestCase):
    def _score(self, records, embeddings) -> dict[str, np.ndarray]:
        keys = ["toy"] * len(records)
        return _slice_scores(
            records,
            embeddings,
            [],
            keys,
            np.arange(len(records)),
            2,  # references
            None,  # scorer (deep-only)
            None,  # max_random_queries
            None,  # hand_normalizer
        )

    def test_genuine_only_slice_raises_instead_of_reaching_the_metrics(self) -> None:
        # The ``{dataset}/Genuine`` slice: no forgeries, so an empty skilled array would
        # otherwise reach ``rates_at_threshold`` and crash the whole evaluation.
        records, embeddings = _slice(genuine_per_signer=4, forgery_per_signer=0)
        with self.assertRaisesRegex(ValueError, "skilled"):
            self._score(records, embeddings)

    def test_forgery_only_slice_raises_during_enrolment(self) -> None:
        # The ``{dataset}/Forgery`` slice: no genuine images, so a signer cannot supply
        # the references. This is the message ``_collect`` already printed as "skipped".
        records, embeddings = _slice(genuine_per_signer=0, forgery_per_signer=3)
        with self.assertRaisesRegex(ValueError, "too few genuine"):
            self._score(records, embeddings)

    def test_complete_slice_returns_all_three_kinds(self) -> None:
        records, embeddings = _slice(genuine_per_signer=4, forgery_per_signer=2)
        scores = self._score(records, embeddings)
        self.assertEqual(scores["deep_genuine"].size, 4)  # 2 signers * (4 - 2 refs)
        self.assertEqual(scores["deep_skilled"].size, 4)  # 2 signers * 2 forgeries
        self.assertEqual(scores["deep_random"].size, 4)  # each signer vs the other's 2


class ReferenceSelectionTests(unittest.TestCase):
    """``_slice_scores`` must enrol a slice exactly like ``training.evaluate`` does.

    ``enroll_and_build_queries`` indexes ``embeddings`` like the ``records`` it is given,
    and ``_slice_scores`` builds ``subset_records`` before calling it. The embedding matrix
    therefore has to be sliced the same way. Before the fix the *full* matrix was forwarded,
    so ``medoid``/``quality`` indexed the wrong rows and the per-dataset blocks were enrolled
    differently from the pooled report beside them.
    """

    # signer_a genuines 1-3 + forgeries 4-5, signer_b genuines 7-9 + forgeries 10-11
    # (each signer keeps three genuine images, two more than the two enrolled references).
    _SUBSET = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11])

    def test_forwards_the_mode_and_slices_embeddings_to_the_subset(self) -> None:
        records, embeddings = _slice(genuine_per_signer=4, forgery_per_signer=2)
        keys = ["toy"] * len(records)
        captured: dict[str, object] = {}
        real_enroll = evaluate_per_dataset.enroll_and_build_queries

        def spy(records_arg, references_arg, **kwargs):
            captured["n_records"] = len(records_arg)
            captured["embeddings"] = kwargs.get("embeddings")
            captured["mode"] = kwargs.get("reference_selection")
            return real_enroll(records_arg, references_arg, **kwargs)

        with mock.patch.object(evaluate_per_dataset, "enroll_and_build_queries", spy):
            _slice_scores(
                records, embeddings, [], keys, self._SUBSET,
                2, None, None, None, "medoid",
            )

        self.assertEqual(captured["n_records"], len(self._SUBSET))
        self.assertEqual(captured["mode"], "medoid")
        np.testing.assert_allclose(captured["embeddings"], embeddings[self._SUBSET])

    def test_medoid_slice_matches_a_direct_enrolment_of_the_subset(self) -> None:
        records, embeddings = _slice(genuine_per_signer=4, forgery_per_signer=2)
        keys = ["toy"] * len(records)
        subset_records = [records[int(index)] for index in self._SUBSET]
        subset_embeddings = embeddings[self._SUBSET]

        expected = score_queries(
            subset_embeddings,
            [],
            enroll_and_build_queries(
                subset_records, 2, reference_selection="medoid",
                embeddings=subset_embeddings,
            ),
            None,
        )
        actual = _slice_scores(
            records, embeddings, [], keys, self._SUBSET, 2, None, None, None, "medoid",
        )
        for kind in ("genuine", "skilled", "random"):
            np.testing.assert_allclose(actual[f"deep_{kind}"], expected[f"deep_{kind}"])

    def test_default_mode_is_first_for_backward_compatibility(self) -> None:
        records, embeddings = _slice(genuine_per_signer=4, forgery_per_signer=2)
        keys = ["toy"] * len(records)
        # Omitting the mode argument must keep the historical first-N enrolment.
        default = _slice_scores(records, embeddings, [], keys, np.arange(len(records)), 2, None, None, None)
        explicit = _slice_scores(
            records, embeddings, [], keys, np.arange(len(records)), 2, None, None, None, "first",
        )
        for kind in ("genuine", "skilled", "random"):
            np.testing.assert_allclose(default[f"deep_{kind}"], explicit[f"deep_{kind}"])


class FusedThresholdTests(unittest.TestCase):
    """The fused scores are on a different scale than the deep cosine scores.

    Applying the deep threshold to the fused scores (the previous behaviour) rejected
    almost every genuine signature, so these tests pin down that the fused family gets
    its own operating point.
    """

    def _scores(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(0)
        return {
            "fused_genuine": rng.normal(0.90, 0.05, size=200),
            "fused_skilled": rng.normal(0.70, 0.05, size=200),
        }

    def test_config_threshold_wins_over_the_validation_split(self) -> None:
        config = FusionConfig(type="weighted", threshold=0.55)
        threshold, source, _ = _fused_threshold(config, self._scores(), target_far=0.03)
        self.assertEqual(source, "fusion_config_out_of_fold")
        self.assertAlmostEqual(threshold, 0.55)

    def test_falls_back_to_target_far_without_a_config_threshold(self) -> None:
        config = FusionConfig(type="weighted")  # threshold is None
        scores = self._scores()
        threshold, source, achieved = _fused_threshold(config, scores, target_far=0.03)
        self.assertEqual(source, "validation_target_far")
        self.assertLessEqual(achieved, 0.03)
        # The operating point sits between the two fused distributions, not at the deep scale.
        self.assertGreater(threshold, float(scores["fused_skilled"].mean()))
        self.assertLess(threshold, float(scores["fused_genuine"].mean()))

    def test_using_the_deep_threshold_would_reject_far_more_genuine(self) -> None:
        config = FusionConfig(type="weighted")
        scores = self._scores()
        fused_threshold, _, _ = _fused_threshold(config, scores, target_far=0.03)
        deep_scale_threshold = 0.92  # what the deep block uses
        frr_at_deep_scale = float((scores["fused_genuine"] < deep_scale_threshold).mean())
        frr_at_fused_scale = float((scores["fused_genuine"] < fused_threshold).mean())
        self.assertGreater(frr_at_deep_scale, frr_at_fused_scale)


if __name__ == "__main__":
    unittest.main()
