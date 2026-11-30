'''Tests for the feature-separation diagnostic helpers.'''

import unittest

import numpy as np

from scripts.analyze_feature_separation import (
    DEFAULT_TARGET_FAR,
    GENUINE,
    PairRow,
    RANDOM_OTHER,
    RANDOM_SAME,
    RETIRED_FEATURES,
    SKILLED,
    _hist_similarity,
    _rate_at_or_above,
    _rate_below,
    _ratio_similarity,
    _slant_similarity,
    _target_threshold,
    candidate_values,
    image_signature,
    pair_family,
    retired_similarities,
    summarize,
)
from scoring.handcrafted_features import describe_image


class SimilarityHelperTests(unittest.TestCase):
    '''The bounded similarity helpers used by the candidate features.'''

    def test_hist_similarity_endpoints(self):
        first = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(_hist_similarity(first, first), 1.0, places=12)
        disjoint = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(_hist_similarity(first, disjoint), 0.0, places=12)

    def test_hist_similarity_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            _hist_similarity(np.zeros(3), np.zeros(4))

    def test_ratio_similarity(self):
        self.assertAlmostEqual(_ratio_similarity(2.0, 2.0), 1.0)
        self.assertAlmostEqual(_ratio_similarity(1.0, 2.0), 0.5)
        self.assertAlmostEqual(_ratio_similarity(0.0, 0.0), 1.0)

    def test_slant_similarity(self):
        self.assertAlmostEqual(_slant_similarity(0.1, 0.1), 1.0, places=12)
        self.assertAlmostEqual(_slant_similarity(0.0, np.pi / 2.0), 0.0, places=6)


class PairFamilyTests(unittest.TestCase):
    '''The family label a pair is reported under.'''

    def test_kind_wins(self):
        self.assertEqual(pair_family('genuine', 'a', 'b'), GENUINE)
        self.assertEqual(pair_family('skilled', 'a', 'b'), SKILLED)

    def test_random_split_by_group(self):
        self.assertEqual(pair_family('random', 'a', 'a'), RANDOM_SAME)
        self.assertEqual(pair_family('random', 'a', 'b'), RANDOM_OTHER)


class CandidateValueTests(unittest.TestCase):
    '''Identical signatures must be fully similar under every candidate.'''

    def _signature(self):
        return {
            'orient': np.array([0.5, 0.5]),
            'zone4': np.array([0.25, 0.25, 0.25, 0.25]),
            'zone8': np.full(64, 1.0 / 64.0),
            'gap': np.array([0.5, 0.5]),
            'slant_mean': 0.2,
            'slant_std': 0.3,
            'strokes': 4,
            'vthirds': np.array([0.3, 0.4, 0.3]),
        }

    def test_identical_signature_is_fully_similar(self):
        signature = self._signature()
        for value in candidate_values(signature, signature).values():
            self.assertAlmostEqual(value, 1.0, places=12)


class SummarizeTests(unittest.TestCase):
    '''The metric table must be direction-correct and NaN-safe.'''

    def test_perfect_feature_has_unit_auc(self):
        rows = []
        for _ in range(5):
            rows.append(PairRow(family=GENUINE, values={'f': 0.9, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=RANDOM_SAME, values={'f': 0.1, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=SKILLED, values={'f': 0.1}))
        table, counts = summarize(rows)
        self.assertEqual(counts[GENUINE], 5)
        self.assertEqual(counts[SKILLED], 5)
        self.assertAlmostEqual(table[0]['auc_random_same'], 1.0, places=9)

    def test_constant_feature_is_not_separable(self):
        rows = []
        for _ in range(4):
            rows.append(PairRow(family=GENUINE, values={'f': 0.5, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=RANDOM_SAME, values={'f': 0.5, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=SKILLED, values={'f': 0.5, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
        table, _ = summarize(rows)
        self.assertAlmostEqual(table[0]['auc_random_same'], 0.5, places=9)


class ImageSignatureTests(unittest.TestCase):
    '''image_signature needs the masks, so a bare descriptor is rejected.'''

    def test_requires_masks(self):
        class _NoMasks:
            ink_mask = None
            skeleton = None
            bbox = (0, 0, 1, 1)

        with self.assertRaises(ValueError):
            image_signature(np.zeros((4, 4), dtype=np.uint8), _NoMasks())


class HardStratumTests(unittest.TestCase):
    '''The hard stratum keeps only length- and stroke-matched impostors.'''

    def test_hard_stratum_excludes_length_mismatch(self):
        rows = []
        for _ in range(4):
            rows.append(PairRow(family=GENUINE, values={'f': 0.9, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=RANDOM_SAME, values={'f': 0.1, 'pair_length_ratio': 0.5, 'pair_density_ratio': 1.0}))
            rows.append(PairRow(family=SKILLED, values={'f': 0.1, 'pair_length_ratio': 1.0, 'pair_density_ratio': 1.0}))
        table, _ = summarize(rows)
        self.assertEqual(int(table[0]['count_same_hard']), 0)
        value = table[0]['auc_same_hard']
        self.assertNotEqual(value, value)


class RetiredVectorTests(unittest.TestCase):
    '''The retired production vector stays computable for before/after comparisons.'''

    @staticmethod
    def _ink_image(shift: int = 0) -> np.ndarray:
        '''Draw a deterministic dark-on-white signature-like image.'''
        image = np.full((96, 192), 255, dtype=np.uint8)
        image[40:52, 20 + shift:172 + shift] = 0
        image[20:80, 90 + shift:98 + shift] = 0
        return image

    def test_retired_vector_is_complete_and_maximal_on_a_self_pair(self) -> None:
        descriptor = describe_image(self._ink_image())
        values = retired_similarities(descriptor, descriptor)
        self.assertEqual(tuple(values), RETIRED_FEATURES)
        for name, value in values.items():
            self.assertAlmostEqual(value, 1.0, places=9, msg=name)

    def test_retired_vector_is_symmetric(self) -> None:
        first = describe_image(self._ink_image(shift=0))
        second = describe_image(self._ink_image(shift=7))
        forward = retired_similarities(first, second)
        backward = retired_similarities(second, first)
        for name in RETIRED_FEATURES:
            self.assertAlmostEqual(forward[name], backward[name], places=12, msg=name)


class OperatingPointTests(unittest.TestCase):
    '''FAR@target / FRR@target, globally and inside the hard stratum.

    AUC averages over every threshold, but the failures that matter are same-length
    in-script impostors landing above the operating threshold. These tests pin the
    operating-point columns that expose exactly that tail.
    '''

    @staticmethod
    def _row(family, value, length=1.0, density=1.0):
        return PairRow(
            family=family,
            values={'f': value, 'pair_length_ratio': length, 'pair_density_ratio': density},
        )

    def test_default_target_far_matches_the_deployed_budget(self):
        self.assertAlmostEqual(DEFAULT_TARGET_FAR, 0.03)

    def test_target_threshold_needs_two_negatives(self):
        threshold, far = _target_threshold([0.5], 0.03)
        self.assertNotEqual(threshold, threshold)
        self.assertNotEqual(far, far)

    def test_rate_helpers_are_nan_safe(self):
        self.assertNotEqual(_rate_at_or_above([], 0.5), _rate_at_or_above([], 0.5))
        self.assertNotEqual(_rate_below([0.5], float('nan')), _rate_below([0.5], float('nan')))
        self.assertAlmostEqual(_rate_at_or_above([0.4, 0.6], 0.5), 0.5)
        self.assertAlmostEqual(_rate_below([0.4, 0.6], 0.5), 0.5)

    def test_target_far_budget_is_met_and_frr_minimised(self):
        rows = []
        for value in (0.9, 0.85, 0.95, 0.88, 0.92):
            rows.append(self._row(GENUINE, value))
        for value in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.86):
            rows.append(self._row(RANDOM_SAME, value))
        for _ in range(3):
            rows.append(self._row(SKILLED, 0.1))
        table, _ = summarize(rows, target_far=0.3)
        entry = table[0]
        # floor(0.3 * 10) = 3 acceptances, so the threshold is the 4th highest impostor
        # score (0.8) and exactly 30% of the impostors are accepted.
        self.assertAlmostEqual(entry['far_at_target'], 0.3, places=9)
        self.assertAlmostEqual(entry['frr_at_target'], 0.0, places=9)

    def test_hard_stratum_tail_leak_is_exposed(self):
        rows = []
        # Genuine pairs are length-matched, so they all fall in the hard stratum.
        for value in (0.95, 0.93, 0.91, 0.9, 0.89):
            rows.append(self._row(GENUINE, value, length=1.0))
        # Two length/stroke-matched impostors score high; eight mismatched ones are easy.
        for value in (0.9, 0.88):
            rows.append(self._row(RANDOM_SAME, value, length=1.0))
        for value in (0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24):
            rows.append(self._row(RANDOM_SAME, value, length=0.5))
        for _ in range(3):
            rows.append(self._row(SKILLED, 0.1))
        table, _ = summarize(rows, target_far=0.25)
        entry = table[0]
        # floor(0.25 * 10) = 2 acceptances, so the global threshold sits at 0.88.
        self.assertAlmostEqual(entry['far_at_target'], 0.2, places=9)
        # Both length-matched impostors clear the global threshold: a 100% hard FAR.
        self.assertAlmostEqual(entry['far_hard_at_target'], 1.0, places=9)
        # Re-calibrating on the hard impostors alone accepts none of them...
        self.assertAlmostEqual(entry['far_hard_own'], 0.0, places=9)
        # ...at the price of rejecting the two genuine pairs at or below 0.90.
        self.assertAlmostEqual(entry['frr_hard_own'], 0.4, places=9)

    def test_missing_hard_stratum_is_nan_but_global_point_survives(self):
        rows = []
        for value in (0.9, 0.85, 0.95, 0.88, 0.92):
            rows.append(self._row(GENUINE, value, length=1.0))
        for value in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            rows.append(self._row(RANDOM_SAME, value, length=0.5))
        for _ in range(3):
            rows.append(self._row(SKILLED, 0.1))
        table, _ = summarize(rows)
        entry = table[0]
        self.assertEqual(int(entry['count_same_hard']), 0)
        self.assertNotEqual(entry['far_hard_own'], entry['far_hard_own'])
        self.assertNotEqual(entry['frr_hard_own'], entry['frr_hard_own'])
        # With a 3% budget over 6 impostors nothing may be accepted, and no genuine pair
        # falls below that threshold.
        self.assertAlmostEqual(entry['far_at_target'], 0.0, places=9)
        self.assertAlmostEqual(entry['frr_at_target'], 0.0, places=9)


if __name__ == '__main__':
    unittest.main()
