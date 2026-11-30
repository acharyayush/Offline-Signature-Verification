'''Rank handcrafted pair features by how well they separate genuine from impostors.

training.evaluate reports one aggregate FAR/FRR, which hides which handcrafted feature
carries signal. This script replays the enrolment protocol and reports, per feature, the
separation between genuine queries and three impostor families: random_other (a
different script), random_same (same script, different signer) and skilled (a deliberate
forgery of the enrolled signer).

random_same is the hard family: two writers in the same script sharing a pen look alike,
so a feature whose AUC against random_same is near 0.5 measures script and pen, not
writer identity. The eight production features are ranked next to candidate
writer-specific features implemented here; candidates stay in this script until they
separate random_same, because changing a production feature changes FEATURE_NAMES and
forces a fusion refit.

AUC is a summary over every possible threshold, but the failures that actually matter
live in the tail: same-length in-script impostors landing above the deployed operating
threshold. ``--length-ratio`` therefore additionally restricts the in-script impostors to
those that are also length- and stroke-matched, and every feature is reported both by AUC
and at the operating point (``FAR@target`` / ``FRR@target``), globally and inside that
hard stratum. ``far_at_target`` / ``frr_at_target`` calibrate the threshold on all
in-script impostors; ``far_hard_own`` / ``frr_hard_own`` recalibrate it on the hard
impostors alone (the honest hard-case error rate); ``far_hard_at_target`` /
``frr_hard_at_target`` hold the globally calibrated threshold fixed and expose how many
length-matched impostors (and genuine pairs) fall on the wrong side of it.

The table also carries composed rows, so a feature change can be judged end to end:
``hand_mean_retired`` / ``hand_mean_current`` are the means of the retired and current
production vectors, and ``fusion_retired`` / ``fusion_weighted`` / ``fusion_min`` apply
the deployed deep/hand weights and the veto rule to the deep cosine score.

Usage:
    python -m scripts.analyze_feature_separation --checkpoint ultimate_best_model.pt
        --manifest data/grayscale_processed/manifest.csv --already-preprocessed
        --image-root data/grayscale_processed --split test --references 1
        --target-far 0.03 --fusion-config fusion.json --output feature_separation.csv
'''

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from preprocessing.signature_preprocessing import load_preprocessed_image
from scoring.fusion import FusionScorer, enroll_and_build_queries, load_fusion_config
from scoring.handcrafted_features import (
    DISTANCE_FEATURES,
    FEATURE_NAMES,
    SignatureDescriptors,
    describe_image,
    pair_features,
)
from scoring.metrics import eer_threshold, threshold_at_far
from training.stage3_metric_learning import (
    SiameseSignatureModel,
    dataset_labels,
    embed_records,
    read_split,
)

ORIENT_BINS = 12
GAP_BINS = 10
GAP_MAX_LENGTH = 50
VERTICAL_BINS = 3
DEFAULT_LENGTH_RATIO = 0.9
# FAR budget the operating point is calibrated to, matching training.fit_fusion's
# --target-far default and the deployed fusion.json (target_far = 0.03).
DEFAULT_TARGET_FAR = 0.03

CANDIDATE_FEATURES = (
    'cand_orient_hist',
    'cand_zone_4x4',
    'cand_zone_8x8',
    'cand_gap_runs',
    'cand_slant_mean',
    'cand_slant_std',
    'cand_stroke_count',
    'cand_vthirds',
)

# The production vector before the re-selection. Kept computable here so the before/after
# operating point is reproducible without checking out an older revision.
RETIRED_FEATURES = (
    'sim_ink_aspect_similarity',
    'x_endpoints_ratio',
    'x_junctions_ratio',
    'sim_density_similarity',
    'x_slant_diff',
    'h_proj',
    'v_proj',
    'sim_hu_similarity',
)

# Weights of the deployed weighted rule, so the composed rows isolate the feature change
# instead of mixing it with a weight change.
DEPLOYED_DEEP_WEIGHT = 0.7
DEPLOYED_HAND_WEIGHT = 0.3

DATASET_ALIASES = {
    'BHSig260/BHSig100_Bengali': 'bhsig_bn',
    'BHSig260/BHSig160_Hindi': 'bhsig_hi',
    'CEDAR/full_org': 'cedar',
    'CEDAR/full_forg': 'cedar',
    'SigResize/Genuine': 'sigresize',
    'SigResize/Forgery': 'sigresize',
}

GENUINE = 'genuine'
RANDOM_SAME = 'random_same'
RANDOM_OTHER = 'random_other'
SKILLED = 'skilled'

def _hist_similarity(first: np.ndarray, second: np.ndarray) -> float:
    '''Return 1 - 0.5 * L1 between two histograms, clipped to [0, 1].'''
    if first.shape != second.shape:
        raise ValueError(f'histogram shapes differ: {first.shape} vs {second.shape}')
    return float(np.clip(1.0 - 0.5 * float(np.abs(first - second).sum()), 0.0, 1.0))


def _ratio_similarity(first: float, second: float) -> float:
    '''Return the symmetric min/max ratio, or 1.0 when both values are zero.'''
    left, right = abs(float(first)), abs(float(second))
    largest = max(left, right)
    return 1.0 if largest <= 0.0 else min(left, right) / largest


def _wrap_angle(angle: float) -> float:
    '''Wrap an angle in radians into [-pi/2, pi/2).'''
    return float((angle + np.pi / 2.0) % np.pi - np.pi / 2.0)


def _slant_similarity(first: float, second: float) -> float:
    '''Return 1.0 when two dominant slants match, 0.0 at a right angle apart.'''
    delta = abs(_wrap_angle(first - second))
    delta = min(delta, np.pi - delta)
    return float(np.clip(1.0 - delta / (np.pi / 2.0), 0.0, 1.0))


def _gradients(gray: np.ndarray):
    '''Return Sobel gx, gy and magnitude of a lightly smoothed grayscale image.'''
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, np.hypot(gx, gy)


def _ink_region(ink: np.ndarray) -> np.ndarray:
    '''Return a dilated ink mask so gradients along the stroke edge are kept.'''
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(ink.astype(np.uint8), kernel) > 0


def orientation_histogram(gray, ink, bins=ORIENT_BINS):
    '''Return the L1-normalised magnitude-weighted gradient-orientation histogram.'''
    gx, gy, magnitude = _gradients(gray)
    mask = _ink_region(ink) & (magnitude > 1e-6)
    angles = np.arctan2(gy, gx)[mask]
    weights = magnitude[mask]
    hist, _ = np.histogram(angles, bins=bins, range=(-np.pi, np.pi), weights=weights)
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def slant_stats(gray: np.ndarray, ink: np.ndarray):
    '''Return the (circular mean, circular std) of the doubled-angle orientation.'''
    gx, gy, magnitude = _gradients(gray)
    mask = _ink_region(ink) & (magnitude > 1e-6)
    doubled = 2.0 * np.arctan2(gy, gx)[mask]
    weights = magnitude[mask]
    if weights.size == 0:
        return 0.0, 0.0
    cos_sum = float((weights * np.cos(doubled)).sum())
    sin_sum = float((weights * np.sin(doubled)).sum())
    resultant = float(np.hypot(cos_sum, sin_sum) / weights.sum())
    mean = 0.5 * float(np.arctan2(sin_sum, cos_sum))
    std = float(np.sqrt(-2.0 * np.log(max(resultant, 1e-9))) / 2.0)
    return mean, std


def zone_histogram(ink: np.ndarray, bbox, grid: int) -> np.ndarray:
    '''Return the fraction of ink in each grid x grid cell of the ink bbox.'''
    x, y, width, height = bbox
    total = float(ink.sum())
    if total <= 0.0:
        return np.zeros(grid * grid, dtype=np.float64)
    cells = np.zeros(grid * grid, dtype=np.float64)
    for row in range(grid):
        y0 = y + height * row // grid
        y1 = y + height * (row + 1) // grid
        for column in range(grid):
            x0 = x + width * column // grid
            x1 = x + width * (column + 1) // grid
            cells[row * grid + column] = ink[y0:y1, x0:x1].sum()
    return cells / total


def gap_histogram(ink: np.ndarray, bbox) -> np.ndarray:
    '''Return the L1-normalised histogram of horizontal pen-lift gap lengths.'''
    x, y, width, height = bbox
    region = ink[y:y + height, x:x + width]
    occupied = np.where(region.any(axis=0))[0]
    if occupied.size < 2:
        return np.zeros(GAP_BINS, dtype=np.float64)
    gaps = np.clip(np.diff(occupied) - 1, 0, GAP_MAX_LENGTH)
    hist, _ = np.histogram(gaps, bins=GAP_BINS, range=(0, GAP_MAX_LENGTH))
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def stroke_count(skeleton: np.ndarray) -> int:
    '''Return the number of 8-connected components, i.e. the number of strokes.'''
    count, _ = cv2.connectedComponents(skeleton.astype(np.uint8), connectivity=8)
    return max(int(count) - 1, 0)


def image_signature(gray: np.ndarray, descriptor: SignatureDescriptors):
    '''Return every per-image quantity the candidate features compare.'''
    ink = descriptor.ink_mask
    skeleton = descriptor.skeleton
    if ink is None or skeleton is None:
        raise ValueError('descriptor must be built with keep_masks=True')
    slant_mean, slant_std = slant_stats(gray, ink)
    return {
        'orient': orientation_histogram(gray, ink),
        'zone4': zone_histogram(ink, descriptor.bbox, 4),
        'zone8': zone_histogram(ink, descriptor.bbox, 8),
        'gap': gap_histogram(ink, descriptor.bbox),
        'slant_mean': slant_mean,
        'slant_std': slant_std,
        'strokes': stroke_count(skeleton),
        'vthirds': zone_histogram(ink, descriptor.bbox, VERTICAL_BINS),
    }


def candidate_values(first: Mapping[str, object], second: Mapping[str, object]):
    '''Return every candidate feature as a similarity (larger means more alike).'''
    return {
        'cand_orient_hist': _hist_similarity(first['orient'], second['orient']),
        'cand_zone_4x4': _hist_similarity(first['zone4'], second['zone4']),
        'cand_zone_8x8': _hist_similarity(first['zone8'], second['zone8']),
        'cand_gap_runs': _hist_similarity(first['gap'], second['gap']),
        'cand_slant_mean': _slant_similarity(first['slant_mean'], second['slant_mean']),
        'cand_slant_std': _ratio_similarity(first['slant_std'], second['slant_std']),
        'cand_stroke_count': _ratio_similarity(first['strokes'], second['strokes']),
        'cand_vthirds': _hist_similarity(first['vthirds'], second['vthirds']),
    }


@dataclass(frozen=True)
class PairRow:
    '''One reference pair with its family label and every feature value.'''

    family: str
    values: Mapping[str, float]


def pair_family(kind: str, query_group: str, reference_group: str) -> str:
    '''Map an enrolment query kind and the two script groups to a report family.'''
    if kind == 'genuine':
        return GENUINE
    if kind == 'skilled':
        return SKILLED
    return RANDOM_SAME if query_group == reference_group else RANDOM_OTHER


def _hand_similarities(features: Mapping[str, float]) -> dict[str, float]:
    '''Flip the distance feature so every production feature is a similarity.'''
    values = {}
    for name in FEATURE_NAMES:
        raw = float(features[name])
        values[name] = 1.0 - raw if name in DISTANCE_FEATURES else raw
    return values


def retired_similarities(first: SignatureDescriptors, second: SignatureDescriptors):
    '''Return the retired production vector as similarities (larger means more alike).

    The fused vector was re-selected in :mod:`scoring.handcrafted_features`; the audit
    keeps the retired features computable from the cached scalars so the before/after
    operating point stays reproducible without an older checkout.
    '''
    return {
        'sim_ink_aspect_similarity': _ratio_similarity(first.aspect, second.aspect),
        'x_endpoints_ratio': _ratio_similarity(
            first.endpoint_density, second.endpoint_density
        ),
        'x_junctions_ratio': _ratio_similarity(
            first.junction_density, second.junction_density
        ),
        'sim_density_similarity': _ratio_similarity(first.density, second.density),
        'x_slant_diff': _slant_similarity(first.slant, second.slant),
        'h_proj': _hist_similarity(first.h_profile, second.h_profile),
        'v_proj': _hist_similarity(first.v_profile, second.v_profile),
        'sim_hu_similarity': 1.0 / (1.0 + float(np.abs(first.hu - second.hu).mean())),
    }


def build_rows(records, descriptors, signatures, groups, references, embeddings=None,
               max_random_queries=None, seed=0, dataset_of=None, scorer=None):
    '''Replay the enrolment protocol and collect one PairRow per reference pair.'''
    enrollment = enroll_and_build_queries(
        records,
        references,
        max_random_queries=max_random_queries,
        seed=seed,
        dataset_of=dataset_of,
    )
    rows = []
    for query in enrollment.queries:
        for reference in enrollment.references[query.target_signer]:
            raw = pair_features(descriptors[reference], descriptors[query.index])
            hand = _hand_similarities(raw)
            values = dict(hand)
            values.update(candidate_values(signatures[reference], signatures[query.index]))
            values['pair_length_ratio'] = _ratio_similarity(
                descriptors[reference].aspect, descriptors[query.index].aspect
            )
            values['pair_density_ratio'] = _ratio_similarity(
                descriptors[reference].density, descriptors[query.index].density
            )
            means = float(np.mean([hand[name] for name in FEATURE_NAMES]))
            retired = retired_similarities(
                descriptors[reference], descriptors[query.index]
            )
            retired_mean = float(np.mean([retired[name] for name in RETIRED_FEATURES]))
            values['hand_mean_current'] = means
            values['hand_mean_retired'] = retired_mean
            values['hand_min_current'] = float(min(hand[name] for name in FEATURE_NAMES))
            if embeddings is not None:
                deep = float(embeddings[reference] @ embeddings[query.index])
                values['DEEP_cosine'] = deep
                values['fusion_retired'] = (
                    DEPLOYED_DEEP_WEIGHT * deep + DEPLOYED_HAND_WEIGHT * retired_mean
                )
                values['fusion_weighted'] = (
                    DEPLOYED_DEEP_WEIGHT * deep + DEPLOYED_HAND_WEIGHT * means
                )
                # The veto: the weaker modality decides, so a high deep score cannot carry
                # a weak hand score over the threshold.
                values['fusion_min'] = min(deep, means)
                if scorer is not None:
                    # The deployed rule exactly as it scores: raw features (the scorer
                    # applies the distance flip itself), one score per reference pair.
                    values['fused_config'] = float(scorer.score(deep, raw))
            rows.append(
                PairRow(
                    family=pair_family(query.kind, groups[query.index], groups[reference]),
                    values=values,
                )
            )
    return rows


def _auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    '''Return the ROC AUC, or NaN when a class has fewer than two samples.'''
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.size < 2 or neg.size < 2:
        return float('nan')
    labels = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    return float(roc_auc_score(labels, np.concatenate([pos, neg])))


def _d_prime(positive: Sequence[float], negative: Sequence[float]) -> float:
    '''Return the standardised difference between the two class means.'''
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    spread = float(np.sqrt(0.5 * (pos.var() + neg.var())))
    return float((pos.mean() - neg.mean()) / spread) if spread > 0 else 0.0


def _eer(positive: Sequence[float], negative: Sequence[float]) -> float:
    '''Return the equal error rate, or NaN when either class is empty.'''
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float('nan')
    return float(eer_threshold(pos, neg)[1])


def _stratum(values, keys, threshold, keys2=None):
    '''Return values whose key and optional second key both reach threshold.'''
    kept = []
    for index, value in enumerate(values):
        if float(keys[index]) < threshold:
            continue
        if keys2 is not None and float(keys2[index]) < threshold:
            continue
        kept.append(float(value))
    return kept


def _rate_at_or_above(scores: Sequence[float], threshold: float) -> float:
    '''Return the fraction of ``scores`` at or above ``threshold``.

    This is the false-acceptance rate under the repository-wide decision rule
    ``score >= threshold``. ``NaN`` is returned for an empty set or a ``NaN`` threshold
    (an empty hard stratum), so a missing stratum is reported as ``nan`` instead of
    crashing the table.
    '''
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0 or threshold != threshold:
        return float('nan')
    return float((values >= threshold).mean())


def _rate_below(scores: Sequence[float], threshold: float) -> float:
    '''Return the fraction of ``scores`` below ``threshold``, i.e. the rejection rate.'''
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0 or threshold != threshold:
        return float('nan')
    return float((values < threshold).mean())


def _target_threshold(negatives: Sequence[float], target_far: float) -> tuple[float, float]:
    '''Return the target-FAR operating threshold and the FAR it achieves.

    ``scoring.metrics.threshold_at_far`` returns the *largest* threshold whose FAR is at
    most ``target_far``, which is also the largest-FRR-minimising threshold subject to
    the budget. Fewer than two negatives cannot define an operating point, so ``(nan,
    nan)`` is returned and the caller emits ``nan`` cells for that stratum.
    '''
    values = np.asarray(negatives, dtype=np.float64)
    if values.size < 2:
        return float('nan'), float('nan')
    return threshold_at_far(values, target_far)


def summarize(
    rows: Sequence[PairRow],
    length_ratio=DEFAULT_LENGTH_RATIO,
    target_far=DEFAULT_TARGET_FAR,
):
    '''Return one metric dict per feature plus the per-family pair counts.

    Each feature gets its AUCs, and also its operating point at ``target_far``: the
    threshold is calibrated on the in-script impostors (``far_at_target`` /
    ``frr_at_target``), then reused on the hard stratum (``far_hard_at_target`` /
    ``frr_hard_at_target``) and finally re-calibrated on the hard stratum alone
    (``far_hard_own`` / ``frr_hard_own``). The hard stratum holds only impostors that
    match the reference in length and stroke, which is where the observed false accepts
    live.
    '''
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for name, value in row.values.items():
            buckets[row.family][name].append(float(value))
    genuine = buckets[GENUINE]
    records = []
    for name in genuine:
        if name.startswith('pair_'):
            continue
        entry = {'feature': name}
        entry['auc_random_other'] = _auc(genuine[name], buckets[RANDOM_OTHER][name])
        entry['auc_random_same'] = _auc(genuine[name], buckets[RANDOM_SAME][name])
        entry['auc_skilled'] = _auc(genuine[name], buckets[SKILLED][name])
        entry['d_prime_random_same'] = _d_prime(genuine[name], buckets[RANDOM_SAME][name])
        entry['eer_random_same'] = _eer(genuine[name], buckets[RANDOM_SAME][name])
        entry['mean_genuine'] = float(np.mean(genuine[name]))
        entry['mean_random_same'] = float(np.mean(buckets[RANDOM_SAME][name]))
        hard_genuine = _stratum(
            genuine[name], genuine['pair_length_ratio'], length_ratio,
            genuine['pair_density_ratio'],
        )
        hard_impostor = _stratum(
            buckets[RANDOM_SAME][name], buckets[RANDOM_SAME]['pair_length_ratio'],
            length_ratio, buckets[RANDOM_SAME]['pair_density_ratio'],
        )
        entry['auc_same_hard'] = _auc(hard_genuine, hard_impostor)
        entry['count_same_hard'] = len(hard_impostor)
        # Operating point. Calibrate the threshold on every in-script impostor, then
        # measure the hard stratum at that same threshold (tail exposure) and at its own
        # threshold (the honest hard-case error rate).
        threshold, far = _target_threshold(buckets[RANDOM_SAME][name], target_far)
        entry['far_at_target'] = far
        entry['frr_at_target'] = _rate_below(genuine[name], threshold)
        entry['far_hard_at_target'] = _rate_at_or_above(hard_impostor, threshold)
        entry['frr_hard_at_target'] = _rate_below(hard_genuine, threshold)
        hard_threshold, hard_far = _target_threshold(hard_impostor, target_far)
        entry['far_hard_own'] = hard_far
        entry['frr_hard_own'] = _rate_below(hard_genuine, hard_threshold)
        records.append(entry)
    counts = {family: len(next(iter(buckets[family].values()))) for family in buckets}
    counts['genuine_hard'] = len(_stratum(genuine['pair_length_ratio'], genuine['pair_length_ratio'], length_ratio, genuine['pair_density_ratio']))
    counts['random_same_hard'] = len(_stratum(buckets[RANDOM_SAME]['pair_length_ratio'], buckets[RANDOM_SAME]['pair_length_ratio'], length_ratio, buckets[RANDOM_SAME]['pair_density_ratio']))
    return records, counts


COLUMNS = (
    'feature',
    'auc_random_other',
    'auc_random_same',
    'auc_same_hard',
    'auc_skilled',
    'd_prime_random_same',
    'eer_random_same',
    'far_at_target',
    'frr_at_target',
    'far_hard_at_target',
    'frr_hard_at_target',
    'far_hard_own',
    'frr_hard_own',
    'mean_genuine',
    'mean_random_same',
)


def _sort_key(row):
    '''Sort by in-script AUC, pushing NaN to the end.'''
    value = row['auc_same_hard']
    return -1.0 if value != value else float(value)


def _op_sort_key(row):
    '''Sort by the hard-stratum FRR at its own operating point, pushing NaN to the end.'''
    value = row['frr_hard_own']
    return 1.0 if value != value else float(value)


def print_table(records, counts, target_far=DEFAULT_TARGET_FAR):
    '''Print the per-feature AUC table, the operating-point table and the pair counts.'''
    print()
    print('=' * 104)
    print('FEATURE SEPARATION  (AUC > 0.5 means genuine pairs score higher)')
    print('=' * 104)
    header = (
        'feature'.ljust(22)
        + 'A_other'.rjust(9)
        + 'A_same'.rjust(9)
        + 'A_hard'.rjust(9)
        + 'A_skill'.rjust(9)
        + 'd_same'.rjust(9)
        + 'EER_same'.rjust(10)
        + 'm_gen'.rjust(8)
        + 'm_same'.rjust(8)
    )
    print(header)
    for row in sorted(records, key=_sort_key, reverse=True):
        print(
            '{:<22}{:>9.3f}{:>9.3f}{:>9.3f}{:>9.3f}{:>+9.2f}{:>10.3f}{:>8.3f}{:>8.3f}'.format(
                row['feature'], row['auc_random_other'], row['auc_random_same'],
                row['auc_same_hard'], row['auc_skilled'], row['d_prime_random_same'],
                row['eer_random_same'], row['mean_genuine'], row['mean_random_same'],
            )
        )
    print()
    print('=' * 104)
    print(f'OPERATING POINT  (target FAR {target_far:g}; lower FRR is better)')
    print('@t = threshold calibrated on all in-script impostors; _own = calibrated on the')
    print('length/stroke-matched (hard) impostors only; *_h_* = measured on the hard stratum')
    print('=' * 104)
    header2 = (
        'feature'.ljust(22)
        + 'FAR@t'.rjust(9)
        + 'FRR@t'.rjust(9)
        + 'FARh@t'.rjust(9)
        + 'FRRh@t'.rjust(9)
        + 'FARh_own'.rjust(10)
        + 'FRRh_own'.rjust(10)
    )
    print(header2)
    for row in sorted(records, key=_op_sort_key):
        print(
            '{:<22}{:>9.3f}{:>9.3f}{:>9.3f}{:>9.3f}{:>10.3f}{:>10.3f}'.format(
                row['feature'], row['far_at_target'], row['frr_at_target'],
                row['far_hard_at_target'], row['frr_hard_at_target'],
                row['far_hard_own'], row['frr_hard_own'],
            )
        )
    print()
    for family, count in sorted(counts.items()):
        print(f'pairs[{family}] = {count}')


def write_csv(path, records):
    '''Write the per-feature metric table, sorted by in-script AUC.'''
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in sorted(records, key=_sort_key, reverse=True):
            writer.writerow([row[column] for column in COLUMNS])
    return path


def describe_records_with_signatures(records, already_preprocessed, progress_every=500):
    '''Describe every record once and build the candidate per-image signatures.'''
    descriptors = []
    signatures = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        gray = load_preprocessed_image(
            record.image_path, already_preprocessed=already_preprocessed
        )
        descriptor = describe_image(gray, keep_masks=True)
        descriptors.append(descriptor)
        signatures.append(image_signature(gray, descriptor))
        if progress_every and index % progress_every == 0:
            print(f'{index}/{total} signatures described')
    return descriptors, signatures


def script_groups(records, root, depth):
    '''Return the script-level group label of every record.'''
    labels = dataset_labels(records, root, depth=depth)
    return [DATASET_ALIASES.get(label, label) for label in labels]


def main():
    '''Parse arguments, run the protocol and write the separation table.'''
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', type=Path, help='Checkpoint; omit with --skip-deep.')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--already-preprocessed', action='store_true')
    parser.add_argument('--split', default='test')
    parser.add_argument('--references', type=int, default=5)
    parser.add_argument('--scoring-depth', type=int, default=2)
    parser.add_argument('--random-negatives', default='within-dataset',
                        choices=('within-dataset', 'all'))
    parser.add_argument('--max-random-queries', type=int, default=None)
    parser.add_argument('--skip-deep', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--length-ratio', type=float, default=DEFAULT_LENGTH_RATIO)
    parser.add_argument(
        '--target-far',
        type=float,
        default=DEFAULT_TARGET_FAR,
        help=(
            'FAR budget the operating-point columns are calibrated to (e.g. 0.03). The '
            'threshold is the largest one meeting the budget, which also minimises FRR '
            'subject to it.'
        ),
    )
    parser.add_argument(
        '--fusion-config',
        type=Path,
        default=None,
        help=(
            'Optional fusion.json; adds a fused_config row scored by that exact rule, so '
            'the deployed config can be read off the same table.'
        ),
    )
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.target_far <= 1.0:
        raise SystemExit('--target-far must be in [0, 1]')
    if args.fusion_config is not None and args.skip_deep:
        raise SystemExit('--fusion-config needs the deep score, so it cannot be used with --skip-deep')

    root = (args.image_root or args.manifest.parent).resolve()
    records = read_split(args.manifest, root, {args.split})
    print(f'Read {len(records)} {args.split} records')
    groups = script_groups(records, root, args.scoring_depth)
    print(f'Script groups: {sorted(set(groups))}')

    embeddings = None
    if not args.skip_deep:
        if args.checkpoint is None:
            raise SystemExit('--checkpoint is required unless --skip-deep is passed')
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        model = SiameseSignatureModel(
            pretrained=False, embedding_dim=checkpoint['embedding_dim']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(args.device)
        embeddings = embed_records(
            model,
            records,
            already_preprocessed=args.already_preprocessed,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        print(f'Embedded {len(embeddings)} records')

    scorer = None
    if args.fusion_config is not None:
        config = load_fusion_config(args.fusion_config.expanduser().resolve())
        scorer = FusionScorer(config)
        print(f'Scoring with fusion config: {config.type} {config.features}')

    descriptors, signatures = describe_records_with_signatures(
        records, args.already_preprocessed
    )
    dataset_of = None
    if args.random_negatives == 'within-dataset':
        dataset_of = {record.signer_id: group for record, group in zip(records, groups)}

    rows = build_rows(
        records,
        descriptors,
        signatures,
        groups,
        args.references,
        embeddings=embeddings,
        max_random_queries=args.max_random_queries,
        seed=args.seed,
        dataset_of=dataset_of,
        scorer=scorer,
    )
    print(f'Built {len(rows)} reference pairs')
    table, counts = summarize(rows, args.length_ratio, args.target_far)
    print_table(table, counts, args.target_far)
    destination = write_csv(args.output.expanduser().resolve(), table)
    print(f'Wrote {destination}')


if __name__ == '__main__':
    main()
