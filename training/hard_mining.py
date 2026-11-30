"""Signer stratification and hard-negative mining for Stage 3 metric learning.

The hard-random failure mode is a *different writer* whose signature shares the
reference's **script, length and pen**: the model has never been pushed to separate
those, because the batch that contains the anchor almost never also contains the one
impostor that confuses it (``PKBatchSampler`` samples signers uniformly, so a given
anchor meets only a handful of random writers per epoch).

This module provides the building blocks the samplers and the training loop need to fix
that, all as pure, testable functions:

* :func:`signer_strata` groups signers into ``(script, length, stroke)`` strata so a
  batch can be drawn from a single stratum -- the same hard stratum the feature audit
  measures (``scripts/analyze_feature_separation.py``).
* :func:`embedding_snapshot` embeds a record set with the current model, in order.
* :func:`mine_hard_negatives` returns, per genuine record, its hardest cross-signer
  impostors so they can be co-located in a batch.
* :func:`order_positives` orders a signer's genuine records by intra-writer spread.

Everything is deterministic for a fixed input: no hidden RNG.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from preprocessing.signature_preprocessing import load_preprocessed_image
from scoring.handcrafted_features import INK_THRESHOLD

# Number of equal-frequency (aspect, density) bands per script. Three keeps each stratum
# large enough to fill a PK batch while still separating short from long signatures.
DEFAULT_STRATUM_BANDS = 3

PositiveMining = Literal["random", "hardest", "easy-positive"]


def _ratio(first: float, second: float) -> float:
    """Symmetric ratio in ``[0, 1]`` that equals 1 when both values match."""
    left, right = abs(float(first)), abs(float(second))
    largest = max(left, right)
    if largest <= 0.0:
        return 1.0
    return min(left, right) / largest


def record_shape_stats(
    record: object,
    *,
    already_preprocessed: bool = False,
    ink: str = "auto",
) -> tuple[float, float]:
    """Return the ``(aspect, density)`` of the ink in one record's preprocessed image.

    This is the cheap, threshold-only measurement used for stratification. It mirrors the
    fixed ink cut of ``scripts/analyze_random_false_accepts.image_metadata`` (``< 200``),
    not the full thinning/Sobel descriptor, because stratification only needs a coarse
    length/stroke proxy and runs over the whole training split.

    ``aspect`` is the ink bounding-box width/height (length proxy); ``density`` is the ink
    fraction inside that box (stroke/pen proxy). Both are preserved by the Stage 2.2 tight
    crop + uniform resize, so they are comparable across images.
    """
    image = load_preprocessed_image(
        record.image_path,  # type: ignore[attr-defined]
        already_preprocessed=already_preprocessed,
        ink=ink,  # type: ignore[arg-type]
    )
    mask = image < INK_THRESHOLD
    rows, columns = np.where(mask)
    if rows.size == 0:
        return 0.0, 0.0
    width = int(columns.max() - columns.min() + 1)
    height = int(rows.max() - rows.min() + 1)
    aspect = width / max(height, 1)
    density = float(mask.sum()) / max(width * height, 1)
    return aspect, density


def _band_edges(values: Sequence[float], bands: int) -> np.ndarray:
    """Return the quantile edges for ``bands`` equal-frequency buckets.

    Fewer distinct values than bands, or ``bands < 2``, yields no edges, so every value
    lands in a single band (the stratum then varies only by script).
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if bands < 2 or ordered.size < bands:
        return np.empty(0, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, bands + 1)[1:-1]
    return np.unique(np.quantile(ordered, quantiles))


def signer_strata(
    records: Sequence[object],
    *,
    script_of: Mapping[str, str] | None = None,
    bands: int = DEFAULT_STRATUM_BANDS,
    already_preprocessed: bool = False,
    ink: str = "auto",
    progress_every: int = 0,
) -> dict[str, str]:
    """Group signers into ``(script, length, stroke)`` strata.

    A signer's shape is summarised by the **median** aspect/density of its genuine
    samples (falling back to its forgeries when no genuine sample exists). Within each
    script the signers are split into ``bands`` equal-frequency aspect buckets and
    ``bands`` equal-frequency density buckets, so every stratum is a script-homogeneous,
    length- and stroke-matched group -- the hard stratum made explicit.

    Args:
        records: Manifest records exposing ``image_path``, ``signer_id`` and ``is_forgery``.
        script_of: Optional ``signer -> script`` map (e.g. from
            :func:`training.stage3_metric_learning.dataset_labels`). ``None`` puts every
            signer in one script group.
        bands: Number of equal-frequency bands per axis. ``1`` reduces the stratum to the
            script alone.
        already_preprocessed: Forwarded to the shared image loader.
        ink: Retained for loader compatibility; ignored by Stage 2.2.
        progress_every: Print progress every N images. ``0`` disables it.

    Returns:
        A ``signer -> stratum_key`` map (``"<script>|a<band>|d<band>"``), directly usable
        as ``PKBatchSampler(strata=...)``.
    """
    if bands < 1:
        raise ValueError("bands must be at least 1")

    shapes: dict[str, dict[bool, list[tuple[float, float]]]] = defaultdict(
        lambda: {False: [], True: []}
    )
    total = len(records)
    for index, record in enumerate(records, start=1):
        stats = record_shape_stats(
            record, already_preprocessed=already_preprocessed, ink=ink
        )
        shapes[record.signer_id][bool(record.is_forgery)].append(stats)  # type: ignore[attr-defined]
        if progress_every and index % progress_every == 0:
            print(f"{index}/{total} signatures measured for strata")

    medians: dict[str, tuple[float, float]] = {}
    for signer, groups in shapes.items():
        samples = groups[False] or groups[True]
        if not samples:
            continue
        medians[signer] = (
            float(np.median([aspect for aspect, _ in samples])),
            float(np.median([density for _, density in samples])),
        )

    by_script: dict[str, list[str]] = defaultdict(list)
    for signer in medians:
        by_script[(script_of or {}).get(signer, "")].append(signer)

    strata: dict[str, str] = {}
    for script, signers in by_script.items():
        aspect_edges = _band_edges([medians[signer][0] for signer in signers], bands)
        density_edges = _band_edges([medians[signer][1] for signer in signers], bands)
        for signer in signers:
            aspect_band = int(np.digitize(medians[signer][0], aspect_edges))
            density_band = int(np.digitize(medians[signer][1], density_edges))
            strata[signer] = f"{script}|a{aspect_band}|d{density_band}"
    return strata


def pair_is_hard(
    first: tuple[float, float],
    second: tuple[float, float],
    *,
    tolerance: float = 0.1,
) -> bool:
    """Return whether two ``(aspect, density)`` shapes are within ``tolerance`` of each other.

    Mirrors the hard-stratum test used by the feature audit: both the length (aspect) and
    the stroke (density) ratios must reach ``1 - tolerance``.
    """
    aspect_ratio = _ratio(first[0], second[0])
    density_ratio = _ratio(first[1], second[1])
    return aspect_ratio >= 1.0 - tolerance and density_ratio >= 1.0 - tolerance


def embedding_snapshot(
    model: nn.Module,
    records: Sequence[object],
    *,
    already_preprocessed: bool = False,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
    workers: int = 0,
) -> np.ndarray:
    """Embed ``records`` with the current model and return them in order.

    A thin wrapper over :func:`training.stage3_metric_learning.embed_records` so the
    snapshot used for mining is computed exactly like the one used for evaluation.
    """
    from training.stage3_metric_learning import embed_records

    return embed_records(
        model,
        records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
    )


def mine_hard_negatives(
    embeddings: np.ndarray,
    records: Sequence[object],
    *,
    k: int = 4,
    strata: Mapping[str, str] | None = None,
    same_stratum_only: bool = True,
) -> dict[int, list[int]]:
    """Return, per genuine record index, its ``k`` hardest cross-signer genuine impostors.

    ``embeddings`` must be L2-normalised and in the same order as ``records`` (as returned
    by :func:`embedding_snapshot`). Hardness is cosine similarity, so the most similar
    cross-signer genuine signature is the hardest negative.

    Args:
        embeddings: ``(N, D)`` L2-normalised embeddings.
        records: Manifest records, index-aligned with ``embeddings``.
        k: Number of negatives to keep per anchor.
        strata: Optional ``signer -> stratum`` map. When given with ``same_stratum_only``,
            only impostors in the anchor's own stratum are considered, so mining targets
            the hard (same script, length and stroke) case rather than easy cross-script
            pairs.
        same_stratum_only: Restrict candidates to the anchor's stratum when ``strata`` is
            supplied.

    Returns:
        ``anchor_index -> [negative_index, ...]`` (hardest first). Anchors without any
        candidate are omitted.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D")
    if len(records) != embeddings.shape[0]:
        raise ValueError("records and embeddings must have the same length")
    if k < 1:
        raise ValueError("k must be at least 1")

    # Unit-length embeddings: the dot product is the cosine similarity.
    similarity = embeddings @ embeddings.T
    signer_ids = np.array([str(record.signer_id) for record in records], dtype=object)  # type: ignore[attr-defined]
    genuine = np.array([not bool(record.is_forgery) for record in records])  # type: ignore[attr-defined]

    same_signer = signer_ids[:, None] == signer_ids[None, :]
    # Candidate negatives: a genuine signature of another signer.
    candidate = genuine[None, :] & (~same_signer)
    if same_stratum_only and strata:
        stratum_of = np.array(
            [strata.get(str(record.signer_id), "") for record in records],  # type: ignore[attr-defined]
            dtype=object,
        )
        candidate = candidate & (stratum_of[:, None] == stratum_of[None, :])

    mined: dict[int, list[int]] = {}
    for anchor in range(len(records)):
        if not genuine[anchor]:
            continue
        row = np.where(candidate[anchor])[0]
        if row.size == 0:
            continue
        order = row[np.argsort(similarity[anchor, row])[::-1]]
        mined[anchor] = [int(index) for index in order[:k]]
    return mined


def order_positives(
    embeddings: np.ndarray,
    records: Sequence[object],
    *,
    mode: PositiveMining = "random",
) -> dict[str, list[int]]:
    """Order each signer's genuine records from most to least spread (or the reverse).

    ``PKBatchSampler`` takes the first ``K`` entries of a signer's list, so:

    * ``"hardest"`` puts the genuine samples **farthest** from the signer's centroid first,
      anchoring the margin to the signer's real intra-writer variability;
    * ``"easy-positive"`` puts the samples **closest** to the centroid first, which curbs
      collapse (Yu et al., *Easy Positive Hard Negative*).

    ``"random"`` (or a signer with two or fewer genuine samples) returns the indices
    unchanged, so the sampler keeps its uniform draw.
    """
    by_signer: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if not bool(record.is_forgery):  # type: ignore[attr-defined]
            by_signer[str(record.signer_id)].append(index)  # type: ignore[attr-defined]

    ordered: dict[str, list[int]] = {}
    for signer, indices in by_signer.items():
        if mode == "random" or len(indices) <= 2:
            ordered[signer] = list(indices)
            continue
        vectors = np.asarray(embeddings[indices], dtype=np.float64)
        centroid = vectors.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 0.0:
            ordered[signer] = list(indices)
            continue
        centroid = centroid / norm
        distance_from_centroid = 1.0 - vectors @ centroid
        if mode == "easy-positive":
            order = np.argsort(distance_from_centroid)
        else:  # hardest
            order = np.argsort(distance_from_centroid)[::-1]
        ordered[signer] = [indices[int(position)] for position in order]
    return ordered
