"""Compare two signature images: the deep cosine score and the eight handcrafted features.

This is a small, single-pair companion to the batch evaluation scripts. It loads a
trained ConvNeXt-Tiny Siamese checkpoint, reads both signatures through the *same*
Stage 2.2 loader (:func:`preprocessing.signature_preprocessing.load_preprocessed_image`)
that the model and the handcrafted extractor share, and prints:

* ``S_deep``       - the cosine similarity of the two 512-d L2-normalised embeddings.
* eight features   - the handcrafted geometric/structural metrics from
  :mod:`scoring.handcrafted_features`, in :data:`FEATURE_NAMES` order.

The outputs match the quantities that ``scoring/fusion.py`` fuses, so the numbers shown
here are exactly the inputs to the weighted/logistic rule. With ``--fusion-config`` the
fused score the fitted rule would produce is printed as well, for a one-pair sanity check.

Usage:
    python compare_sign.py signature_a.png signature_b.png
    python compare_sign.py a.png b.png --checkpoint best_model.pt --already-preprocessed
    python compare_sign.py a.png b.png --fusion-config fusion.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from preprocessing.signature_preprocessing import (
    load_preprocessed_image,
    to_model_input,
)
from scoring.fusion import (
    HAND_NORMALIZATION_KEY,
    FusionScorer,
    HandNormalizer,
    load_fusion_config,
)
from scoring.handcrafted_features import (
    DISTANCE_FEATURES,
    FEATURE_NAMES,
    describe_image,
    hand_similarity_vector,
    pair_features,
)
from training.stage3_metric_learning import SiameseSignatureModel

# The checkpoint that ships beside the code; override with --checkpoint.
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "best_model.pt"


def load_model(checkpoint_path: Path, device: torch.device) -> SiameseSignatureModel:
    """Rebuild the encoder from a training checkpoint and put it in eval mode.

    The architecture is imported from :mod:`training.stage3_metric_learning` so it can
    never drift from the class the checkpoint was saved with.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        KeyError: If the checkpoint has no ``model_state_dict``.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"no checkpoint found at {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise KeyError("checkpoint must contain a 'model_state_dict' entry")
    model = SiameseSignatureModel(
        pretrained=False, embedding_dim=int(checkpoint.get("embedding_dim", 512))
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def deep_cosine_score(
    model: SiameseSignatureModel,
    image_a: np.ndarray,
    image_b: np.ndarray,
    device: torch.device,
) -> float:
    """Return ``S_deep``: the cosine similarity of two preprocessed uint8 images.

    Both images go through :func:`to_model_input`, the exact conversion the training
    dataset uses, so the forward pass sees the same pixels as at fit time.
    """
    batch = np.stack([to_model_input(image_a), to_model_input(image_b)])
    embeddings = model(torch.from_numpy(batch).to(device))
    # ``forward`` already L2-normalises, so the dot product is the cosine similarity.
    return float(embeddings[0] @ embeddings[1])


def handcrafted_features(
    image_a: np.ndarray, image_b: np.ndarray
) -> dict[str, float]:
    """Return the eight handcrafted pair features, keys in :data:`FEATURE_NAMES` order."""
    return pair_features(describe_image(image_a), describe_image(image_b))


def _feature_direction(name: str) -> str:
    """Describe whether a larger or smaller value means "more alike" for a feature."""
    if name in DISTANCE_FEATURES:
        return "distance (smaller = more alike)"
    return "similarity (larger = more alike)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print S_deep and the eight handcrafted features for one signature pair."
    )
    parser.add_argument("image_a", type=Path, help="First signature image.")
    parser.add_argument("image_b", type=Path, help="Second signature image.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Trained Siamese checkpoint (default: best_model.pt beside this file).",
    )
    parser.add_argument(
        "--already-preprocessed",
        action="store_true",
        help="Read the files as Stage 2.2 grayscale instead of running Stage 2.2.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument(
        "--fusion-config",
        type=Path,
        default=None,
        help="Optional fusion.json; also prints the fitted fused score for this pair.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    # One shared loading path for both modalities, so the features and the embedding
    # are computed on identical pixels.
    image_a = load_preprocessed_image(
        args.image_a, already_preprocessed=args.already_preprocessed
    )
    image_b = load_preprocessed_image(
        args.image_b, already_preprocessed=args.already_preprocessed
    )

    model = load_model(args.checkpoint, device)
    deep = deep_cosine_score(model, image_a, image_b, device)
    features = handcrafted_features(image_a, image_b)

    print(f"image A : {args.image_a}")
    print(f"image B : {args.image_b}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"preprocessed shapes: A={image_a.shape} B={image_b.shape}")
    print()
    print(f"S_deep (cosine similarity): {deep:.4f}")
    print()
    print("Handcrafted features")
    print(f"  {'feature':<30}{'value':>9}   direction")
    for name in FEATURE_NAMES:
        print(f"  {name:<30}{features[name]:>9.4f}   {_feature_direction(name)}")

    # Mean over the "higher is more similar" vector: x_slant_diff is flipped first, so
    # this is the single handcrafted score the weighted rule consumes.
    hand_similarity = hand_similarity_vector(features)
    print()
    print(f"  {'hand mean (similarity space)':<30}{hand_similarity.mean():>9.4f}")

    if args.fusion_config is not None:
        config = load_fusion_config(args.fusion_config)
        scorer = FusionScorer(config)
        # Per-dataset normalisation needs a dataset label, which a raw file does not
        # carry; an unknown label leaves the features unchanged (no-op), matching the
        # fused behaviour when no normaliser applies.
        normalizer = HandNormalizer.from_metadata(
            config.metadata.get(HAND_NORMALIZATION_KEY)
        )
        scored_features = features
        if normalizer is not None:
            scored_features = normalizer.transform_features(features, None)
        print()
        print(f"Fusion rule: {config.type} (config: {args.fusion_config})")
        print(f"  {'fused score':<30}{scorer.score(deep, scored_features):>9.4f}")
        if config.threshold is not None:
            print(f"  {'fused threshold':<30}{config.threshold:>9.4f}")


if __name__ == "__main__":
    main()

