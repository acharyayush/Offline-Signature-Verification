"""Train the Stage 3 ConvNeXt-Tiny signature embedding model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from preprocessing.augmentation import STRENGTHS, augmentation_config
from preprocessing.signature_preprocessing import DEFAULT_TARGET_SIZE
from scoring.fusion import enroll_and_build_queries, score_queries
from scoring.metrics import eer_threshold
from training.stage3_metric_learning import (
    NegativePool,
    PKBatchSampler,
    SignatureDataset,
    SiameseSignatureModel,
    dataset_labels,
    embed_records,
    load_manifest,
    multi_similarity_loss,
    triplet_loss,
)
from training.hard_mining import (
    embedding_snapshot,
    mine_hard_negatives,
    order_positives,
    signer_strata,
)


def _device_from_argument(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_epoch(
    model: SiameseSignatureModel,
    loader: DataLoader,
    device: torch.device,
    *,
    mining: Literal["semi-hard", "batch-hard"],
    margin: float,
    optimizer: torch.optim.Optimizer | None = None,
    negative_pool: NegativePool = "split",
    forgery_weight: float = 1.0,
    loss_name: Literal["triplet", "multi-similarity"] = "triplet",
    ms_alpha: float = 2.0,
    ms_beta: float = 40.0,
    ms_base: float = 0.5,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {"loss": 0.0}
    batch_count = 0

    for images, signer_ids, is_forgery in loader:
        images = images.to(device)
        signer_ids = signer_ids.to(device)
        is_forgery = is_forgery.to(device=device, dtype=torch.bool)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            embeddings = model(images)
            if loss_name == "multi-similarity":
                loss_value, metrics = multi_similarity_loss(
                    embeddings,
                    signer_ids,
                    is_forgery,
                    alpha=ms_alpha,
                    beta=ms_beta,
                    base=ms_base,
                    negative_pool=negative_pool,
                    forgery_weight=forgery_weight,
                )
            else:
                loss_value, metrics = triplet_loss(
                    embeddings,
                    signer_ids,
                    is_forgery,
                    margin=margin,
                    mining=mining,
                    negative_pool=negative_pool,
                    forgery_weight=forgery_weight,
                )
            if training:
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    max_norm=5.0,
                )
                optimizer.step()

        totals["loss"] += loss_value.detach().item()
        # ``get`` keeps this robust when the loss starts reporting a new metric.
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value.item()
        batch_count += 1

    if batch_count == 0:
        raise RuntimeError("data loader produced no batches")
    return {name: value / batch_count for name, value in totals.items()}


def _validation_eer(
    model: SiameseSignatureModel,
    validation_records,
    *,
    references: int,
    already_preprocessed: bool,
    ink: str,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> float | None:
    """Return the signer-disjoint validation EER on skilled forgeries, or ``None``.

    This is the metric that is actually reported, so using it to pick the checkpoint stops
    the triplet-loss scale from deciding the run. It reuses the shared protocol
    (``embed_records`` + ``enroll_and_build_queries`` + ``score_queries``), so the number
    logged here is computed exactly like the number in ``training.evaluate``.

    Returns ``None`` when the validation split cannot be enrolled (too few genuine images
    per signer), so the caller can fall back to the loss.
    """
    embeddings = embed_records(
        model,
        validation_records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
    )
    try:
        enrollment = enroll_and_build_queries(validation_records, references)
    except ValueError:
        return None
    scores = score_queries(embeddings, [], enrollment, None)
    genuine = scores["deep_genuine"]
    skilled = scores["deep_skilled"]
    if genuine.size == 0 or skilled.size == 0:
        return None
    return float(eer_threshold(genuine, skilled)[1])


def _script_of(records, image_root: Path) -> dict[str, str]:
    """Return ``signer -> source dataset`` labels, or ``{}`` when paths are not under root."""
    try:
        labels = dataset_labels(records, image_root)
    except ValueError:
        return {}
    return {record.signer_id: label for record, label in zip(records, labels)}


def _validation_hard_random_eer(
    model: SiameseSignatureModel,
    validation_records,
    strata,
    *,
    references: int,
    already_preprocessed: bool,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> float | None:
    """Return the validation EER on *within-stratum* random impostors, or ``None``.

    This is the metric the hard-random failure lives in: a different writer who matches the
    reference in script, length and stroke. ``training.evaluate``'s random pool is
    within-dataset (script) only; here it is tightened to the signer's stratum, so the
    checkpoint is selected by the number that actually matters instead of skilled-forgery
    EER. Returns ``None`` when the validation split cannot be enrolled, the strata are
    unavailable, or a stratum has too few impostors to define an operating point.
    """
    embeddings = embed_records(
        model,
        validation_records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
    )
    try:
        enrollment = enroll_and_build_queries(validation_records, references)
    except ValueError:
        return None
    genuine_scores: list[float] = []
    hard_random_scores: list[float] = []
    for query in enrollment.queries:
        reference_indices = enrollment.references[query.target_signer]
        score = float((embeddings[reference_indices] @ embeddings[query.index]).mean())
        if query.kind == "genuine":
            genuine_scores.append(score)
        elif query.kind == "random":
            query_signer = validation_records[query.index].signer_id
            # A random query is "hard" when it shares the reference signer's stratum
            # (same script, length and stroke band) -- the confusable impostor.
            if strata.get(query_signer, "\x00") == strata.get(query.target_signer, "\x01"):
                hard_random_scores.append(score)
    if len(genuine_scores) < 2 or len(hard_random_scores) < 2:
        return None
    return float(
        eer_threshold(np.asarray(genuine_scores), np.asarray(hard_random_scores))[1]
    )


def _set_seed(seed: int, device: torch.device) -> None:
    # This must be set before CUDA work starts. It makes cuBLAS reductions
    # deterministic on supported CUDA versions.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    elif device.type == "mps":
        warnings.warn(
            "MPS does not guarantee deterministic training; use --device cpu "
            "or a deterministic CUDA setup for repeatable results.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        torch.use_deterministic_algorithms(True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage3"))
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--ink", choices=("auto", "light", "dark"), default="auto")
    parser.add_argument(
        "--already-preprocessed",
        action="store_true",
        help="Input files are already Stage 2.2 output images (default 384x192)",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--phase1-epochs", type=int, default=5)
    parser.add_argument("--phase2-epochs", type=int, default=20)
    parser.add_argument("--signers-per-batch", type=int, default=12)
    parser.add_argument("--genuine-per-signer", type=int, default=4)
    parser.add_argument("--forgeries-per-signer", type=int, default=2)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument(
        "--negative-pool",
        choices=("split", "union"),
        default="split",
        help=(
            "How the two negative kinds are mined. 'split' (default) mines the "
            "cross-signer genuine pool and the same-signer forgery pool separately and "
            "adds the losses, so more forgeries add signal. 'union' merges them and takes "
            "the single closest negative, which lets forgeries crowd out the cross-signer "
            "negatives that teach identity separation (the previous behaviour)."
        ),
    )
    parser.add_argument(
        "--forgery-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Weight of the forgery term relative to the identity term under "
            "--negative-pool split. The terms are combined as "
            "(identity + w * forgery) / (1 + w), so the loss magnitude stays comparable "
            "to an identity-only loss."
        ),
    )
    parser.add_argument(
        "--select-metric",
        choices=("eer", "loss", "hard-random-eer"),
        default="eer",
        help=(
            "What the best checkpoint is chosen by. 'eer' (default) uses the signer-"
            "disjoint validation EER on skilled forgeries -- the metric that is reported "
            "-- which stops the triplet loss scale from deciding the run. 'loss' is the "
            "previous behaviour."
        ),
    )
    parser.add_argument(
        "--eval-references",
        type=int,
        default=2,
        help="Enrolled references per signer when computing the validation EER.",
    )
    parser.add_argument(
        "--balance-datasets",
        action="store_true",
        help=(
            "Sample signers so every source dataset contributes an equal share of each "
            "batch, instead of sampling signers uniformly. Without this, a dataset with "
            "more signers dominates the gradient. Requires the manifest paths to sit "
            "under --image-root."
        ),
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help=(
            "Augment the training split only. Four transforms, one per real-world cause: "
            "rotation (cheque tilt), stroke width (a different pen), ink contrast (pen "
            "pressure) and blur (scan quality). Validation and test data are never "
            "augmented, because the checkpoint is selected by the validation EER. Each "
            "augmented image is re-whitened and re-fitted through the same crop + resize as "
            "inference, so the representation contract is unchanged."
        ),
    )
    parser.add_argument(
        "--augment-strength",
        choices=STRENGTHS,
        default="standard",
        help=(
            "Augmentation preset used with --augment. 'standard' tilts up to 20 degrees; "
            "'light' up to 10; 'strong' up to 26."
        ),
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--loss",
        choices=("triplet", "multi-similarity"),
        default="triplet",
        help=(
            "'triplet' (default) mines the single hardest negative per anchor. "
            "'multi-similarity' weights every candidate by its relative hardness, so all "
            "the hard impostors a batch contains push on the embedding -- which is what "
            "the hard-random (same script/length/pen) case needs."
        ),
    )
    parser.add_argument("--ms-alpha", type=float, default=2.0, help="Multi-similarity positive temperature.")
    parser.add_argument("--ms-beta", type=float, default=40.0, help="Multi-similarity negative temperature.")
    parser.add_argument("--ms-base", type=float, default=0.5, help="Multi-similarity margin (lambda).")
    parser.add_argument(
        "--batch-stratify",
        choices=("none", "script", "script+length"),
        default="none",
        help=(
            "Draw a fraction of batches from a single signer stratum instead of sampling "
            "signers across scripts. 'script' groups by script only; 'script+length' also "
            "matches length and stroke band, so the batch's identity negatives are the hard "
            "within-script impostors. 'none' (default) keeps uniform sampling."
        ),
    )
    parser.add_argument(
        "--homogeneous-batches",
        type=float,
        default=0.7,
        help="Fraction of batches drawn from a single stratum when --batch-stratify is on (default 0.7).",
    )
    parser.add_argument(
        "--stratum-bands",
        type=int,
        default=3,
        help="Equal-frequency aspect/density bands per script for --batch-stratify script+length.",
    )
    parser.add_argument(
        "--hard-batch-probability",
        type=float,
        default=0.5,
        help="Fraction of batches built from mined hard negatives when mining is active.",
    )
    parser.add_argument(
        "--mine-k",
        type=int,
        default=4,
        help="Hard negatives mined per anchor (0 disables mining).",
    )
    parser.add_argument(
        "--mine-every",
        type=int,
        default=1,
        help="Refresh the mined hard pairs / positive order every N epochs (default 1).",
    )
    parser.add_argument(
        "--positive-mining",
        choices=("random", "hardest", "easy-positive"),
        default="random",
        help=(
            "How a signer's K genuine positives are chosen. 'random' (default) draws "
            "uniformly; 'hardest' picks the most spread samples (anchors the margin to real "
            "intra-writer variability); 'easy-positive' picks the tightest cluster."
        ),
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help=(
            "Phase 1 (warm-up) uses diverse, random batches; phase 2 (fine-tune) turns on "
            "homogeneous stratified batches and hard-negative mining. Recommended with "
            "--batch-stratify."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.phase1_epochs < 0 or args.phase2_epochs < 0:
        raise ValueError("epoch counts cannot be negative")
    if args.phase1_epochs + args.phase2_epochs == 0:
        raise ValueError("at least one training phase must have a positive epoch count")
    if args.workers < 0:
        raise ValueError("workers cannot be negative")
    if args.margin <= 0:
        raise ValueError("margin must be positive")
    if args.forgery_loss_weight < 0:
        raise ValueError("forgery-loss-weight cannot be negative")
    if args.eval_references < 1:
        raise ValueError("eval-references must be at least 1")
    if not 0.0 <= args.homogeneous_batches <= 1.0:
        raise ValueError("homogeneous-batches must be in [0, 1]")
    if not 0.0 <= args.hard_batch_probability <= 1.0:
        raise ValueError("hard-batch-probability must be in [0, 1]")
    if args.mine_k < 0:
        raise ValueError("mine-k cannot be negative")
    if args.mine_every < 1:
        raise ValueError("mine-every must be at least 1")
    if args.stratum_bands < 1:
        raise ValueError("stratum-bands must be at least 1")
    if args.batch_stratify != "none" and args.balance_datasets:
        print(
            "warning: --batch-stratify supersedes --balance-datasets: one spreads a batch "
            "across scripts, the other concentrates it within a script, so they fight."
        )

    device = _device_from_argument(args.device)
    _set_seed(args.seed, device)
    train_records, validation_records = load_manifest(args.manifest, args.image_root)
    all_signers = sorted(
        {record.signer_id for record in train_records + validation_records}
    )
    signer_to_index = {signer: index for index, signer in enumerate(all_signers)}

    # Optional dataset-balanced signer sampling. Signers are otherwise sampled uniformly,
    # so a dataset that holds more signers contributes proportionally more of every batch
    # and its script dominates the gradient.
    image_root = (
        Path(args.image_root).expanduser().resolve()
        if args.image_root
        else Path(args.manifest).expanduser().resolve().parent
    )
    signer_groups: dict[str, str] = {}
    if args.balance_datasets:
        labels = dataset_labels(train_records + validation_records, image_root)
        signer_groups = {
            record.signer_id: label
            for record, label in zip(train_records + validation_records, labels)
        }
        per_dataset: dict[str, int] = {}
        for label in signer_groups.values():
            per_dataset[label] = per_dataset.get(label, 0) + 1
        print(
            f"Dataset-balanced sampling over {len(per_dataset)} datasets: "
            f"{sorted(per_dataset.items())}"
        )

    # Optional script/length stratification for homogeneous batches and the hard-random
    # selection metric. 'script' uses the script only; 'script+length' also bands length
    # and stroke, which is what makes a batch's identity negatives hard.
    need_strata = args.batch_stratify != "none" or args.select_metric == "hard-random-eer"
    strata: dict[str, str] = {}
    if need_strata:
        script_of = _script_of(train_records + validation_records, image_root)
        bands = 1 if args.batch_stratify == "script" else args.stratum_bands
        strata = signer_strata(
            train_records + validation_records,
            script_of=script_of,
            bands=bands,
            already_preprocessed=args.already_preprocessed,
            ink=args.ink,
        )
        print(
            f"Strata: {len(set(strata.values()))} groups over {len(strata)} signers "
            f"(bands={bands})"
        )

    # Training-only augmentation: rotation, stroke width, ink contrast and blur. One config
    # for every record, because none of the four transforms is script-specific.
    if args.augment:
        print(f"Augmentation: strength={args.augment_strength}")

    train_dataset = SignatureDataset(
        train_records,
        signer_to_index,
        already_preprocessed=args.already_preprocessed,
        ink=args.ink,
        augment=args.augment,
        augment_config=augmentation_config(args.augment_strength),
        augment_seed=args.seed,
    )
    # Validation is never augmented: the checkpoint is selected by the validation EER.
    validation_dataset = SignatureDataset(
        validation_records,
        signer_to_index,
        already_preprocessed=args.already_preprocessed,
        ink=args.ink,
    )

    train_sampler = PKBatchSampler(
        train_records,
        signers_per_batch=args.signers_per_batch,
        genuine_per_signer=args.genuine_per_signer,
        forgeries_per_signer=args.forgeries_per_signer,
        seed=args.seed,
        signer_groups=signer_groups,
        strata=strata,
        homogeneous_probability=args.homogeneous_batches,
    )
    # Positive mining is read by the sampler each epoch; the order itself is installed by
    # ``_refresh_sampling`` below.
    train_sampler.positive_mining = args.positive_mining
    validation_eligible_signers = {
        record.signer_id
        for record in validation_records
        if not record.is_forgery
    }
    genuine_counts = {
        signer: sum(
            record.signer_id == signer and not record.is_forgery
            for record in validation_records
        )
        for signer in validation_eligible_signers
    }
    eligible_validation_signers = sum(count >= 2 for count in genuine_counts.values())
    if eligible_validation_signers < 2:
        raise ValueError(
            "validation needs at least two signers with two genuine images each"
        )
    validation_batch_signers = min(args.signers_per_batch, eligible_validation_signers)
    validation_sampler = PKBatchSampler(
        validation_records,
        signers_per_batch=validation_batch_signers,
        genuine_per_signer=2,
        forgeries_per_signer=args.forgeries_per_signer,
        seed=args.seed,
        signer_groups=signer_groups,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=validation_sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Using device: {device}")
    model = SiameseSignatureModel(pretrained=not args.no_pretrained).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    # The checkpoint is chosen by the metric that gets reported, not by the training
    # objective: the triplet loss scale depends on the batch composition (how many
    # forgeries, which signers, which script mix), so selecting on it makes a data-mix
    # change look like a quality change.
    best_selection_score = math.inf
    best_selection_metric = "validation_loss"

    # Hard-negative mining and positive mining both need the current embeddings. They are
    # refreshed every --mine-every epochs so the mined set tracks the model.
    mining_active = args.mine_k > 0
    refresh_needed = mining_active or args.positive_mining != "random"

    def _refresh_sampling() -> None:
        """Re-mine hard pairs and re-order positives from the current embeddings."""
        embeddings = embedding_snapshot(
            model,
            train_records,
            already_preprocessed=args.already_preprocessed,
            device=device,
            batch_size=64,
            workers=args.workers,
        )
        if mining_active:
            train_sampler.set_hard_pairs(
                mine_hard_negatives(
                    embeddings,
                    train_records,
                    k=args.mine_k,
                    strata=strata or None,
                    same_stratum_only=True,
                )
            )
        if args.positive_mining != "random":
            train_sampler.set_positive_order(
                order_positives(embeddings, train_records, mode=args.positive_mining)
            )

    phases: list[tuple[str, int, float, Literal["semi-hard", "batch-hard"]]] = [
        ("warmup", args.phase1_epochs, 1e-3, "semi-hard"),
        ("fine_tune", args.phase2_epochs, 1e-4, "batch-hard"),
    ]
    global_epoch = 0
    eer_unavailable = False
    for phase_name, epoch_count, learning_rate, mining in phases:
        if epoch_count == 0:
            continue
        if phase_name == "warmup":
            model.freeze_backbone()
        else:
            model.unfreeze_last_stages(count=2)

        # Curriculum: warm-up stays diverse; fine-tune turns on homogeneous stratified
        # batches and mined hard pairs, so the model first learns coarse script separation
        # and only then is pushed on the hard within-script writers.
        if args.curriculum and phase_name == "warmup":
            train_sampler.homogeneous_probability = 0.0
            train_sampler.hard_batch_probability = 0.0
        else:
            train_sampler.homogeneous_probability = args.homogeneous_batches
            train_sampler.hard_batch_probability = args.hard_batch_probability

        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
            weight_decay=1e-4,
        )
        for phase_epoch in range(epoch_count):
            train_sampler.set_epoch(global_epoch)
            # Vary the augmentation draw per epoch; the per-sample seed makes it
            # reproducible for a fixed (--seed, epoch, index).
            train_dataset.set_epoch(global_epoch)
            # Re-mine hard pairs / re-order positives from the current embeddings.
            if refresh_needed and global_epoch % args.mine_every == 0:
                _refresh_sampling()
            train_metrics = _run_epoch(
                model,
                train_loader,
                device,
                mining=mining,
                margin=args.margin,
                optimizer=optimizer,
                negative_pool=args.negative_pool,
                forgery_weight=args.forgery_loss_weight,
                loss_name=args.loss,
                ms_alpha=args.ms_alpha,
                ms_beta=args.ms_beta,
                ms_base=args.ms_base,
            )
            # Validate with batch-hard in every phase: semi-hard and batch-hard
            # losses are not comparable, which would skew best-checkpoint selection.
            validation_metrics = _run_epoch(
                model,
                validation_loader,
                device,
                mining="batch-hard",
                margin=args.margin,
                negative_pool=args.negative_pool,
                forgery_weight=args.forgery_loss_weight,
                loss_name=args.loss,
                ms_alpha=args.ms_alpha,
                ms_beta=args.ms_beta,
                ms_base=args.ms_base,
            )
            global_epoch += 1
            record: dict[str, object] = {
                "phase": phase_name,
                "epoch": phase_epoch + 1,
                "train": train_metrics,
                "validation": validation_metrics,
            }

            selection_score = validation_metrics["loss"]
            selection_metric = "validation_loss"
            if args.select_metric == "eer":
                validation_eer = _validation_eer(
                    model,
                    validation_records,
                    references=args.eval_references,
                    already_preprocessed=args.already_preprocessed,
                    ink=args.ink,
                    device=device,
                    batch_size=64,
                    workers=args.workers,
                )
                if validation_eer is not None:
                    record["validation_eer_skilled"] = validation_eer
                    selection_score = validation_eer
                    selection_metric = "validation_eer_skilled"
                elif not eer_unavailable:
                    # Say it once instead of silently selecting on the loss: a quiet
                    # fallback is exactly how the forgery-count confound went unnoticed.
                    eer_unavailable = True
                    print(
                        "warning: validation EER is unavailable (a validation signer has "
                        f"at most {args.eval_references} genuine images); "
                        "selecting on the triplet loss instead. Lower --eval-references."
                    )
            elif args.select_metric == "hard-random-eer":
                validation_eer = _validation_hard_random_eer(
                    model,
                    validation_records,
                    strata,
                    references=args.eval_references,
                    already_preprocessed=args.already_preprocessed,
                    device=device,
                    batch_size=64,
                    workers=args.workers,
                )
                if validation_eer is not None:
                    record["validation_eer_hard_random"] = validation_eer
                    selection_score = validation_eer
                    selection_metric = "validation_eer_hard_random"
                elif not eer_unavailable:
                    eer_unavailable = True
                    print(
                        "warning: hard-random validation EER is unavailable (too few "
                        "within-stratum impostors or enrollable signers); selecting on the "
                        "triplet loss instead."
                    )
            print(json.dumps(record))

            if selection_score < best_selection_score:
                best_selection_score = selection_score
                best_selection_metric = selection_metric
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "embedding_dim": model.embedding_dim,
                        # Selection provenance: which metric chose this checkpoint and
                        # what it scored, plus the epoch's validation loss for reference.
                        "selection_metric": best_selection_metric,
                        "selection_score": best_selection_score,
                        "validation_loss": validation_metrics["loss"],
                        "epoch": global_epoch,
                        "phase": phase_name,
                        "seed": args.seed,
                        "negative_pool": args.negative_pool,
                        "forgery_loss_weight": args.forgery_loss_weight,
                        "preprocessing": {
                            "already_preprocessed": args.already_preprocessed,
                            "ink": args.ink,
                            "target_size": list(DEFAULT_TARGET_SIZE),
                            # Stage 2.2 default: true grayscale ink preserved, paper
                            # background forced to pure white.
                            "background_mode": "whiten",
                            "augment": args.augment,
                            "augment_strength": args.augment_strength if args.augment else None,
                        },
                    },
                    checkpoint_path,
                )

    print(f"Best checkpoint: {checkpoint_path} ({best_selection_metric}={best_selection_score:.4f})")


if __name__ == "__main__":
    main()
