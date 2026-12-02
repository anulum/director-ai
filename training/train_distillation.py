#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Knowledge Distillation
"""Distil a 3-class NLI teacher into a compact Lite Scorer v2 student.

The student learns from teacher soft labels with KL divergence plus hard labels
with cross-entropy. Public accuracy and latency claims are forbidden until the
held-out evaluator and evidence recorder write a reviewed evidence packet.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.distillation_run_receipt import stage_checkpoint
from training.distillation_selection import (
    NLI_LABEL_ORDER,
    CheckpointSelection,
    select_checkpoint_rows,
    selected_rows_sha256,
)
from training.distillation_selection import build_subset as build_subset

try:
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from datasets import load_from_disk
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )
except ImportError:
    # Heavy ML stack absent (e.g. the base CI test job): keep the module
    # importable so CLI argument validation still runs without torch. The
    # dataset and training functions that use the stack fail naturally if
    # invoked without it, but bad-config runs are rejected before that point.
    pass

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path(__file__).parent / "data"


@dataclass(frozen=True)
class TrainingRunConfig:
    """The settings of one distillation run, as parsed from the command line."""

    teacher: str
    student: str
    output_dir: Path
    lr: float
    epochs: int
    batch_size: int
    max_length: int
    temperature: float
    alpha: float
    summ_target: int
    general_target: int
    seed: int
    eval_limit: int
    num_workers: int
    device: str
    data_dir: Path = DEFAULT_DATA_DIR
    checkpoint_receipt: Path | None = None


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for a distillation run."""
    parser = argparse.ArgumentParser(description="Knowledge distillation")
    parser.add_argument("--teacher", type=str, required=True, help="Teacher model path")
    parser.add_argument(
        "--student",
        type=str,
        default="microsoft/MiniLM-L6-H384-uncased",
        help="Student base model",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("DIRECTOR_DATA_DIR", DEFAULT_DATA_DIR)),
        help="Saved dataset directory (defaults to DIRECTOR_DATA_DIR or training/data)",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--summ-target", type=int, default=15000)
    parser.add_argument("--general-target", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--eval-limit", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/output/distilled-lite-scorer"),
    )
    parser.add_argument(
        "--checkpoint-receipt",
        type=Path,
        help="Write a completion receipt for this launcher's run directory",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingRunConfig:
    """Build the run configuration from parsed arguments."""
    return TrainingRunConfig(
        teacher=args.teacher,
        student=args.student,
        output_dir=args.output_dir,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        temperature=args.temperature,
        alpha=args.alpha,
        summ_target=args.summ_target,
        general_target=args.general_target,
        seed=args.seed,
        eval_limit=args.eval_limit,
        num_workers=args.num_workers,
        device=args.device,
        data_dir=args.data_dir,
        checkpoint_receipt=args.checkpoint_receipt,
    )


def validate_training_run_config(config: TrainingRunConfig) -> list[str]:
    """Return every problem with the configuration, empty when it is valid."""
    errors: list[str] = []
    if config.epochs <= 0:
        errors.append("epochs must be positive")
    if config.batch_size <= 0:
        errors.append("batch_size must be positive")
    if config.max_length <= 0:
        errors.append("max_length must be positive")
    if not 0.0 < config.temperature < math.inf:
        errors.append("temperature must be finite and positive")
    if not 0.0 < config.alpha <= 1.0:
        errors.append("alpha must be in (0, 1]")
    if not 0.0 < config.lr < math.inf:
        errors.append("lr must be finite and positive")
    if config.summ_target <= 0:
        errors.append("summ_target must be positive")
    if config.general_target <= 0:
        errors.append("general_target must be positive")
    if config.seed < 0:
        errors.append("seed must be non-negative")
    if config.eval_limit <= 0:
        errors.append("eval_limit must be positive")
    if config.num_workers < 0:
        errors.append("num_workers must be non-negative")
    if config.device not in {"auto", "cpu", "cuda"}:
        errors.append("device must be one of auto, cpu, or cuda")
    return errors


def _cuda_runtime_probe() -> bool:
    try:
        tensor = torch.ones(1, device="cuda")
        _ = float(tensor.cpu()[0])
    except Exception:
        return False
    return True


def resolve_training_device(
    preference: str,
    *,
    cuda_available: Callable[[], bool] | None = None,
    cuda_probe: Callable[[], bool] = _cuda_runtime_probe,
) -> tuple[torch.device, str | None]:
    # Resolved at call time (not as a default) so importing this module and
    # validating the run config does not require torch to be installed.
    """Return the torch device the run should train on."""
    if cuda_available is None:
        cuda_available = torch.cuda.is_available
    if preference == "cpu":
        return torch.device("cpu"), None
    if preference == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA requested but is not available")
        if not cuda_probe():
            raise RuntimeError("CUDA requested but failed the runtime probe")
        return torch.device("cuda"), None
    if preference == "auto":
        if not cuda_available():
            return torch.device("cpu"), None
        if cuda_probe():
            return torch.device("cuda"), None
        return torch.device(
            "cpu"
        ), "CUDA was visible but failed the runtime probe; using CPU"
    raise RuntimeError("device must be one of auto, cpu, or cuda")


def set_reproducible_seeds(seed: int) -> torch.Generator:
    """Seed every random source and return the data-loader generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


class DistillationDataset:
    """Dataset that returns tokenised pairs for both teacher and student.

    It is a map-style dataset by protocol: ``DataLoader`` needs only
    ``__len__`` and ``__getitem__``. It does not subclass torch's ``Dataset``,
    because torch is an optional import here, and without it that base would be
    ``Any`` under strict typing.
    """

    def __init__(
        self,
        hf_dataset: Any,
        teacher_tok: Any,
        student_tok: Any,
        max_length: int = 384,
    ) -> None:
        self.data = hf_dataset
        self.teacher_tok = teacher_tok
        self.student_tok = student_tok
        self.max_length = max_length

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Tokenise one row independently for the teacher and student.

        Parameters
        ----------
        idx : int
            Position of the premise, hypothesis and label in the source data.

        Returns
        -------
        dict[str, torch.Tensor]
            Unbatched, model-prefixed token inputs and the class label.
            Each tokenizer can supply its own optional segment IDs.
        """
        row = self.data[idx]
        premise = row["premise"]
        hypothesis = row["hypothesis"]
        label = row["label"]

        t_enc = self.teacher_tok(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        s_enc = self.student_tok(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        item: dict[str, torch.Tensor] = {
            "t_input_ids": t_enc["input_ids"].squeeze(0),
            "t_attention_mask": t_enc["attention_mask"].squeeze(0),
            "s_input_ids": s_enc["input_ids"].squeeze(0),
            "s_attention_mask": s_enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }
        for prefix, encoding in (("t", t_enc), ("s", s_enc)):
            if "token_type_ids" in encoding:
                item[f"{prefix}_token_type_ids"] = encoding["token_type_ids"].squeeze(0)
        return item


def _model_inputs(
    batch: dict[str, torch.Tensor], prefix: str, device: torch.device
) -> dict[str, torch.Tensor]:
    """Move one tokenizer's inputs to the device, preserving optional segment IDs."""
    inputs = {
        "input_ids": batch[f"{prefix}_input_ids"].to(device),
        "attention_mask": batch[f"{prefix}_attention_mask"].to(device),
    }
    segment_ids = batch.get(f"{prefix}_token_type_ids")
    if segment_ids is not None:
        inputs["token_type_ids"] = segment_ids.to(device)
    return inputs


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 3.0,
    alpha: float = 0.5,
    *,
    teacher_logit_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine the KL soft loss and hard-label cross-entropy.

    Parameters
    ----------
    student_logits, teacher_logits : torch.Tensor
        Matching batch and classifier dimensions.
    labels : torch.Tensor
        Hard labels in entailment, neutral, contradiction order.
    temperature : float
        Positive softmax temperature for distillation.
    alpha : float
        Weight of the soft loss in (0, 1].
    teacher_logit_order : torch.Tensor or None
        Optional teacher column indices in dataset order on the logits device.

    Returns
    -------
    torch.Tensor
        The scalar mixed loss.

    Raises
    ------
    ValueError
        If the logit shapes differ or a label index is out of range.
    FloatingPointError
        If the logits or mixed loss contain non-finite values.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher logits must have identical shapes, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if labels.numel() and (
        int(labels.min().item()) < 0
        or int(labels.max().item()) >= student_logits.shape[-1]
    ):
        raise ValueError("labels must be within the classifier label range")
    _assert_finite_tensor("student logits", student_logits)
    _assert_finite_tensor("teacher logits", teacher_logits)
    if teacher_logit_order is not None:
        teacher_logits = teacher_logits.index_select(-1, teacher_logit_order)
    soft_teacher = functional.log_softmax(teacher_logits / temperature, dim=-1)
    soft_student = functional.log_softmax(student_logits / temperature, dim=-1)
    kl_loss = functional.kl_div(
        soft_student, soft_teacher.exp(), reduction="batchmean"
    ) * (temperature**2)
    ce_loss = functional.cross_entropy(student_logits, labels)
    loss = alpha * kl_loss + (1.0 - alpha) * ce_loss
    _assert_finite_tensor("distillation loss", loss)
    return loss


def _assert_finite_tensor(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains non-finite values")


def _teacher_label_indices(id2label: Mapping[int, str]) -> tuple[int, ...]:
    """Resolve the checkpoint's teacher columns in dataset class order."""
    labels = tuple(str(id2label.get(index, "")).casefold() for index in range(3))
    if labels == ("label_0", "label_1", "label_2"):
        return (0, 1, 2)
    if set(labels) != set(NLI_LABEL_ORDER):
        raise ValueError(
            "teacher class labels must identify entailment, neutral and contradiction"
        )
    return tuple(labels.index(label) for label in NLI_LABEL_ORDER)


def load_teacher_model(model_path: str) -> Any:
    """Load the teacher in float32 so soft-label generation stays finite on GPU."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        dtype=torch.float32,
    )


def load_student_model(model_path: str) -> Any:
    """Load the trainable student classifier with the repository label contract."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
    )


def _module_dtype(model: torch.nn.Module) -> torch.dtype | None:
    """Read the first parameter's dtype if the model has parameters."""
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return None


def _classification_metrics(labels: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    accuracy = float((preds == labels).mean()) if len(labels) else 0.0
    recalls: list[float] = []
    f1_scores: list[float] = []
    for label in (0, 1, 2):
        true_positive = int(((preds == label) & (labels == label)).sum())
        false_positive = int(((preds == label) & (labels != label)).sum())
        false_negative = int(((preds != label) & (labels == label)).sum())
        support = true_positive + false_negative
        recall = true_positive / support if support else 0.0
        precision_denominator = true_positive + false_positive
        precision = (
            true_positive / precision_denominator if precision_denominator else 0.0
        )
        denominator = precision + recall
        recalls.append(recall)
        f1_scores.append(
            (2.0 * precision * recall / denominator) if denominator else 0.0
        )
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)),
        "f1": float(np.mean(f1_scores)),
        "f1_entailment": f1_scores[0],
        "f1_neutral": f1_scores[1],
        "f1_contradiction": f1_scores[2],
    }


def evaluate(
    student: Any, dataloader: DataLoader[dict[str, torch.Tensor]], device: torch.device
) -> dict[str, float]:
    """Score the student's held-out three-class NLI predictions.

    Parameters
    ----------
    student : torch.nn.Module
        Trained classifier that returns a logit per NLI class.
    dataloader : torch.utils.data.DataLoader
        Batches with student-prefixed model inputs and reference labels.
    device : torch.device
        Device on which the student model resides.

    Returns
    -------
    dict[str, float]
        Accuracy, balanced accuracy, macro F1 and F1 for each class.

    Raises
    ------
    FloatingPointError
        If a checkpoint evaluation produces non-finite logits.
    """
    student.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["label"]
            out = student(**_model_inputs(batch, "s", device))
            _assert_finite_tensor("checkpoint evaluation logits", out.logits)
            preds = out.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    return _classification_metrics(np.array(all_labels), np.array(all_preds))


def write_training_run_manifest(
    config: TrainingRunConfig,
    *,
    train_rows: int,
    eval_rows: int,
    device: str,
    teacher_params: int,
    student_params: int,
    checkpoint_selection: CheckpointSelection | None = None,
    training_rows_sha256: str | None = None,
    destination: Path | None = None,
) -> None:
    """Write the run's manifest beside its outputs.

    The optional digests bind the sampled training and checkpoint rows in
    dataset order. They accompany the counts and checkpoint indices. The
    optional destination stages these bytes without changing the recorded
    output path.
    """
    payload = {
        "schema_version": "1.0.0",
        "run_id": "lite-scorer-v2-training",
        "public_score_claim": False,
        "claim_boundary": (
            "Training run metadata only; public score claims require held-out evaluation "
            "and recorded evidence."
        ),
        **{
            key: value.as_posix() if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "device_preference": config.device,
        "resolved_device": device,
        "teacher_params": teacher_params,
        "student_params": student_params,
        "compression_ratio": teacher_params / student_params,
    }
    if checkpoint_selection is not None:
        payload["checkpoint_selection"] = asdict(checkpoint_selection)
    if training_rows_sha256 is not None:
        payload["training_rows_sha256"] = training_rows_sha256
    output = config.output_dir if destination is None else destination
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_run_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """Run distillation from the command line; return the exit code."""
    config = config_from_args(build_parser().parse_args(argv))
    errors = validate_training_run_config(config)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    with ExitStack() as cleanup:
        return _train(config, cleanup)


def _train(config: TrainingRunConfig, cleanup: ExitStack) -> int:
    """Fit a student and publish its complete selected checkpoint after success."""
    generator = set_reproducible_seeds(config.seed)

    try:
        device, device_warning = resolve_training_device(config.device)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if device_warning is not None:
        logger.warning("%s", device_warning)
    logger.info("Device: %s", device)

    full_dataset = load_from_disk(str(config.data_dir))
    try:
        train_sub = build_subset(
            full_dataset["train"],
            summ_target=config.summ_target,
            general_target=config.general_target,
            seed=config.seed,
        )
        eval_sub, selection = select_checkpoint_rows(
            train_sub, full_dataset["eval"], config.eval_limit
        )
        train_digest = selected_rows_sha256(train_sub)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    logger.info("Train: %d, Eval: %d", len(train_sub), len(eval_sub))

    logger.info("Loading teacher: %s", config.teacher)
    teacher_tok = AutoTokenizer.from_pretrained(config.teacher, use_fast=False)
    teacher = load_teacher_model(config.teacher)
    try:
        teacher_indices = _teacher_label_indices(teacher.config.id2label)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    teacher_logit_order = (
        None
        if teacher_indices == (0, 1, 2)
        else torch.tensor(teacher_indices, device=device)
    )
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    teacher_dtype = _module_dtype(teacher)
    if teacher_dtype is not None:
        logger.info("Teacher dtype: %s", teacher_dtype)

    logger.info("Loading student: %s", config.student)
    student_tok = AutoTokenizer.from_pretrained(config.student)
    student = load_student_model(config.student)
    student.to(device)

    teacher_params = sum(param.numel() for param in teacher.parameters())
    student_params = sum(param.numel() for param in student.parameters())
    logger.info(
        "Teacher: %s params, Student: %s params (%.1fx compression)",
        f"{teacher_params:,}",
        f"{student_params:,}",
        teacher_params / student_params,
    )
    try:
        checkpoint = cleanup.enter_context(stage_checkpoint(config.output_dir))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    output_dir = checkpoint.path
    write_training_run_manifest(
        config,
        train_rows=len(train_sub),
        eval_rows=len(eval_sub),
        device=str(device),
        teacher_params=teacher_params,
        student_params=student_params,
        checkpoint_selection=selection,
        training_rows_sha256=train_digest,
        destination=output_dir,
    )

    train_ds = DistillationDataset(
        train_sub, teacher_tok, student_tok, config.max_length
    )
    eval_ds = DistillationDataset(eval_sub, teacher_tok, student_tok, config.max_length)
    loader_context = (
        "spawn" if device.type == "cpu" and config.num_workers > 0 else None
    )
    # DataLoader accepts map-style datasets by protocol at runtime. Its type
    # annotation only accepts the nominal PyTorch Dataset.
    train_dl = DataLoader(
        cast("Dataset[dict[str, torch.Tensor]]", train_ds),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        multiprocessing_context=loader_context,
        generator=generator,
    )
    eval_dl = DataLoader(
        cast("Dataset[dict[str, torch.Tensor]]", eval_ds),
        batch_size=config.batch_size * 2,
        num_workers=config.num_workers,
        multiprocessing_context=loader_context,
    )

    optimiser = torch.optim.AdamW(student.parameters(), lr=config.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser,
        T_max=config.epochs * len(train_dl),
    )

    best_ba = float("-inf")
    final_metrics: dict[str, Any] = {}
    for epoch in range(config.epochs):
        student.train()
        total_loss = 0.0
        for step, batch in enumerate(train_dl):
            labels = batch["label"].to(device)

            with torch.no_grad():
                teacher_out = teacher(**_model_inputs(batch, "t", device))

            student_out = student(**_model_inputs(batch, "s", device))
            loss = distillation_loss(
                student_out.logits,
                teacher_out.logits,
                labels,
                config.temperature,
                config.alpha,
                teacher_logit_order=teacher_logit_order,
            )

            optimiser.zero_grad()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimiser.step()
            scheduler.step()

            total_loss += loss.item()
            if (step + 1) % 50 == 0:
                logger.info(
                    "Epoch %d step %d/%d loss=%.4f lr=%.2e",
                    epoch + 1,
                    step + 1,
                    len(train_dl),
                    total_loss / (step + 1),
                    scheduler.get_last_lr()[0],
                )

        try:
            metrics = evaluate(student, eval_dl, device)
        except FloatingPointError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        logger.info(
            "Epoch %d: BA=%.4f F1=%.4f (ent=%.4f neu=%.4f con=%.4f)",
            epoch + 1,
            metrics["balanced_accuracy"],
            metrics["f1"],
            metrics["f1_entailment"],
            metrics["f1_neutral"],
            metrics["f1_contradiction"],
        )

        if metrics["balanced_accuracy"] > best_ba:
            student.save_pretrained(str(output_dir))
            student_tok.save_pretrained(str(output_dir))
            best_ba = metrics["balanced_accuracy"]
            final_metrics = {**metrics, "selected_epoch": epoch + 1}
            logger.info("New best BA=%.4f - saved", best_ba)

    final_metrics["config"] = {
        "teacher": config.teacher,
        "student": config.student,
        "lr": config.lr,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "max_length": config.max_length,
        "temperature": config.temperature,
        "alpha": config.alpha,
        "seed": config.seed,
        "eval_limit": config.eval_limit,
        "num_workers": config.num_workers,
        "device_preference": config.device,
        "teacher_params": teacher_params,
        "student_params": student_params,
        "compression_ratio": teacher_params / student_params,
        "device": str(device),
    }
    (output_dir / "final_metrics.json").write_text(
        json.dumps(final_metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        previous = checkpoint.publish(config.checkpoint_receipt)
    except (OSError, ValueError) as exc:
        print(f"cannot publish training checkpoint: {exc}", file=sys.stderr)
        return 1
    if previous is not None:
        logger.info("Previous checkpoint retained in %s", previous)
    logger.info(
        "Saved epoch %d: BA=%.4f, checkpoint and metrics in %s",
        final_metrics["selected_epoch"],
        final_metrics["balanced_accuracy"],
        config.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
