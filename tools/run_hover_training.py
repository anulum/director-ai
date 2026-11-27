# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — run_hover_training
#!/usr/bin/env python3
"""Fine-tune FactCG-DeBERTa-v3-Large on HoVer for multi-hop fact verification.

HoVer (Jiang et al. 2020): ~26K claims requiring multi-hop reasoning over
Wikipedia. Labels: SUPPORTED / NOT_SUPPORTED.

Usage:
    python run_hover_training.py [--resume]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping

import numpy as np
import torch
from datasets import Dataset, load_dataset
from sklearn.metrics import balanced_accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    EvalPrediction,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "yaxili96/FactCG-DeBERTa-v3-Large"
OUTPUT_DIR = "/home/director-ai/models/factcg-hover"
TEMPLATE = (
    "{text_a}\n\nChoose your answer: based on the paragraph above "
    'can we conclude that "{text_b}"?\n\nOPTIONS:\n- Yes\n- No\n'
    "I think the answer is "
)


def load_hover() -> tuple[Dataset, Dataset, Dataset]:
    """Load HoVer's claims with binary labels, split three ways."""
    ds = load_dataset("hover_nlp/hover")

    def convert(example: Mapping[str, object]) -> dict[str, str | int]:
        """Turn one HoVer claim into a prompt and a binary label."""
        claim = example.get("claim", "")
        # HoVer has supporting_facts as list of [title, sent_id] pairs
        # Use claim only for fine-tuning signal (evidence retrieval is separate)
        label = 1 if example.get("label", "") == "SUPPORTED" else 0
        text = TEMPLATE.format(text_a="", text_b=claim)
        return {"text": text, "label": label}

    if "train" in ds:
        train = ds["train"].map(convert, remove_columns=ds["train"].column_names)
    else:
        full = ds[list(ds.keys())[0]]
        split = full.train_test_split(test_size=0.2, seed=42)
        train = split["train"].map(convert, remove_columns=split["train"].column_names)
        rest = split["test"].train_test_split(test_size=0.5, seed=42)
        val = rest["train"].map(convert, remove_columns=rest["train"].column_names)
        test = rest["test"].map(convert, remove_columns=rest["test"].column_names)
        print(f"HoVer loaded: train={len(train)}, val={len(val)}, test={len(test)}")
        return train, val, test

    if "validation" in ds:
        val_split = ds["validation"].train_test_split(test_size=0.5, seed=42)
        val = val_split["train"].map(
            convert,
            remove_columns=val_split["train"].column_names,
        )
        test = val_split["test"].map(
            convert,
            remove_columns=val_split["test"].column_names,
        )
    else:
        split = train.train_test_split(test_size=0.1, seed=42)
        train = split["train"]
        rest = split["test"].train_test_split(test_size=0.5, seed=42)
        val = rest["train"]
        test = rest["test"]

    print(f"HoVer loaded: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def tokenize_fn(
    tokenizer: PreTrainedTokenizerBase, max_length: int = 512
) -> Callable[[Mapping[str, list[str]]], BatchEncoding]:
    """Return a batched tokenizer of the ``text`` column."""

    def _tok(batch: Mapping[str, list[str]]) -> BatchEncoding:
        """Tokenize one batch of prompts."""
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    return _tok


def compute_metrics(pred: EvalPrediction) -> dict[str, float]:
    """Return the accuracy and balanced accuracy of an evaluation."""
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
    }


def main() -> None:
    """Fine-tune the base model on HoVer and record its test result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    print("=== HoVer Fine-Tuning ===")
    print(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)

    train_ds, val_ds, test_ds = load_hover()
    tok_fn = tokenize_fn(tokenizer)
    train_ds = train_ds.map(tok_fn, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tok_fn, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tok_fn, batched=True, remove_columns=["text"])

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="balanced_accuracy",
        greater_is_better=True,
        fp16=True,
        dataloader_num_workers=2,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    start = time.time()
    trainer.train(resume_from_checkpoint=True) if args.resume else trainer.train()
    elapsed = time.time() - start

    test_result = trainer.evaluate(test_ds)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    result = {
        "dataset": "hover",
        "base_model": BASE_MODEL,
        "test_balanced_accuracy": test_result["eval_balanced_accuracy"],
        "test_accuracy": test_result["eval_accuracy"],
        "training_time_minutes": round(elapsed / 60, 1),
        "epochs": 5,
        "status": "COMPLETE",
    }
    with open(os.path.join(OUTPUT_DIR, "training_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nCOMPLETE — bal_acc={result['test_balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
