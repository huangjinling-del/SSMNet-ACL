from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader

from ssmnet.data import TransformSubset
from ssmnet.engine import evaluate, fit
from ssmnet.factory import build_dataset, build_model, build_transform
from ssmnet.utils import load_yaml, save_json, set_deterministic


def main() -> None:
    parser = argparse.ArgumentParser(description="Five-fold kneeMRI cross-validation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/kneemri_cv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_yaml(args.config)
    training = config["training"]
    base_seed = int(training.get("seed", 42))
    folds = int(training.get("folds", 5))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    base_dataset = build_dataset(config, split=None, training=False)
    labels = np.asarray(base_dataset.labels, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=base_seed)
    train_transform = build_transform(config, training=True)
    eval_transform = build_transform(config, training=False)
    fold_metrics = []
    all_predictions = []

    for fold_index, (development_indices, test_indices) in enumerate(
        splitter.split(np.zeros(len(labels)), labels), start=1
    ):
        seed = base_seed + fold_index - 1
        set_deterministic(seed)
        train_indices, validation_indices = train_test_split(
            development_indices,
            test_size=float(training.get("internal_validation_fraction", 0.10)),
            random_state=seed,
            stratify=labels[development_indices],
        )
        save_json(
            {
                "fold": fold_index,
                "seed": seed,
                "train_indices": train_indices.tolist(),
                "validation_indices": validation_indices.tolist(),
                "test_indices": test_indices.tolist(),
            },
            output / f"fold_{fold_index}" / "partition.json",
        )
        train_dataset = TransformSubset(base_dataset, train_indices, train_transform)
        validation_dataset = TransformSubset(base_dataset, validation_indices, eval_transform)
        test_dataset = TransformSubset(base_dataset, test_indices, eval_transform)

        batch_size = int(training.get("batch_size", 8))
        workers = int(training.get("num_workers", 4))
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
            drop_last=True,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        )

        model = build_model(config).to(device)
        positive = int(labels[train_indices].sum())
        negative = int(len(train_indices) - positive)
        pos_weight_value = negative / positive
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_value], device=device)
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(training.get("learning_rate", 1e-5)),
            betas=tuple(training.get("betas", [0.9, 0.999])),
            eps=float(training.get("epsilon", 1e-8)),
            weight_decay=float(training.get("weight_decay", 1e-4)),
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(training.get("lr_step_size", 10)),
            gamma=float(training.get("lr_gamma", 0.95)),
        )
        fold_dir = output / f"fold_{fold_index}"
        checkpoint_path = fold_dir / "best_model.pt"
        fit(
            model,
            train_loader,
            validation_loader,
            optimizer,
            scheduler,
            criterion,
            device,
            checkpoint_path,
            max_epochs=int(training.get("max_epochs", 100)),
            patience=int(training.get("patience", 15)),
            gradient_clip_norm=float(training.get("gradient_clip_norm", 5.0)),
            threshold=float(training.get("threshold", 0.5)),
        )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        metrics, rows = evaluate(
            model,
            test_loader,
            criterion,
            device,
            threshold=float(training.get("threshold", 0.5)),
        )
        metrics.update({"fold": fold_index, "seed": seed, "pos_weight": pos_weight_value})
        fold_metrics.append(metrics)
        for row in rows:
            row["fold"] = fold_index
            all_predictions.append(row)
        save_json(metrics, fold_dir / "test_metrics.json")

    metric_names = ["auc", "accuracy", "sensitivity", "specificity"]
    summary = {}
    for metric in metric_names:
        values = np.asarray([row[metric] for row in fold_metrics], dtype=float)
        summary[metric] = {
            "mean": float(np.nanmean(values)),
            "sample_sd": float(np.nanstd(values, ddof=1)),
            "values": values.tolist(),
        }
    save_json({"folds": fold_metrics, "summary": summary}, output / "cv_summary.json")

    if all_predictions:
        with (output / "out_of_fold_predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=all_predictions[0].keys())
            writer.writeheader()
            writer.writerows(all_predictions)
    print(summary)


if __name__ == "__main__":
    main()
