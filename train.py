from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ssmnet.engine import evaluate, fit
from ssmnet.factory import build_dataset, build_model
from ssmnet.utils import load_yaml, save_json, set_deterministic


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SSMNet on an MRNet-style split")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/mrnet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_yaml(args.config)
    training = config["training"]
    seed = int(training.get("seed", 42))
    set_deterministic(seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    train_split = config.get("splits", {}).get("train", "train")
    validation_split = config.get("splits", {}).get("validation", "valid")
    test_split = config.get("splits", {}).get("test")
    train_dataset = build_dataset(config, train_split, training=True)
    validation_dataset = build_dataset(config, validation_split, training=False)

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

    device = torch.device(args.device)
    model = build_model(config).to(device)
    positive = sum(train_dataset.labels)
    negative = len(train_dataset) - positive
    if positive == 0:
        raise ValueError("Training set contains no positive cases")
    pos_weight = torch.tensor([negative / positive], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
    checkpoint_path = output / "best_model.pt"
    summary = fit(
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
    save_json({"pos_weight": negative / positive, **summary}, output / "training_summary.json")

    if test_split:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        test_dataset = build_dataset(config, test_split, training=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        )
        metrics, rows = evaluate(
            model,
            test_loader,
            criterion,
            device,
            threshold=float(training.get("threshold", 0.5)),
        )
        save_json(metrics, output / "test_metrics.json")
        with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(metrics)


if __name__ == "__main__":
    main()
