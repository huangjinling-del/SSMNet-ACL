from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ssmnet.engine import evaluate
from ssmnet.factory import build_dataset, build_model
from ssmnet.utils import load_yaml, save_json, set_deterministic


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SSMNet checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--output", default="outputs/evaluation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_yaml(args.config)
    training = config["training"]
    set_deterministic(int(training.get("seed", 42)))
    device = torch.device(args.device)
    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    dataset = build_dataset(config, args.split, training=False)
    loader = DataLoader(
        dataset,
        batch_size=int(training.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(training.get("num_workers", 4)),
        pin_memory=True,
    )
    positive = sum(dataset.labels)
    negative = len(dataset) - positive
    pos_weight = max(negative / max(positive, 1), 1e-8)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    metrics, rows = evaluate(
        model,
        loader,
        criterion,
        device,
        threshold=float(training.get("threshold", 0.5)),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(metrics, output / "metrics.json")
    if rows:
        with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(metrics)


if __name__ == "__main__":
    main()
