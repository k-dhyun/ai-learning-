"""Train a one-day-ahead Arctic SIC ConvLSTM on 2022-2025 data."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.convlstm import ConvLSTMForecaster  # noqa: E402
from training_utils import (DailyWindowDataset, compute_metrics, prepare_arrays,
                            read_dataset, target_indices, write_json)  # noqa: E402


def masked_mse(prediction, target, valid):
    mask = valid.to(dtype=prediction.dtype)
    return ((prediction - target).square() * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def score_model(model, loader, device, lat, lon):
    model.eval()
    predictions, targets, masks = [], [], []
    for x, y, valid in loader:
        predictions.append(model(x.to(device)).cpu().numpy())
        targets.append(y.numpy())
        masks.append(valid.numpy())
    return compute_metrics(np.concatenate(predictions), np.concatenate(targets),
                           np.concatenate(masks), lat, lon)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cuda, or cpu")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    dataset_path = ROOT / cfg["dataset"]
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Processed dataset missing: {dataset_path}. Run build_dataset.py first.")
    data = read_dataset(dataset_path)
    dates, inputs, target, valid, sst_mean, sst_std = prepare_arrays(
        data, np.datetime64(cfg["train_end"], "D"))
    seq_len = int(cfg["sequence_length"])
    train_idx = target_indices(dates, cfg["train_start"], cfg["train_end"], seq_len)
    val_idx = target_indices(dates, cfg["validation_start"], cfg["validation_end"], seq_len)
    if not train_idx.size or not val_idx.size:
        raise ValueError("Empty train or validation split; check data dates and train.json")

    train_ds = DailyWindowDataset(inputs, target, valid, train_idx, seq_len)
    val_ds = DailyWindowDataset(inputs, target, valid, val_idx, seq_len)
    batch_size = int(cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    requested_device = args.device or cfg.get("device", "auto")
    device = torch.device("cuda" if requested_device == "auto" and torch.cuda.is_available()
                          else "cpu" if requested_device == "auto" else requested_device)
    model = ConvLSTMForecaster(hidden_channels=int(cfg["hidden_channels"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]),
                                  weight_decay=float(cfg["weight_decay"]))
    epochs = args.epochs or int(cfg["epochs"])
    best_val = float("inf")
    history = []
    checkpoint_path = ROOT / cfg["checkpoint"]

    print(f"Device: {device}; train windows: {len(train_ds)}; validation windows: {len(val_ds)}")
    print(f"Grid: {inputs.shape[-2]}x{inputs.shape[-1]}; sequence: {seq_len} days")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, batches = 0.0, 0
        for x, y, mask in train_loader:
            x, y, mask = x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_mse(model(x), y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach())
            batches += 1

        val_metrics = score_model(model, val_loader, device, data["lat"], data["lon"])
        val_rmse = val_metrics["rmse_percentage_points"]
        row = {"epoch": epoch, "train_mse": running_loss / max(1, batches),
               "validation": val_metrics}
        history.append(row)
        print(f"Epoch {epoch}/{epochs}: train_mse={row['train_mse']:.6f}; "
              f"val_MAE={val_metrics['mae_percentage_points']:.3f} pp; "
              f"val_RMSE={val_rmse:.3f} pp; "
              f"mean_daily_IIEE={val_metrics['mean_daily_iiee_km2']:.1f} km2")
        if val_rmse < best_val:
            best_val = val_rmse
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "model_name": "convlstm",
                "hidden_channels": int(cfg["hidden_channels"]),
                "sequence_length": seq_len,
                "sst_mean": sst_mean,
                "sst_std": sst_std,
                "grid_lat": data["lat"],
                "grid_lon": data["lon"],
                "config": cfg,
            }, checkpoint_path)

    result_path = ROOT / cfg["output_dir"] / "metrics.json"
    write_json(result_path, {
        "model": "ConvLSTM",
        "target": "NOAA OISST icec (fraction 0-1)",
        "train_period": [cfg["train_start"], cfg["train_end"]],
        "validation_period": [cfg["validation_start"], cfg["validation_end"]],
        "sequence_length_days": seq_len,
        "spatial_stride": int(data["stride"]),
        "sst_normalization": {"mean_c": sst_mean, "std_c": sst_std},
        "device": str(device),
        "history": history,
        "best_checkpoint": str(checkpoint_path.relative_to(ROOT)),
    })
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved training metrics: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
