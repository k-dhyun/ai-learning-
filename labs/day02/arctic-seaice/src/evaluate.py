"""Evaluate ConvLSTM and persistence baseline on the 2026 holdout."""
from __future__ import annotations

import argparse
import json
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


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/convlstm_best.pt")
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    config_path = config_path if config_path.is_absolute() else ROOT / config_path
    checkpoint_path = checkpoint_path if checkpoint_path.is_absolute() else ROOT / checkpoint_path
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}. Run src/train.py first.")
    data = read_dataset(ROOT / cfg["dataset"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    dates, inputs, target, valid, _, _ = prepare_arrays(
        data, sst_mean=float(checkpoint["sst_mean"]), sst_std=float(checkpoint["sst_std"]))
    seq_len = int(checkpoint["sequence_length"])
    start = cfg["holdout_start"]
    end = str(dates[-1])
    indices = target_indices(dates, start, end, seq_len)
    if not indices.size:
        raise ValueError(f"No evaluation samples in holdout {start}..{end}")

    y = target[indices]
    masks = valid[indices]
    persistence = np.nan_to_num(target[indices - 1], nan=0.0)
    persistence_metrics = compute_metrics(persistence, y, masks, data["lat"], data["lon"])

    model = ConvLSTMForecaster(hidden_channels=int(checkpoint["hidden_channels"]))
    model.load_state_dict(checkpoint["model"])
    requested_device = args.device
    device = torch.device("cuda" if requested_device == "auto" and torch.cuda.is_available()
                          else "cpu" if requested_device == "auto" else requested_device)
    model = model.to(device).eval()
    loader = DataLoader(DailyWindowDataset(inputs, target, valid, indices, seq_len),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    predictions = []
    for x, _, _ in loader:
        predictions.append(model(x.to(device)).cpu().numpy())
    convlstm = np.clip(np.concatenate(predictions), 0.0, 1.0)
    convlstm_metrics = compute_metrics(convlstm, y, masks, data["lat"], data["lon"])

    output_dir = ROOT / cfg["output_dir"]
    metrics_path = output_dir / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    existing["holdout_period"] = [str(dates[indices[0]]), str(dates[indices[-1]])]
    existing["holdout_samples"] = int(indices.size)
    existing["holdout_metrics"] = {
        "persistence": persistence_metrics,
        "convlstm": convlstm_metrics,
        "device": str(device),
        "edge_threshold_fraction": 0.15,
    }
    write_json(metrics_path, existing)
    print(f"Holdout: {dates[indices[0]]} .. {dates[indices[-1]]} ({len(indices)} days)")
    for name, metrics in (("Persistence", persistence_metrics), ("ConvLSTM", convlstm_metrics)):
        print(f"{name}: MAE={metrics['mae_percentage_points']:.3f} pp; "
              f"RMSE={metrics['rmse_percentage_points']:.3f} pp; "
              f"mean_daily_IIEE={metrics['mean_daily_iiee_km2']:.1f} km2")
    print(f"Saved holdout metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
