"""Build a self-contained HTML dashboard from a metrics.json file."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.convlstm import ConvLSTMForecaster  # noqa: E402
from training_utils import DailyWindowDataset  # noqa: E402


def build_animation(metrics: dict) -> dict:
    dataset_path = ROOT / "data" / "processed" / "arctic_oisst.npz"
    checkpoint_path = ROOT / metrics["best_checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    with np.load(dataset_path, allow_pickle=False) as archive:
        dates = archive["dates"].astype("datetime64[D]")
        sst = archive["sst"].astype(np.float32)
        sic = archive["sic"].astype(np.float32)
        lat, lon = archive["lat"].copy(), archive["lon"].copy()
    sst = np.nan_to_num((sst - float(checkpoint["sst_mean"])) / float(checkpoint["sst_std"]),
                        nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.isfinite(sic)
    safe_sic = np.nan_to_num(sic, nan=0.0, posinf=0.0, neginf=0.0)
    inputs = np.stack((sst, safe_sic), axis=1).astype(np.float32, copy=False)
    seq_len = int(checkpoint["sequence_length"])
    indices = np.flatnonzero((dates >= np.datetime64(metrics["holdout_period"][0], "D"))
                             & (np.arange(len(dates)) >= seq_len))
    if not len(indices):
        raise ValueError("No holdout samples available for animation")
    ds = DailyWindowDataset(inputs, safe_sic, valid, indices, seq_len)
    model = ConvLSTMForecaster(hidden_channels=int(checkpoint["hidden_channels"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    predictions = []
    with torch.inference_mode():
        for x, _, _ in DataLoader(ds, batch_size=8, shuffle=False, num_workers=0):
            predictions.append(model(x).numpy())
    prediction = np.clip(np.concatenate(predictions), 0.0, 1.0)
    observed = sic[indices]
    valid_frames = valid[indices]
    quantized = np.stack((
        np.where(valid_frames, np.rint(np.clip(observed, 0, 1) * 100), 255),
        np.where(valid_frames, np.rint(prediction * 100), 255),
    ), axis=1).astype(np.uint8)
    lat_step = abs(float(np.diff(lat).mean())) if len(lat) > 1 else 1.0
    lon_step = abs(float(np.diff(lon).mean())) if len(lon) > 1 else 1.0
    return {
        "frame_count": int(len(indices)),
        "height": int(quantized.shape[2]),
        "width": int(quantized.shape[3]),
        "dates": [str(value) for value in dates[indices]],
        "lat0": float(lat[0]), "lat_step": lat_step,
        "lon0": float(lon[0]), "lon_step": lon_step,
        "data": base64.b64encode(zlib.compress(quantized.tobytes(), level=9)).decode("ascii"),
    }


def build(metrics_path: Path, output_path: Path) -> Path:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    animation = build_animation(metrics)
    payload = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    animation_payload = json.dumps(animation, ensure_ascii=False, separators=(",", ":"))
    animation_payload = animation_payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (Path(__file__).with_name("dashboard_template.html")).read_text(encoding="utf-8")
    html = template.replace("__METRICS_JSON__", payload).replace("__ANIMATION_JSON__", animation_payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "experiments" / "convlstm_2022_2025" / "metrics.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("dashboard.html"))
    args = parser.parse_args()
    metrics_path = args.metrics if args.metrics.is_absolute() else ROOT / args.metrics
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    if not metrics_path.is_file():
        parser.error(f"Metrics file not found: {metrics_path}")
    print(build(metrics_path, output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
