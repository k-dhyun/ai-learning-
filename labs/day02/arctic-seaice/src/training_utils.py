"""Shared loading, windowing, and metric helpers for train/evaluate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_dataset(path: Path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def prepare_arrays(data: dict, train_end: np.datetime64 | None = None,
                   sst_mean: float | None = None, sst_std: float | None = None):
    dates = data["dates"].astype("datetime64[D]")
    sst = data["sst"].astype(np.float32)
    sic = data["sic"].astype(np.float32)
    if sst_mean is None or sst_std is None:
        if train_end is None:
            raise ValueError("train_end or explicit SST normalization statistics are required")
        training_frames = dates <= train_end
        finite_train_sst = sst[training_frames, :, :][np.isfinite(sst[training_frames, :, :])]
        if not finite_train_sst.size:
            raise ValueError("No finite SST values in the configured training dates")
        sst_mean = float(finite_train_sst.mean())
        sst_std = float(finite_train_sst.std()) or 1.0
    sst = (sst - sst_mean) / sst_std
    sst = np.nan_to_num(sst, nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.isfinite(sic)
    sic = np.nan_to_num(sic, nan=0.0, posinf=0.0, neginf=0.0)
    inputs = np.stack((sst, sic), axis=1).astype(np.float32, copy=False)
    return dates, inputs, sic, valid, sst_mean, sst_std


class DailyWindowDataset(Dataset):
    def __init__(self, inputs, target, valid, indices, sequence_length):
        self.inputs = inputs
        self.target = target
        self.valid = valid
        self.indices = indices
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        target_index = int(self.indices[item])
        start = target_index - self.sequence_length
        return (
            torch.from_numpy(self.inputs[start:target_index]),
            torch.from_numpy(self.target[target_index]),
            torch.from_numpy(self.valid[target_index]),
        )


def target_indices(dates, start, end, sequence_length):
    start = np.datetime64(start, "D")
    end = np.datetime64(end, "D")
    return np.asarray([
        i for i in range(sequence_length, len(dates))
        if start <= dates[i] <= end and dates[i] - dates[i - 1] == np.timedelta64(1, "D")
    ], dtype=np.int64)


def compute_metrics(prediction, target, valid, lat, lon):
    valid = valid.astype(bool) & np.isfinite(prediction) & np.isfinite(target)
    diff = prediction[valid] - target[valid]
    if diff.size == 0:
        raise ValueError("No valid SIC pixels to score")
    # Grid-cell area for the (possibly downsampled) regular latitude/longitude grid.
    dlat = abs(float(np.diff(lat).mean())) if len(lat) > 1 else 1.0
    dlon = abs(float(np.diff(lon).mean())) if len(lon) > 1 else 1.0
    area = (6_371_000.0 ** 2 * np.deg2rad(dlat) * np.deg2rad(dlon)
            * np.cos(np.deg2rad(lat))[:, None])
    observed_edge = target >= 0.15
    predicted_edge = prediction >= 0.15
    mismatch = (observed_edge != predicted_edge) & valid
    n_maps = prediction.shape[0] if prediction.ndim == 3 else 1
    mean_daily_iiee_km2 = float(np.sum(mismatch * area[None, :, :])
                                / (1_000_000.0 * n_maps))
    return {
        "mae_percentage_points": float(np.mean(np.abs(diff)) * 100.0),
        "rmse_percentage_points": float(np.sqrt(np.mean(diff ** 2)) * 100.0),
        "mean_daily_iiee_km2": mean_daily_iiee_km2,
        "valid_pixel_days": int(diff.size),
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
