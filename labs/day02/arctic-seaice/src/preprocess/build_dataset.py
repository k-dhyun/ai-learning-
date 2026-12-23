"""Create a compact Arctic subset from annual NOAA OISST NetCDF files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


def build(raw_dir: Path, output: Path, first_year: int, last_year: int,
          min_lat: float, stride: int) -> None:
    sst_days: list[np.ndarray] = []
    sic_days: list[np.ndarray] = []
    dates: list[np.ndarray] = []
    selected_lat = selected_lon = None

    for year in range(first_year, last_year + 1):
        sst_path = raw_dir / f"sst.day.mean.{year}.nc"
        sic_path = raw_dir / f"icec.day.mean.{year}.nc"
        if not sst_path.is_file() or not sic_path.is_file():
            raise FileNotFoundError(f"Missing input pair for {year}: {sst_path.name}, {sic_path.name}")

        with xr.open_dataset(sst_path) as sst_ds, xr.open_dataset(sic_path) as sic_ds:
            if "sst" not in sst_ds or "icec" not in sic_ds:
                raise ValueError(f"Unexpected variable names in {sst_path.name} / {sic_path.name}")
            lat = sst_ds.lat.values
            lon = sst_ds.lon.values
            lat_idx = np.flatnonzero(lat >= min_lat)[::stride]
            lon_idx = np.arange(0, len(lon), stride)
            if not np.array_equal(lat, sic_ds.lat.values) or not np.array_equal(lon, sic_ds.lon.values):
                raise ValueError(f"Grid mismatch in {year}")
            if selected_lat is None:
                selected_lat, selected_lon = lat[lat_idx], lon[lon_idx]
            sst = sst_ds.sst.isel(lat=lat_idx, lon=lon_idx).load().values.astype(np.float32)
            sic = sic_ds.icec.isel(lat=lat_idx, lon=lon_idx).load().values.astype(np.float32)
            sic[sic < 0] = np.nan
            finite_sic = sic[np.isfinite(sic)]
            if finite_sic.size and finite_sic.max() > 1.5:
                sic /= 100.0
            if finite_sic.size and (np.nanmin(sic) < 0 or np.nanmax(sic) > 1.01):
                raise ValueError(f"icec outside expected 0..1 range in {year}")
            sst_days.append(sst)
            sic_days.append(sic)
            dates.append(sst_ds.time.values.astype("datetime64[D]"))
        print(f"Loaded {year}: {len(dates[-1])} days, grid {sst.shape[1]}x{sst.shape[2]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        sst=np.concatenate(sst_days),
        sic=np.concatenate(sic_days),
        dates=np.concatenate(dates),
        lat=selected_lat,
        lon=selected_lon,
        stride=np.asarray(stride),
        min_lat=np.asarray(min_lat),
    )
    print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/noaa_oisst"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/arctic_oisst.npz"))
    parser.add_argument("--first-year", type=int, default=2022)
    parser.add_argument("--last-year", type=int, default=2026)
    parser.add_argument("--min-lat", type=float, default=60.0)
    parser.add_argument("--stride", type=int, default=4,
                        help="Keep every Nth 0.25-degree grid cell; 4 gives about 1 degree")
    args = parser.parse_args()
    if args.stride < 1 or args.first_year > args.last_year:
        parser.error("stride must be positive and first-year <= last-year")
    build(args.raw_dir, args.output, args.first_year, args.last_year, args.min_lat, args.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
