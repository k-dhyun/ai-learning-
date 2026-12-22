"""2024~2026년 전 세계 해수면 온도(SST) 변화 + 해마다 상승량 HTML 애니메이션 생성.

- data/sst.day.mean.{2024,2025,2026}.nc 세 파일을 시간순으로 통합
- 지도 애니메이션: 절대 수온 / 전년 동기 대비 상승(차이) 모드 전환
- 연간 평균 수온과 해마다 상승량(Δ) 카드, 월별 평균 수온 그래프 제공
- 실행: ..\\..\\..\\..\\.venv\\Scripts\\python.exe make_sst_trend_html.py
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import xarray as xr

# === 여기서 조건을 바꿔 보세요 ===
YEARS = [2024, 2025, 2026]   # 사용할 연도 (data 폴더의 nc 파일 이름과 일치)
STEP_DAYS = 7                # 프레임 간격(일): 1=매일, 7=주간 (3년치라 주간 권장)
GLOBAL_STRIDE = 4            # 격자 간격 배수 (0.25° 자료 기준: 2≈0.5°, 4≈1°)
VMIN, VMAX = -2.0, 32.0      # 절대 수온 색 막대 범위 (°C)
DIFF_VMIN, DIFF_VMAX = -3.0, 3.0  # 전년 대비 차이 색 막대 범위 (°C)
FPS = 8                      # 기본 재생 속도
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parents[1] / "data"
OUT_DIR = BASE_DIR.parents[2] / "outputs"   # work/outputs 폴더에 결과물 저장
OUT_PATH = OUT_DIR / "sst_trend_2024_2026.html"
TEMPLATE_PATH = BASE_DIR / "template.html"


def encode_rgba_png(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def rgba_from(arr: np.ndarray, vmin: float, vmax: float, cmap) -> np.ndarray:
    norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isfinite(arr), 255, 0)
    return rgba


def mercator_y(lat_deg: np.ndarray | float) -> np.ndarray | float:
    rad = np.deg2rad(np.clip(lat_deg, -85.05112878, 85.05112878))
    return np.log(np.tan(np.pi / 4.0 + rad / 2.0))


def mercator_inv(y: np.ndarray) -> np.ndarray:
    return np.rad2deg(2.0 * np.arctan(np.exp(y)) - np.pi / 2.0)


def reproject_lat_to_mercator(
    arr_lat_asc: np.ndarray, lats_asc: np.ndarray, lat_s: float, lat_n: float
) -> np.ndarray:
    """등거리(위도 균일) 배열을 Leaflet의 Web Mercator(EPSG:3857) 행 간격으로 변환.

    출력 row 0 = 북쪽, row -1 = 남쪽 (Leaflet imageOverlay 정렬).
    """
    out_h = arr_lat_asc.shape[0]
    y_top = float(mercator_y(lat_n))
    y_bot = float(mercator_y(lat_s))
    target_ys = np.linspace(y_top, y_bot, out_h)
    target_lats = mercator_inv(target_ys)

    lat_step = float(np.median(np.diff(lats_asc))) if len(lats_asc) > 1 else 0.25
    src_idx = np.rint((target_lats - float(lats_asc[0])) / lat_step).astype(int)
    src_idx = np.clip(src_idx, 0, arr_lat_asc.shape[0] - 1)
    return arr_lat_asc[src_idx, :]


def compute_bounds(sst: xr.DataArray) -> list[list[float]]:
    """데이터 실제 범위(격자 반칸 확장, ±85° 클립)에서 Leaflet 오버레이 경계 계산."""
    lat_step = float(np.median(np.diff(sst["lat"].values))) if sst.sizes["lat"] > 1 else 0.25
    lon_step = float(np.median(np.diff(sst["lon"].values))) if sst.sizes["lon"] > 1 else 0.25
    return [
        [max(-85.0, float(sst["lat"].min()) - lat_step / 2),
         max(-180.0, float(sst["lon"].min()) - lon_step / 2)],
        [min(85.0, float(sst["lat"].max()) + lat_step / 2),
         min(180.0, float(sst["lon"].max()) + lon_step / 2)],
    ]


def process_year(year: int, prev_arrays: list[np.ndarray] | None,
                 cmap_abs, cmap_diff):
    """한 연도 파일을 순회하며 프레임 PNG·통계·월평균을 수집한다.

    prev_arrays: 전년도의 strided 격자 배열(동기 인덱스). 있으면 차이 프레임 생성.
    """
    path = DATA_DIR / f"sst.day.mean.{year}.nc"
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")

    dates, sst_imgs, diff_imgs, stats = [], [], [], []
    arrays: list[np.ndarray] = []
    month_sum: dict[int, float] = {}
    month_cnt: dict[int, int] = {}
    year_sum, year_cnt = 0.0, 0

    with xr.open_dataset(path) as ds:
        sst = ds["sst"] if "sst" in ds else ds[list(ds.data_vars)[0]]
        # 경도 0~360° -> -180~180° 변환 후 (lat, lon) 오름차순 정렬 + 간격 축소
        sst = sst.assign_coords(lon=(((sst["lon"] + 180) % 360) - 180))
        sst = sst.sortby(["lat", "lon"])
        if GLOBAL_STRIDE > 1:
            sst = sst.isel(
                lat=slice(None, None, GLOBAL_STRIDE),
                lon=slice(None, None, GLOBAL_STRIDE),
            )
        sst = sst.load()
        bounds = compute_bounds(sst)
        lats_asc = sst["lat"].values.astype(np.float64)
        lat_s, lat_n = bounds[0][0], bounds[1][0]
        n = sst.sizes["time"]
        fi = 0  # 프레임 위치 인덱스 (전년도 arrays와 동기 비교용)
        for t in range(0, n, STEP_DAYS):
            frame = sst.isel(time=t)
            date_str = str(frame["time"].values)[:10]
            raw = frame.values.astype(np.float32)
            # Web Mercator 행 간격 보정 (row 0 = 북쪽) — Leaflet 정렬 필수
            arr = reproject_lat_to_mercator(raw, lats_asc, lat_s, lat_n)
            arrays.append(arr)

            valid = np.isfinite(raw)
            if valid.any():
                vals = raw[valid]
                stats.append({"min": round(float(vals.min()), 2),
                              "mean": round(float(vals.mean()), 2),
                              "max": round(float(vals.max()), 2)})
                month = int(date_str[5:7])
                month_sum[month] = month_sum.get(month, 0.0) + float(vals.sum())
                month_cnt[month] = month_cnt.get(month, 0) + vals.size
                year_sum += float(vals.sum())
                year_cnt += vals.size
            else:
                stats.append({"min": None, "mean": None, "max": None})

            dates.append(date_str)
            sst_imgs.append(encode_rgba_png(rgba_from(arr, VMIN, VMAX, cmap_abs)))
            # 전년도의 같은 프레임 위치와 비교 (t가 아닌 프레임 인덱스 fi 사용)
            if prev_arrays is not None and fi < len(prev_arrays):
                diff = arr - prev_arrays[fi]
                diff_imgs.append(encode_rgba_png(rgba_from(diff, DIFF_VMIN, DIFF_VMAX, cmap_diff)))
            else:
                diff_imgs.append(None)  # 기준 연도(첫 해)는 차이 없음
            fi += 1

    monthly = [{"month": f"{year}-{m:02d}",
                "mean": round(month_sum[m] / month_cnt[m], 3)}
               for m in sorted(month_sum) if month_cnt[m] > 0]
    year_mean = round(year_sum / year_cnt, 3) if year_cnt else None
    return dates, sst_imgs, diff_imgs, stats, arrays, monthly, year_mean, bounds


def gradient(cmap, vmin: float, vmax: float) -> str:
    stops = []
    for t, x in zip(np.linspace(0, 1, 9), np.linspace(0, 1, 9)):
        r, g, b = (int(round(c * 255)) for c in cmap(x)[:3])
        stops.append(f"rgb({r},{g},{b}) {t*100:.0f}%")
    return f"linear-gradient(90deg, {', '.join(stops)})"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    cmap_abs = plt.get_cmap("turbo")
    cmap_diff = plt.get_cmap("RdBu_r")

    all_dates, all_sst, all_diff, all_stats = [], [], [], []
    monthly, year_means = [], {}
    prev_arrays = None
    bounds = None

    for year in YEARS:
        print(f"{year}년 처리 중 ...")
        dates, sst_imgs, diff_imgs, stats, arrays, m, ym, ybounds = process_year(
            year, prev_arrays, cmap_abs, cmap_diff)
        if bounds is None:
            bounds = ybounds
        all_dates += dates; all_sst += sst_imgs; all_diff += diff_imgs; all_stats += stats
        monthly += m; year_means[year] = ym
        prev_arrays = arrays
        print(f"  프레임 {len(dates)}개, 연간 평균 {ym} °C")

    years_payload = []
    for i, year in enumerate(YEARS):
        prev_mean = year_means.get(YEARS[i - 1]) if i > 0 else None
        delta = (round(year_means[year] - prev_mean, 3)
                 if year_means[year] is not None and prev_mean is not None else None)
        years_payload.append({"year": year, "mean": year_means[year], "delta": delta})

    payload = {
        "bounds": bounds,
        "viewBounds": [[-60.0, -170.0], [72.0, 170.0]],
        "dates": all_dates, "sstImgs": all_sst, "diffImgs": all_diff, "stats": all_stats,
        "years": years_payload, "monthly": monthly,
        "vmin": VMIN, "vmax": VMAX, "diffVmin": DIFF_VMIN, "diffVmax": DIFF_VMAX,
        "fps": FPS, "baselineYear": YEARS[0],
        "gradient": gradient(cmap_abs, VMIN, VMAX),
        "diffGradient": gradient(cmap_diff, DIFF_VMIN, DIFF_VMAX),
    }

    html = TEMPLATE_PATH.read_text(encoding="utf-8").replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    OUT_PATH.write_text(html, encoding="utf-8")
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"HTML 저장 완료: {OUT_PATH} ({size_mb:.2f} MB, 프레임 {len(all_dates)}개)")


if __name__ == "__main__":
    main()
