"""2024년 전 세계 / 한반도 해수면 온도(SST) 인터랙티브 지도 HTML 애니메이션 생성 스크립트.

특징:
- REGION_MODE = "global"(전 세계) 또는 "korea"(한반도 주변) 선택 가능
- PERIOD_MODE = "year"(1년 전체) / "summer"(6~9월) / "month"(7월) / "custom"(직접 입력)
- 전 세계 모드는 경도를 0~360° -> -180~180°로 변환해 Leaflet 지도에 정확히 정렬
- Esri 무료 지도 타일 사용 (로그인·API 키 불필요, 로컬 file:// 실행 지원)
- 재생/일시정지, 날짜 슬라이더, 속도 조절, 투명도 조절, 기준 수온 경계선 지원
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
REGION_MODE = "global"      # "global"(전 세계) 또는 "korea"(한반도 주변)
PERIOD_MODE = "year"        # "year"(1년 전체), "summer"(6~9월), "month"(7월), "custom"(직접 입력)
START_DATE = "2024-01-01"   # PERIOD_MODE == "custom" 일 때 사용
END_DATE = "2024-12-31"     # PERIOD_MODE == "custom" 일 때 사용

STEP_DAYS = 3               # 1 = 매일, 2 = 이틀 간격, 3 = 3일 간격, 7 = 주간 간격
GLOBAL_STRIDE = 2           # 전 세계 격자 간격 배수 (2 = 0.5° 선명한 해안선, 4 = 1.0° 가벼움)
SMOOTH_MAP = False          # True면 Python에서 2배 보간 (용량 급증). False여도 브라우저가 부드럽게 표시

# 한반도 모드에서만 사용하는 범위
KOREA_LAT_RANGE = (30.0, 42.0)
KOREA_LON_RANGE = (120.0, 136.0)

# 색 막대 범위 (°C) — None이면 모드별 기본값 사용 (전 세계 -2~32, 한반도 0~32)
VMIN: float | None = None
VMAX: float | None = None

FPS = 10                    # 기본 재생 속도 (초당 프레임 수)
DEFAULT_OPACITY = 0.78      # 수온 레이어 기본 투명도 (0.0 ~ 1.0)
CONTOUR_TEMP = 25.0         # 강조할 기준 수온 (°C)
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parents[1] / "data" / "sst.day.mean.2024.nc"
OUT_DIR = BASE_DIR.parents[2] / "outputs"

PERIOD_PRESETS = {
    "year": ("2024-01-01", "2024-12-31"),
    "summer": ("2024-06-01", "2024-09-30"),
    "month": ("2024-07-01", "2024-07-31"),
}

KOREA_LABELS = [
    {"name": "서울", "lat": 37.5665, "lon": 126.9780, "kind": "city"},
    {"name": "인천", "lat": 37.4563, "lon": 126.7052, "kind": "city"},
    {"name": "강릉", "lat": 37.7519, "lon": 128.8761, "kind": "city"},
    {"name": "포항", "lat": 36.0190, "lon": 129.3435, "kind": "city"},
    {"name": "부산", "lat": 35.1796, "lon": 129.0756, "kind": "city"},
    {"name": "여수", "lat": 34.7604, "lon": 127.6622, "kind": "city"},
    {"name": "목포", "lat": 34.8118, "lon": 126.3922, "kind": "city"},
    {"name": "제주", "lat": 33.4996, "lon": 126.5312, "kind": "city"},
    {"name": "울릉도", "lat": 37.5045, "lon": 130.8615, "kind": "island"},
    {"name": "독도", "lat": 37.2414, "lon": 131.8648, "kind": "island"},
    {"name": "평양", "lat": 39.0392, "lon": 125.7625, "kind": "city"},
    {"name": "후쿠오카", "lat": 33.5902, "lon": 130.4017, "kind": "city"},
    {"name": "오사카", "lat": 34.6937, "lon": 135.5023, "kind": "city"},
    {"name": "칭다오", "lat": 36.0671, "lon": 120.3826, "kind": "city"},
    {"name": "상하이", "lat": 31.2304, "lon": 121.4737, "kind": "city"},
    {"name": "블라디보스토크", "lat": 43.1155, "lon": 131.8855, "kind": "city"},
    {"name": "동해", "lat": 38.2, "lon": 131.5, "kind": "sea"},
    {"name": "서해(황해)", "lat": 35.6, "lon": 123.6, "kind": "sea"},
    {"name": "남해", "lat": 34.0, "lon": 127.6, "kind": "sea"},
    {"name": "대한해협", "lat": 34.55, "lon": 129.35, "kind": "sea"},
    {"name": "동중국해", "lat": 31.4, "lon": 124.8, "kind": "sea"},
]

GLOBAL_LABELS = [
    {"name": "대한민국", "lat": 36.5, "lon": 127.8, "kind": "city"},
    {"name": "부산", "lat": 35.18, "lon": 129.08, "kind": "island"},
    {"name": "일본", "lat": 36.2, "lon": 138.3, "kind": "city"},
    {"name": "중국", "lat": 35.0, "lon": 105.0, "kind": "city"},
    {"name": "호주", "lat": -25.0, "lon": 134.0, "kind": "city"},
    {"name": "인도", "lat": 21.0, "lon": 79.0, "kind": "city"},
    {"name": "유럽", "lat": 49.0, "lon": 14.0, "kind": "city"},
    {"name": "아프리카", "lat": 8.0, "lon": 21.0, "kind": "city"},
    {"name": "북아메리카", "lat": 44.0, "lon": -100.0, "kind": "city"},
    {"name": "남아메리카", "lat": -14.0, "lon": -58.0, "kind": "city"},
    {"name": "태평양", "lat": 8.0, "lon": -145.0, "kind": "sea"},
    {"name": "대서양", "lat": 18.0, "lon": -40.0, "kind": "sea"},
    {"name": "인도양", "lat": -18.0, "lon": 78.0, "kind": "sea"},
    {"name": "동해", "lat": 38.5, "lon": 132.0, "kind": "sea"},
    {"name": "지중해", "lat": 35.5, "lon": 18.0, "kind": "sea"},
    {"name": "남극해", "lat": -58.0, "lon": 10.0, "kind": "sea"},
]


def resolve_dates() -> tuple[str, str]:
    if PERIOD_MODE == "custom":
        return START_DATE, END_DATE
    if PERIOD_MODE in PERIOD_PRESETS:
        return PERIOD_PRESETS[PERIOD_MODE]
    raise ValueError(f"알 수 없는 PERIOD_MODE: {PERIOD_MODE}")


def resolve_temp_range() -> tuple[float, float]:
    if VMIN is not None and VMAX is not None:
        return VMIN, VMAX
    if REGION_MODE == "global":
        return -2.0, 32.0
    return 0.0, 32.0


def load_sst_subset(path: Path, start: str, end: str) -> xr.DataArray:
    """지정한 기간·지역의 SST를 Leaflet 좌표계(-180~180°E, 오름차순)로 읽습니다."""
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")

    with xr.open_dataset(path) as ds:
        sst = ds["sst"].sel(time=slice(start, end))
        if STEP_DAYS > 1:
            sst = sst.isel(time=slice(None, None, STEP_DAYS))

        if REGION_MODE == "global":
            # 경도 0~360° -> -180~180° 변환 후 정렬 (Leaflet 정렬 필수)
            sst = sst.assign_coords(lon=(((sst["lon"] + 180) % 360) - 180))
            sst = sst.sortby(["lat", "lon"])
            if GLOBAL_STRIDE > 1:
                sst = sst.isel(
                    lat=slice(None, None, GLOBAL_STRIDE),
                    lon=slice(None, None, GLOBAL_STRIDE),
                )
        elif REGION_MODE == "korea":
            lat_vals = sst["lat"].values
            lat_slice = (
                slice(KOREA_LAT_RANGE[1], KOREA_LAT_RANGE[0])
                if lat_vals[0] > lat_vals[-1]
                else slice(KOREA_LAT_RANGE[0], KOREA_LAT_RANGE[1])
            )
            sst = sst.sel(
                lat=lat_slice,
                lon=slice(KOREA_LON_RANGE[0], KOREA_LON_RANGE[1]),
            ).sortby(["lat", "lon"])
        else:
            raise ValueError(f"알 수 없는 REGION_MODE: {REGION_MODE}")

        sst = sst.load()

    if sst.size == 0:
        raise ValueError("선택한 기간/지역에 해당하는 데이터가 없습니다. 범위를 확인하세요.")
    return sst


def encode_rgba_png(rgba: np.ndarray, smooth_upscale: int = 1) -> str:
    buf = io.BytesIO()
    im = Image.fromarray(rgba, mode="RGBA")
    if smooth_upscale > 1:
        # premultiplied alpha('RGBa')로 보간해야 육지 경계에 검은/파란 번짐이 생기지 않습니다.
        im = (
            im.convert("RGBa")
            .resize(
                (im.width * smooth_upscale, im.height * smooth_upscale),
                resample=Image.Resampling.BILINEAR,
            )
            .convert("RGBA")
        )
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def mercator_y(lat_deg: np.ndarray | float) -> np.ndarray | float:
    rad = np.deg2rad(np.clip(lat_deg, -85.05112878, 85.05112878))
    return np.log(np.tan(np.pi / 4.0 + rad / 2.0))


def mercator_inv(y: np.ndarray) -> np.ndarray:
    return np.rad2deg(2.0 * np.arctan(np.exp(y)) - np.pi / 2.0)


def reproject_lat_to_mercator(
    arr_lat_asc: np.ndarray, lats_asc: np.ndarray, lat_s: float, lat_n: float
) -> np.ndarray:
    """등거리(위도 균일) 배열을 Leaflet의 Web Mercator(EPSG:3857) 행 간격으로 정확히 변환합니다."""
    out_h = arr_lat_asc.shape[0]
    y_top = float(mercator_y(lat_n))
    y_bot = float(mercator_y(lat_s))
    # row 0 = 북쪽(y_top), row -1 = 남쪽(y_bot)
    target_ys = np.linspace(y_top, y_bot, out_h)
    target_lats = mercator_inv(target_ys)

    lat_step = float(np.median(np.diff(lats_asc))) if len(lats_asc) > 1 else 0.25
    src_idx = np.rint((target_lats - float(lats_asc[0])) / lat_step).astype(int)
    src_idx = np.clip(src_idx, 0, arr_lat_asc.shape[0] - 1)
    return arr_lat_asc[src_idx, :]


def build_frame_images(
    sst: xr.DataArray,
    vmin: float,
    vmax: float,
    bounds: list[list[float]],
    cmap_name: str = "turbo",
):
    cmap = plt.get_cmap(cmap_name)
    dates: list[str] = []
    sst_imgs: list[str] = []
    contour_imgs: list[str] = []
    daily_stats: list[dict[str, float | None]] = []

    lats_asc = sst["lat"].values.astype(np.float64)
    lat_s, lat_n = bounds[0][0], bounds[1][0]

    n_total = sst.sizes["time"]
    for i in range(n_total):
        if i > 0 and i % 60 == 0:
            print(f"  진행 중: {i} / {n_total} 프레임")

        frame = sst.isel(time=i)
        date_str = str(frame["time"].values)[:10]
        raw_arr = frame.values.astype(np.float32)
        arr = reproject_lat_to_mercator(raw_arr, lats_asc, lat_s, lat_n)
        valid = np.isfinite(arr)

        norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
        rgba = (cmap(norm) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(valid, 255, 0)

        # 기준 수온(25°C) 이상/미만 경계선 1픽셀 마스크
        above = valid & (arr >= CONTOUR_TEMP)
        edge = np.zeros_like(above, dtype=bool)
        if above.shape[0] > 1 and above.shape[1] > 1:
            valid_h = valid[:, :-1] & valid[:, 1:]
            diff_h = valid_h & (above[:, :-1] != above[:, 1:])
            edge[:, :-1] |= diff_h
            edge[:, 1:] |= diff_h

            valid_v = valid[:-1, :] & valid[1:, :]
            diff_v = valid_v & (above[:-1, :] != above[1:, :])
            edge[:-1, :] |= diff_v
            edge[1:, :] |= diff_v

        contour_rgba = np.zeros_like(rgba)
        contour_rgba[edge] = [255, 255, 255, 235]

        raw_valid = np.isfinite(raw_arr)
        if raw_valid.any():
            vals = raw_arr[raw_valid]
            stats = {
                "min": round(float(vals.min()), 2),
                "mean": round(float(vals.mean()), 2),
                "max": round(float(vals.max()), 2),
            }
        else:
            stats = {"min": None, "mean": None, "max": None}

        dates.append(date_str)
        sst_imgs.append(encode_rgba_png(rgba, smooth_upscale=2 if SMOOTH_MAP else 1))
        contour_imgs.append(encode_rgba_png(contour_rgba))
        daily_stats.append(stats)

    return dates, sst_imgs, contour_imgs, daily_stats


def build_colorbar_gradient(cmap_name: str = "turbo") -> str:
    cmap = plt.get_cmap(cmap_name)
    stops = []
    for t in np.linspace(0.0, 1.0, 9):
        r, g, b, _ = [int(round(c * 255)) for c in cmap(t)]
        stops.append(f"rgb({r},{g},{b}) {t*100:.0f}%")
    return f"linear-gradient(90deg, {', '.join(stops)})"


def generate_html(
    bounds: list[list[float]],
    view_bounds: list[list[float]],
    dates: list[str],
    sst_imgs: list[str],
    contour_imgs: list[str],
    daily_stats: list[dict[str, float | None]],
    start_date: str,
    end_date: str,
    vmin: float,
    vmax: float,
    res_label: str,
) -> str:
    region_title = "전 세계" if REGION_MODE == "global" else "한반도"
    labels = GLOBAL_LABELS if REGION_MODE == "global" else KOREA_LABELS
    payload = {
        "bounds": bounds,
        "viewBounds": view_bounds,
        "isGlobal": REGION_MODE == "global",
        "dates": dates,
        "sstImgs": sst_imgs,
        "contourImgs": contour_imgs,
        "stats": daily_stats,
        "labels": labels,
        "vmin": vmin,
        "vmax": vmax,
        "fps": FPS,
        "opacity": DEFAULT_OPACITY,
        "contourTemp": CONTOUR_TEMP,
        "gradient": build_colorbar_gradient("turbo"),
        "periodTitle": f"{region_title} · {start_date} ~ {end_date} (간격 {STEP_DAYS}일 · {res_label})",
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{region_title} 해수면 온도(SST) 애니메이션 · {start_date} ~ {end_date}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; height: 100%;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", sans-serif;
    background: #eef2f6; color: #1b2430;
  }}
  #map {{ width: 100%; height: 100%; background: #d9e2ec; }}

  .panel {{
    position: fixed; z-index: 1000;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
  }}
  .header-panel {{
    top: 14px; left: 56px; padding: 10px 14px; min-width: 260px;
  }}
  .header-title {{ font-size: 15px; font-weight: 700; margin: 0 0 2px; }}
  .header-sub {{ font-size: 12px; color: #52606d; }}
  .date-badge {{
    margin-top: 6px; font-size: 20px; font-weight: 800;
    color: #0b5cad; letter-spacing: 0.3px;
  }}
  .stats-line {{ font-size: 12px; color: #334e68; margin-top: 2px; }}

  .legend-panel {{
    top: 14px; right: 14px; padding: 10px 12px; width: 225px;
  }}
  .legend-title {{ font-size: 12px; font-weight: 700; margin-bottom: 6px; }}
  .legend-bar {{
    height: 12px; border-radius: 6px; border: 1px solid rgba(0,0,0,0.12);
  }}
  .legend-ticks {{
    display: flex; justify-content: space-between;
    font-size: 11px; color: #52606d; margin-top: 3px;
  }}
  .opt-row {{
    display: flex; align-items: center; justify-content: space-between;
    font-size: 12px; margin-top: 8px; gap: 8px;
  }}
  .opt-row select {{
    font-size: 12px; padding: 3px 6px; border-radius: 6px;
    border: 1px solid #cbd2d9; background: #fff;
  }}

  .control-panel {{
    bottom: 18px; left: 50%; transform: translateX(-50%);
    width: min(760px, calc(100% - 28px));
    padding: 12px 16px;
  }}
  .ctrl-top {{
    display: flex; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap;
  }}
  button {{
    border: 1px solid #cbd2d9; background: #fff; color: #1b2430;
    border-radius: 8px; padding: 6px 12px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: background 0.15s;
  }}
  button:hover {{ background: #f0f4f8; }}
  button.primary {{
    background: #0b5cad; color: #fff; border-color: #0b5cad; min-width: 82px;
  }}
  button.primary:hover {{ background: #094a8b; }}
  #slider {{ flex: 1; min-width: 180px; accent-color: #0b5cad; cursor: pointer; }}
  .ctrl-meta {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #52606d; flex-wrap: wrap; gap: 8px;
  }}
  .speed-box, .opacity-box {{ display: flex; align-items: center; gap: 6px; }}
  .opacity-box input {{ width: 90px; accent-color: #0b5cad; }}

  .place-label {{
    background: transparent !important; border: none !important; box-shadow: none !important;
    white-space: nowrap; pointer-events: none;
  }}
  .place-city {{
    font-size: 12px; font-weight: 700; color: #111827;
    text-shadow: 0 0 3px #fff, 0 0 4px #fff, 0 0 4px #fff;
  }}
  .place-island {{
    font-size: 11px; font-weight: 700; color: #1f2937;
    text-shadow: 0 0 3px #fff, 0 0 4px #fff;
  }}
  .place-sea {{
    font-size: 13px; font-weight: 700; font-style: italic; color: #0f3d70;
    letter-spacing: 1px;
    text-shadow: 0 0 3px rgba(255,255,255,0.95), 0 0 5px rgba(255,255,255,0.95);
  }}
  .sst-pixel-layer {{ image-rendering: auto; }}
</style>
</head>
<body>
<div id="map"></div>

<div class="panel header-panel">
  <div class="header-title">NOAA OISST 해수면 온도</div>
  <div class="header-sub" id="period-sub"></div>
  <div class="date-badge" id="date-display">-</div>
  <div class="stats-line" id="stats-display">최저 - · 평균 - · 최고 -</div>
</div>

<div class="panel legend-panel">
  <div class="legend-title">해수면 온도 (°C)</div>
  <div class="legend-bar" id="legend-bar"></div>
  <div class="legend-ticks" id="legend-ticks"></div>

  <div class="opt-row">
    <label for="basemap-select">배경 지도</label>
    <select id="basemap-select">
      <option value="esri_street">세계 지도 + 지역명 (Esri)</option>
      <option value="esri_topo">상세 지형 지도 (Esri Topo)</option>
      <option value="esri_gray">밝은 회색 지도 (Esri)</option>
      <option value="esri_satellite">위성 사진 (Esri)</option>
      <option value="none">배경 없음 (오프라인)</option>
    </select>
  </div>
  <div class="opt-row">
    <label><input type="checkbox" id="chk-labels" checked> 주요 지역명 표시</label>
  </div>
  <div class="opt-row">
    <label><input type="checkbox" id="chk-contour" checked> <span id="contour-label">25°C 경계선(흰선)</span></label>
  </div>
</div>

<div class="panel control-panel">
  <div class="ctrl-top">
    <button id="btn-prev" title="이전 날짜 (←)">◀</button>
    <button id="btn-play" class="primary">일시정지</button>
    <button id="btn-next" title="다음 날짜 (→)">▶</button>
    <input type="range" id="slider" min="0" value="0">
  </div>
  <div class="ctrl-meta">
    <div id="frame-info">0 / 0</div>
    <div class="speed-box">
      <label for="speed-select">속도</label>
      <select id="speed-select">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </div>
    <div class="opacity-box">
      <label for="opacity-slider">투명도</label>
      <input type="range" id="opacity-slider" min="0.1" max="1.0" step="0.05">
    </div>
  </div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<script>
const DATA = {data_json};

document.getElementById("period-sub").textContent = DATA.periodTitle;
document.getElementById("legend-bar").style.background = DATA.gradient;
const ticksEl = document.getElementById("legend-ticks");
const mid = (DATA.vmin + DATA.vmax) / 2;
[DATA.vmin, (DATA.vmin + mid) / 2, mid, (mid + DATA.vmax) / 2, DATA.vmax].forEach(v => {{
  const s = document.createElement("span");
  s.textContent = v.toFixed(0) + "°";
  ticksEl.appendChild(s);
}});
document.getElementById("contour-label").textContent = DATA.contourTemp + "°C 경계선 (흰선)";

const slider = document.getElementById("slider");
slider.max = Math.max(0, DATA.dates.length - 1);

const opacitySlider = document.getElementById("opacity-slider");
opacitySlider.value = DATA.opacity;

const map = L.map("map", {{
  zoomControl: true,
  worldCopyJump: false,
  minZoom: DATA.isGlobal ? 2 : 4,
  maxBounds: [[-85, -180], [85, 180]],
  maxBoundsViscosity: 1.0,
}}).fitBounds(DATA.viewBounds);

map.createPane("sstPane").style.zIndex = 350;
map.createPane("contourPane").style.zIndex = 360;
map.createPane("topLabelsPane").style.zIndex = 420;
map.getPane("topLabelsPane").style.pointerEvents = "none";

const baseLayers = {{
  esri_street: L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}",
    {{ attribution: "Tiles &copy; Esri", maxZoom: 18 }}
  ),
  esri_topo: L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}",
    {{ attribution: "Tiles &copy; Esri", maxZoom: 18 }}
  ),
  esri_gray: L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}",
    {{ attribution: "Tiles &copy; Esri", maxZoom: 16 }}
  ),
  esri_satellite: L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}",
    {{ attribution: "Tiles &copy; Esri", maxZoom: 18 }}
  ),
  none: null,
}};

const refLabelsOverlay = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{{z}}/{{y}}/{{x}}",
  {{ pane: "topLabelsPane", maxZoom: 18, opacity: 0.9 }}
);

let currentBase = baseLayers.esri_street;
currentBase.addTo(map);
refLabelsOverlay.addTo(map);

const sstOverlay = L.imageOverlay(DATA.sstImgs[0], DATA.bounds, {{
  pane: "sstPane",
  opacity: DATA.opacity,
  className: "sst-pixel-layer",
}}).addTo(map);

const contourOverlay = L.imageOverlay(DATA.contourImgs[0], DATA.bounds, {{
  pane: "contourPane",
  opacity: 0.9,
  className: "sst-pixel-layer",
}}).addTo(map);

const customLabelGroup = L.layerGroup().addTo(map);
DATA.labels.forEach(item => {{
  const cls = item.kind === "sea" ? "place-sea" : (item.kind === "island" ? "place-island" : "place-city");
  const icon = L.divIcon({{
    className: "place-label",
    html: `<span class="${{cls}}">${{item.name}}</span>`,
    iconSize: null,
  }});
  L.marker([item.lat, item.lon], {{ icon, interactive: false, pane: "topLabelsPane" }}).addTo(customLabelGroup);
}});

let idx = 0;
let playing = true;
let timer = null;

function renderFrame(i) {{
  idx = ((i % DATA.dates.length) + DATA.dates.length) % DATA.dates.length;
  sstOverlay.setUrl(DATA.sstImgs[idx]);
  contourOverlay.setUrl(DATA.contourImgs[idx]);
  slider.value = idx;
  document.getElementById("date-display").textContent = DATA.dates[idx];
  document.getElementById("frame-info").textContent = `${{idx + 1}} / ${{DATA.dates.length}}`;
  const st = DATA.stats[idx];
  document.getElementById("stats-display").textContent =
    st.min === null ? "자료 없음" : `최저 ${{st.min.toFixed(1)}}°C · 평균 ${{st.mean.toFixed(1)}}°C · 최고 ${{st.max.toFixed(1)}}°C`;
}}

function restartTimer() {{
  if (timer) clearInterval(timer);
  if (!playing) return;
  const speed = parseFloat(document.getElementById("speed-select").value);
  const ms = Math.max(30, Math.round(1000 / (DATA.fps * speed)));
  timer = setInterval(() => renderFrame(idx + 1), ms);
}}

document.getElementById("btn-play").addEventListener("click", () => {{
  playing = !playing;
  document.getElementById("btn-play").textContent = playing ? "일시정지" : "재생";
  restartTimer();
}});
document.getElementById("btn-prev").addEventListener("click", () => {{
  playing = false;
  document.getElementById("btn-play").textContent = "재생";
  restartTimer();
  renderFrame(idx - 1);
}});
document.getElementById("btn-next").addEventListener("click", () => {{
  playing = false;
  document.getElementById("btn-play").textContent = "재생";
  restartTimer();
  renderFrame(idx + 1);
}});
slider.addEventListener("input", () => {{
  renderFrame(parseInt(slider.value, 10));
}});
document.getElementById("speed-select").addEventListener("change", restartTimer);
opacitySlider.addEventListener("input", () => {{
  sstOverlay.setOpacity(parseFloat(opacitySlider.value));
}});

document.getElementById("chk-contour").addEventListener("change", (e) => {{
  if (e.target.checked) contourOverlay.addTo(map);
  else map.removeLayer(contourOverlay);
}});
document.getElementById("chk-labels").addEventListener("change", (e) => {{
  const key = document.getElementById("basemap-select").value;
  if (e.target.checked) {{
    customLabelGroup.addTo(map);
    if (key !== "none") refLabelsOverlay.addTo(map);
  }} else {{
    map.removeLayer(customLabelGroup);
    map.removeLayer(refLabelsOverlay);
  }}
}});
document.getElementById("basemap-select").addEventListener("change", (e) => {{
  const key = e.target.value;
  if (currentBase) map.removeLayer(currentBase);
  currentBase = baseLayers[key];
  if (currentBase) currentBase.addTo(map);

  const showLabels = document.getElementById("chk-labels").checked;
  if (key === "none" || !showLabels) {{
    map.removeLayer(refLabelsOverlay);
  }} else {{
    refLabelsOverlay.addTo(map);
  }}
}});

document.addEventListener("keydown", (e) => {{
  if (e.code === "Space") {{
    e.preventDefault();
    document.getElementById("btn-play").click();
  }} else if (e.code === "ArrowLeft") {{
    document.getElementById("btn-prev").click();
  }} else if (e.code === "ArrowRight") {{
    document.getElementById("btn-next").click();
  }}
}});

renderFrame(0);
restartTimer();
</script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    start_date, end_date = resolve_dates()
    vmin, vmax = resolve_temp_range()
    suffix = f"stride{GLOBAL_STRIDE}" if REGION_MODE == "global" else "native"
    out_path = OUT_DIR / f"sst_{REGION_MODE}_{PERIOD_MODE}_{start_date}_{end_date}_step{STEP_DAYS}d_{suffix}.html"

    print(f"데이터 읽는 중: {DATA_PATH} ({REGION_MODE}, {start_date} ~ {end_date}, 간격 {STEP_DAYS}일)")
    sst = load_sst_subset(DATA_PATH, start_date, end_date)
    print(f"불러온 크기: {dict(sst.sizes)}")

    lat_step = float(np.median(np.diff(sst["lat"].values))) if sst.sizes["lat"] > 1 else 0.25
    lon_step = float(np.median(np.diff(sst["lon"].values))) if sst.sizes["lon"] > 1 else 0.25
    bounds = [
        [max(-85.0, float(sst["lat"].min()) - lat_step / 2), max(-180.0, float(sst["lon"].min()) - lon_step / 2)],
        [min(85.0, float(sst["lat"].max()) + lat_step / 2), min(180.0, float(sst["lon"].max()) + lon_step / 2)],
    ]
    view_bounds = [[-60.0, -170.0], [72.0, 170.0]] if REGION_MODE == "global" else bounds
    res_label = f"{lat_step:.2f}°"

    print("프레임 이미지 인코딩 중 (Web Mercator 투영 보정 포함)...")
    dates, sst_imgs, contour_imgs, daily_stats = build_frame_images(
        sst, vmin=vmin, vmax=vmax, bounds=bounds
    )
    html = generate_html(
        bounds=bounds,
        view_bounds=view_bounds,
        dates=dates,
        sst_imgs=sst_imgs,
        contour_imgs=contour_imgs,
        daily_stats=daily_stats,
        start_date=start_date,
        end_date=end_date,
        vmin=vmin,
        vmax=vmax,
        res_label=res_label,
    )
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"HTML 저장 완료: {out_path} ({size_mb:.2f} MB, {len(dates)} 프레임)")


if __name__ == "__main__":
    main()
