"""2024년 한반도 주변 여름철 해수면 온도(SST) 변화 GIF 애니메이션 생성 스크립트."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import xarray as xr

# === 여기서 조건을 바꿔 보세요 ===
START_DATE = "2024-07-01"   # 빠르게 테스트하려면 7월 한 달, 넓히려면 "2024-06-01"
END_DATE = "2024-07-31"     # 여름 전체를 보려면 "2024-09-30"
LAT_RANGE = (30.0, 42.0)    # 위도 범위 (°N)
LON_RANGE = (120.0, 136.0)  # 경도 범위 (°E)
VMIN, VMAX = 15.0, 32.0     # 모든 프레임에 고정할 색 막대 범위 (°C)
FPS = 8                     # 초당 프레임 수 (작을수록 천천히 재생)
SHOW_CONTOUR_25 = False     # True로 바꾸면 25°C 등온선을 검은 선으로 표시
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parents[1] / "data" / "sst.day.mean.2024.nc"
OUT_DIR = BASE_DIR.parents[2] / "outputs"
OUT_PATH = OUT_DIR / f"sst_korea_{START_DATE}_{END_DATE}.gif"


def load_sst_subset(path: Path) -> xr.DataArray:
    """지정한 기간·지역의 SST 데이터만 잘라 메모리로 읽습니다."""
    if not path.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}")

    with xr.open_dataset(path) as ds:
        lat_values = ds["lat"].values
        lat_slice = (
            slice(LAT_RANGE[1], LAT_RANGE[0])
            if lat_values[0] > lat_values[-1]
            else slice(LAT_RANGE[0], LAT_RANGE[1])
        )
        sst = ds["sst"].sel(
            time=slice(START_DATE, END_DATE),
            lat=lat_slice,
            lon=slice(LON_RANGE[0], LON_RANGE[1]),
        ).load()

    if sst.size == 0:
        raise ValueError("선택한 기간/지역에 해당하는 데이터가 없습니다. 범위를 확인하세요.")
    return sst


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print(f"데이터 읽는 중: {DATA_PATH}")
    sst = load_sst_subset(DATA_PATH)
    print(
        f"불러온 크기: {dict(sst.sizes)} "
        f"| 수온 범위: {float(sst.min()):.2f} ~ {float(sst.max()):.2f} °C"
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    cmap = plt.get_cmap("turbo").with_extremes(bad="lightgray")

    first = sst.isel(time=0)
    mesh = ax.pcolormesh(
        sst["lon"],
        sst["lat"],
        first,
        shading="nearest",
        cmap=cmap,
        vmin=VMIN,
        vmax=VMAX,
    )
    fig.colorbar(mesh, ax=ax, label="Sea surface temperature (°C)")
    ax.set(aspect="equal", xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    title = ax.set_title("")

    contour_holder = {"cs": None}

    def update(frame_idx: int):
        frame = sst.isel(time=frame_idx)
        mesh.set_array(frame.values.ravel())

        if SHOW_CONTOUR_25:
            if contour_holder["cs"] is not None:
                contour_holder["cs"].remove()
            contour_holder["cs"] = ax.contour(
                sst["lon"], sst["lat"], frame,
                levels=[25], colors="black", linewidths=1.0,
            )

        date_str = str(frame["time"].values)[:10]
        title.set_text(f"NOAA OISST · {date_str}")
        return mesh, title

    n_frames = sst.sizes["time"]
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 // FPS, blit=False)
    print(f"GIF 저장 중 ({n_frames} 프레임, {FPS} fps): {OUT_PATH}")
    anim.save(OUT_PATH, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print("저장 완료:", OUT_PATH)


if __name__ == "__main__":
    main()
