"""보유 데이터 인스펙트 — D1 작업 1 (가장 중요).

`work/labs/`에 있는 보유 데이터(OISST NetCDF, SIC CSV, 부산 SST CSV)의
차원·좌표·변수명·단위·시간 간격·공간 범위를 분석하고,
스키마 보고서를 `experiments/inventory_report.md` 에 생성한다.

이 결과가 D1 완료 기준의 "보유 데이터 스키마 문서화"이다.

⚠️  원본은 읽기 전용이다. 이 스크립트는 어떤 파일도 수정·이동하지 않는다.
    (AGENTS.md: 원본 보존)

의존성: xarray + netcdf4 (NetCDF), pandas (CSV) — .venv 에 이미 확인됨.

사용 예:
    python src/ingest/inspect_data.py
    python src/ingest/inspect_data.py --base ../work/labs
    python src/ingest/inspect_data.py --no-report   # 콘솔만
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import REPO_ROOT  # noqa: E402

# 기본 보유 데이터 위치: 저장소의 형제 폴더 work/labs/
DEFAULT_BASE = REPO_ROOT.parent / "work" / "labs"

# 분석 대상 파일 (상대 경로, base 기준)
TARGET_FILES = [
    "data/sst.day.mean.2024.nc",
    "data/sst.day.mean.2025.nc",
    "data/sst.day.mean.2026.nc",
    "day02/seaice_cells.csv",
    "day02/busan_sst_grids.csv",
]


def _fmt_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def inspect_netcdf(path: Path) -> dict[str, Any]:
    """NetCDF 파일 1개의 스키마를 dict 로 반환."""
    import xarray as xr

    info: dict[str, Any] = {"path": str(path), "kind": "netcdf",
                            "size": _fmt_size(path.stat().st_size)}
    try:
        with xr.open_dataset(path) as ds:
            info["dims"] = {k: int(v) for k, v in ds.sizes.items()}
            info["coords"] = list(ds.coords)
            info["data_vars"] = list(ds.data_vars)
            # 변수별 단위·차원
            var_meta: dict[str, dict[str, Any]] = {}
            for name in ds.data_vars:
                da = ds[name]
                var_meta[name] = {
                    "dims": list(da.dims),
                    "units": str(da.attrs.get("units", "")),
                    "long_name": str(da.attrs.get("long_name", "")),
                }
            info["var_meta"] = var_meta
            # 시간 범위 (time 차원이 있을 때)
            for tname in ("time", "ocean_time", "valid_time"):
                if tname in ds.coords:
                    tc = ds[tname]
                    try:
                        info["time_range"] = [str(tc.values.min()), str(tc.values.max())]
                        info["time_n"] = int(tc.size)
                    except Exception:  # noqa: BLE001
                        pass
                    break
            # 공간 범위 (위경도 좌표)
            for lat in ("lat", "latitude", "y"):
                if lat in ds.coords:
                    lc = ds[lat]
                    info["lat_range"] = [float(lc.values.min()), float(lc.values.max())]
                    break
            for lon in ("lon", "longitude", "x"):
                if lon in ds.coords:
                    lc = ds[lon]
                    info["lon_range"] = [float(lc.values.min()), float(lc.values.max())]
                    break
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
    return info


def inspect_csv(path: Path, nrows_sample: int = 5) -> dict[str, Any]:
    """CSV 파일의 스키마를 dict 로 반환 (전체 로드는 회피, head 로 샘플)."""
    import pandas as pd

    info: dict[str, Any] = {"path": str(path), "kind": "csv",
                            "size": _fmt_size(path.stat().st_size)}
    try:
        df = pd.read_csv(path)
        info["n_rows"] = int(len(df))
        info["n_cols"] = int(len(df.columns))
        info["columns"] = {c: str(df[c].dtype) for c in df.columns}
        info["sample"] = df.head(nrows_sample).to_dict(orient="records")
        # date 컬럼이 있으면 범위 계산
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        if date_col:
            try:
                parsed = pd.to_datetime(df[date_col], errors="coerce")
                info["date_col"] = date_col
                info["date_range"] = [str(parsed.min()), str(parsed.max())]
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
    return info


def render_report(results: list[dict[str, Any]], base: Path) -> str:
    """인스펙트 결과를 마크다운 보고서 문자열로 변환."""
    lines: list[str] = []
    lines.append("# 보유 데이터 인스펙트 보고서 (D1 작업 1)")
    lines.append("")
    lines.append(f"- 생성 시각: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- 스캔 폴더: `{base}`")
    lines.append(f"- 파일 수: {len(results)}")
    lines.append("")
    lines.append("> 원본은 읽기 전용으로 분석했다. 이 보고서는 스키마 문서화 목적이다.")
    lines.append("")

    for r in results:
        lines.append(f"## `{Path(r['path']).name}`")
        lines.append("")
        lines.append(f"- 종류: {r['kind']}  /  크기: {r['size']}")
        if "error" in r:
            lines.append(f"- ⚠️  오류: `{r['error']}`")
            lines.append("")
            continue
        if r["kind"] == "netcdf":
            lines.append(f"- 차원: `{r.get('dims', {})}`")
            lines.append(f"- 좌표: {r.get('coords', [])}")
            lines.append(f"- 데이터 변수: {r.get('data_vars', [])}")
            if "time_range" in r:
                lines.append(f"- 시간 범위: {r['time_range']}  (개수: {r.get('time_n', '?')})")
            if "lat_range" in r:
                lines.append(f"- 위도 범위: {r['lat_range']}")
            if "lon_range" in r:
                lines.append(f"- 경도 범위: {r['lon_range']}")
            lines.append("- 변수 메타:")
            for vname, meta in r.get("var_meta", {}).items():
                lines.append(f"  - `{vname}`: dims={meta['dims']}, "
                             f"units={meta['units'] or '(없음)'}, "
                             f"long_name={meta['long_name'] or '(없음)'}")
        else:  # csv
            lines.append(f"- 행×열: {r.get('n_rows', '?')} × {r.get('n_cols', '?')}")
            lines.append("- 컬럼(이름: dtype):")
            for c, dt in r.get("columns", {}).items():
                lines.append(f"  - `{c}`: {dt}")
            if "date_range" in r:
                lines.append(f"- 날짜 컬럼 `{r['date_col']}` 범위: {r['date_range']}")
            lines.append("- 샘플 행 (앞 5개):")
            for row in r.get("sample", []):
                lines.append(f"  - {row}")
        lines.append("")

    lines.append("## 다음 단계")
    lines.append("")
    lines.append("1. SIC CSV(`seaice_cells.csv`)의 `row/column` → 위경도 매핑 규칙 확정.")
    lines.append("2. `concentration_raw`의 단위(0~1 vs 0~100%)와 `qa_flag` 의미 확인.")
    lines.append("3. OISST NetCDF의 변수명·단위를 전처리 파이프라인(`src/preprocess/`)에 반영.")
    lines.append("4. 2025 공백(보유 SST 2024·2026 사이)을 보간하지 않는지 재확인 (설계서 §4.2).")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="보유 데이터 인스펙트 (D1 작업 1)")
    ap.add_argument("--base", default=str(DEFAULT_BASE),
                    help=f"보유 데이터 폴더 (기본: {DEFAULT_BASE})")
    ap.add_argument("--no-report", action="store_true",
                    help="마크다운 보고서 파일 생성 생략 (콘솔만)")
    ap.add_argument("--report-path", default=None,
                    help="보고서 경로 (기본: experiments/inventory_report.md)")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    if not base.exists():
        print(f"⚠️  폴더를 찾을 수 없습니다: {base}")
        print("   --base 로 보유 데이터 경로를 지정하세요. (예: ../work/labs)")
        return 1

    print(f"스캔 폴더: {base}")
    print(f"대상 파일 {len(TARGET_FILES)}개 분석 시작...\n")

    results: list[dict[str, Any]] = []
    for rel in TARGET_FILES:
        p = base / rel
        if not p.exists():
            print(f"[missing] {rel}")
            results.append({"path": str(p), "kind": "?", "size": "-",
                            "error": "파일 없음"})
            continue
        print(f"[scan] {rel} ...", end=" ", flush=True)
        if p.suffix.lower() == ".nc":
            r = inspect_netcdf(p)
        else:
            r = inspect_csv(p)
        results.append(r)
        print("OK" if "error" not in r else f"오류: {r['error']}")

    # 콘솔 요약
    print("\n" + "=" * 60)
    print("요약")
    print("=" * 60)
    for r in results:
        name = Path(r["path"]).name
        if "error" in r:
            print(f"  {name}: ⚠️  {r['error']}")
        elif r["kind"] == "netcdf":
            print(f"  {name}: netcdf, vars={r.get('data_vars', [])}, "
                  f"dims={r.get('dims', {})}")
        else:
            print(f"  {name}: csv, {r.get('n_rows', '?')}행, "
                  f"cols={list(r.get('columns', {}).keys())}")

    # 보고서 생성
    if not args.no_report:
        report_path = (Path(args.report_path) if args.report_path
                       else REPO_ROOT / "experiments" / "inventory_report.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(results, base), encoding="utf-8")
        print(f"\n보고서 저장: {report_path}")
        print("→ 이 파일을 커밋하면 D1 '보유 데이터 스키마 문서화' 완료이다.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
