"""NOAA OISST v2.1 (해수면 온도) 다운로드 스크립트 — D1 작업 2.

동작:
  1. configs/download.yaml 의 noaa_oisst 설정을 읽는다.
  2. 요청한 연도의 일 단위 NetCDF 파일을 data/raw/noaa_oisst/ 에 다운로드한다.
  3. 다운로드 후 netCDF4/xarray 로 열어 변수·차원을 출력해 무결성을 확인한다.

⚠️  URL 은 지식 기반이며 [확인 필요] 항목이다.
    공식 페이지: https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html
    다운로드 실패 시 위 페이지에서 실제 파일 경로를 확인해
    configs/download.yaml 의 noaa_oisst.base_url 을 갱신할 것.

의존성: 표준 라이브러리(urllib) + netCDF4 또는 xarray (검증용, 선택).
    추가 설치 불필요 — .venv 에 netcdf4/xarray 이미 확인됨.

사용 예:
    python src/ingest/download_noaa_oisst.py --years 2022-2023
    python src/ingest/download_noaa_oisst.py --years 2020 --check   # URL만 확인
    python src/ingest/download_noaa_oisst.py --years 2022-2026 --force
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# 같은 폴더의 _config 모듈 사용 (스크립트 직접 실행 대비)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import load_config, resolve_output_dir  # noqa: E402

# NOAA PSL 일 단위 SST 및 sea ice concentration 파일
FILENAME_TEMPLATES = {
    "sst": "sst.day.mean.{year}.nc",
    "icec": "icec.day.mean.{year}.nc",
}


def parse_years(spec: str) -> list[int]:
    """'2014-2016' 또는 '2014,2016,2020' 형태를 연도 리스트로 변환."""
    years: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            years.extend(range(int(a), int(b) + 1))
        elif part:
            years.append(int(part))
    return sorted(set(years))


def build_candidate_urls(base_url: str, year: int, variable: str) -> list[str]:
    """NOAA PSL THREDDS HTTPServer의 연별 NetCDF URL."""
    fname = FILENAME_TEMPLATES[variable].format(year=year)
    return [f"{base_url.rstrip('/')}/{fname}"]


def download_file(url: str, dest: Path, max_retries: int, backoff: int) -> bool:
    """URL → dest 다운로드. 재시도 포함. 성공 시 True."""
    req = urllib.request.Request(url, headers={"User-Agent": "arctic-seaice-capstone/0.1"})
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".partial")
                done = 0
                with tmp.open("wb") as fh:
                    while chunk := resp.read(1 << 20):  # 1 MiB 청크
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = done * 100 // total
                            print(f"\r  [{pct:3d}%] {done/1e6:.1f} MB", end="", flush=True)
                print()
                tmp.replace(dest)
                return True
        except urllib.error.HTTPError as exc:
            print(f"  시도 {attempt}/{max_retries}: HTTP {exc.code} — {url}")
            if exc.code in (401, 403, 404):
                return False  # 인증/없음 — 재시도 무의미
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  시도 {attempt}/{max_retries}: {exc}")
        if attempt < max_retries:
            time.sleep(backoff * attempt)
    return False


def verify_netcdf(path: Path) -> None:
    """다운로드 파일이 유효한 NetCDF인지 열고 요약 출력 (선택적 검증)."""
    try:
        import xarray as xr
    except ImportError:
        print("  (xarray 없음 — 무결성 검증 생략)")
        return
    try:
        with xr.open_dataset(path) as ds:
            print(f"  검증 OK: vars={list(ds.data_vars)}, dims={dict(ds.sizes)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ⚠️  검증 실패 (파일이 NetCDF 아님?): {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="NOAA OISST v2.1 다운로드")
    ap.add_argument("--years", default="2022-2026",
                    help="다운로드 연도 (예: '2022-2026' 또는 '2022,2024')")
    ap.add_argument("--variables", default="sst,icec",
                    help="다운로드 변수: sst, icec 또는 둘 다 (기본값: sst,icec)")
    ap.add_argument("--config", default=None, help="configs/download.yaml 경로")
    ap.add_argument("--check", action="store_true",
                    help="다운로드하지 않고 후보 URL만 출력 (접근 확인용)")
    ap.add_argument("--force", action="store_true", help="기존 파일 덮어쓰기")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src_cfg = cfg.get("noaa_oisst", {})
    if not src_cfg.get("enabled", True):
        print("noaa_oisst.enabled=false — 설정에서 활성화하세요.")
        return 0

    base_url = src_cfg.get("base_url", "")
    if not base_url:
        print("⚠️  noaa_oisst.base_url 이 비어 있습니다. configs/download.yaml 을 확인하세요.")
        return 1

    out_dir = resolve_output_dir("noaa_oisst", cfg)
    max_retries = int(cfg.get("output", {}).get("max_retries", 3))
    backoff = int(cfg.get("output", {}).get("retry_backoff_sec", 5))

    years = parse_years(args.years)
    variables = [v.strip() for v in args.variables.split(",") if v.strip()]
    unknown = sorted(set(variables) - set(FILENAME_TEMPLATES))
    if unknown or not variables:
        print(f"잘못된 변수: {unknown or args.variables}; sst,icec 중 선택하세요.")
        return 2
    print(f"출력 폴더: {out_dir}")
    print(f"대상 연도: {years}")
    print(f"변수: {variables}")
    print(f"기본 URL: {base_url}")
    print()

    if args.check:
        for y in years:
            for variable in variables:
                print(f"  [candidate] {build_candidate_urls(base_url, y, variable)[0]}")
        print("\n--check 모드: 다운로드하지 않음. 브라우저/curl 로 위 URL 접근을 확인하세요.")
        return 0

    ok, fail, skip = 0, 0, 0
    for y in years:
        for variable in variables:
            dest = out_dir / FILENAME_TEMPLATES[variable].format(year=y)
            if dest.exists() and not args.force:
                print(f"[skip] {dest.name} 이미 존재 (덮어쓰려면 --force)")
                skip += 1
                continue
            print(f"[{dest.name}] 다운로드 시도...")
            url = build_candidate_urls(base_url, y, variable)[0]
            print(f"  URL: {url}")
            if download_file(url, dest, max_retries, backoff):
                verify_netcdf(dest)
                ok += 1
            else:
                fail += 1
                print(f"  ⚠️  다운로드 실패: {url}")

    print(f"\n완료: 성공 {ok}, 실패 {fail}, 건너뜀 {skip}")
    if fail:
        print("⚠️  일부 실패 — D1 완료 기준(최소 1개 파일 다운로드 성공)을 위해")
        print("   네트워크 연결 및 NOAA THREDDS 파일 URL을 확인하세요.")
    return 0 if ok > 0 or skip > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
