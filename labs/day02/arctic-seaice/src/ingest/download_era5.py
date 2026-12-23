"""ERA5 재분석 (기상 입력) 다운로드 스크립트 — D1 작업 2 (Advanced 단계).

⚠️  변수명·해상도·cdsapi 사용법이 지식 기반이며 [확인 필요] 항목이다.
    공식 문서: https://cds.climate.copernicus.eu/ (CDS 레지스트리에서 확인)

의존성: cdsapi  (미설치 — 학생이 직접 설치: pip install cdsapi)
    이 스크립트는 cdsapi 가 없으면 설치 방법을 안내하고 종료한다 (자동 설치 안 함).

인증:
    CDS 계정 가입 후 API 토큰을 ~/.cdsapi 에 저장:
      # ~/.cdsapi  (Windows: %USERPROFILE%\\.cdsapi)
      url: https://cds.climate.copernicus.eu/api
      key: <YOUR-UID>:<YOUR-KEY>
    또는 환경변수 CDSAPI_RC 로 경로 지정.

사용 예:
    python src/ingest/download_era5.py --check                 # 설정·의존성만 확인
    python src/ingest/download_era5.py --start 2014-01-01 --end 2014-01-31
    python src/ingest/download_era5.py --year 2015             # 1년치 (월별 분할 요청)
"""
from __future__ import annotations

import argparse
import calendar
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import get_bbox, load_config, resolve_output_dir  # noqa: E402


def check_cdsapi() -> bool:
    """cdsapi 설치 여부 확인. 없으면 안내 후 False."""
    try:
        import cdsapi  # type: ignore  # noqa: F401
        return True
    except ImportError:
        print("⚠️  cdsapi 가 설치되지 않았습니다.")
        print("   설치 (학생이 직접 — AGENTS.md 사전 허락 규칙):")
        print("     pip install cdsapi")
        print("   설치 후 CDS 계정 토큰을 ~/.cdsapi 에 저장하세요.")
        return False


def check_cds_token() -> bool:
    """CDS 토큰 파일 존재 확인."""
    rc = os.environ.get("CDSAPI_RC")
    if rc:
        return Path(rc).expanduser().exists()
    default = Path.home() / ".cdsapi"
    if default.exists():
        return True
    print("⚠️  CDS 토큰(~/.cdsapi)이 없습니다.")
    print("   https://cds.climate.copernicus.eu/ 에서 가입 후:")
    print("     ~/.cdsapi 에 url: 와 key: 를 저장하세요.")
    return False


def build_request(cfg: dict[str, Any], start: date, end: date) -> dict:
    """cdsapi retrieve() 에 넘길 요청 dict 생성. [확인 필요] — CDS 카탈로그에서 확정."""
    era5 = cfg.get("era5", {})
    bbox = get_bbox(cfg)
    variables = era5.get("variables", ["2m_temperature"])
    # ERA5 area 는 (north, west, south, east) 순서
    area = [bbox["lat_max"], bbox["lon_min"], bbox["lat_min"], bbox["lon_max"]]
    return {
        "product_type": era5.get("product_type", "reanalysis"),
        "variable": variables,
        "year": [str(start.year)],
        "month": [f"{start.month:02d}"],
        "day": [f"{d:02d}" for d in range(start.day, end.day + 1)]
        if start.month == end.month and start.year == end.year
        else [f"{d:02d}" for d in range(1, calendar.monthrange(start.year, start.month)[1] + 1)],
        "time": ["12:00"],  # [확인 필요] 일 집계 vs 시간별 — 카탈로그에서 확인
        "area": area,
        "format": era5.get("format", "netcdf"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ERA5 다운로드 (cdsapi)")
    ap.add_argument("--start", default=None, help="시작일 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="종료일 YYYY-MM-DD")
    ap.add_argument("--year", type=int, default=None, help="연도 지정 (1년치)")
    ap.add_argument("--config", default=None, help="configs/download.yaml 경로")
    ap.add_argument("--check", action="store_true", help="설정·의존성만 확인")
    args = ap.parse_args()

    cfg = load_config(args.config)
    era5 = cfg.get("era5", {})
    if not era5.get("enabled", False):
        print("era5.enabled=false — MVP에서는 비활성 (Advanced 단계에서 활성화).")
        print("configs/download.yaml 에서 era5.enabled: true 로 변경하세요.")
        if not args.check:
            return 0

    print("=== ERA5 설정 확인 ===")
    print(f"dataset: {era5.get('dataset', 'reanalysis')}  [확인 필요]")
    print(f"variables: {era5.get('variables', [])}  [확인 필요]")
    print(f"bbox: {get_bbox(cfg)}")
    print(f"format: {era5.get('format', 'netcdf')}")
    print()

    if args.check:
        print("--check 모드: 의존성·토큰만 확인합니다.")
        ok_api = check_cdsapi()
        ok_token = check_cds_token() if ok_api else False
        print(f"cdsapi 설치: {'OK' if ok_api else 'NG'}")
        print(f"CDS 토큰: {'OK' if ok_token else 'NG'}")
        if ok_api and ok_token:
            print("\n다음 단계: 실제 변수명/해상도를 CDS 레지스트리에서 확인 후")
            print("configs/download.yaml 의 era5.variables 를 갱신하세요. [확인 필요]")
        return 0 if (ok_api and ok_token) else 1

    if not check_cdsapi():
        return 1
    if not check_cds_token():
        return 1

    import cdsapi  # type: ignore

    # 기간 결정
    if args.year:
        start, end = date(args.year, 1, 1), date(args.year, 12, 31)
    elif args.start and args.end:
        start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    else:
        train = cfg.get("periods", {}).get("train", {})
        start = date.fromisoformat(train.get("start", "2014-01-01"))
        end = date.fromisoformat(train.get("end", "2023-12-31"))

    out_dir = resolve_output_dir("era5", cfg)
    print(f"출력 폴더: {out_dir}")
    print(f"기간: {start} ~ {end}")

    # 월별로 분할 요청 (CDS 는 긴 기간 요청 시 거부되는 경우 많음)
    client = cdsapi.Client()
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        month_end = date(cursor.year + (cursor.month == 12),
                         cursor.month % 12 + 1, 1) - timedelta(days=1)
        req_start = max(cursor, start)
        req_end = min(month_end, end)
        dest = out_dir / f"era5_{req_start.year}-{req_start.month:02d}.nc"
        if dest.exists():
            print(f"[skip] {dest.name} 이미 존재")
        else:
            request = build_request(cfg, req_start, req_end)
            print(f"[요청] {req_start} ~ {req_end} → {dest.name}")
            try:
                client.retrieve(
                    "reanalysis-era5-single-levels",  # [확인 필요] dataset 이름
                    request,
                    str(dest),
                )
                print(f"  저장 완료: {dest}")
            except Exception as exc:  # noqa: BLE001
                print(f"  ⚠️  실패: {exc}")
                print("  → CDS 레지스트리에서 dataset/변수명 확인 후 download.yaml 갱신. [확인 필요]")
        cursor = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)

    print("\n완료. 다운로드 파일은 data/raw/era5/ 에 저장됩니다 (Git 제외).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())