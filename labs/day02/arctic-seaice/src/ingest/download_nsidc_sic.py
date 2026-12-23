"""NSIDC 해빙 농도(SIC) 다운로드 스크립트 — D1 작업 2.

⚠️  제품·URL 이 지식 기반이며 [확인 필요] 항목이다.
    - Sea Ice Index V3 (nsidc-0051): https://nsidc.org/data/seaice_index
    - EUMETSAT OSI SAF:              https://osi-saf.eumetsat.int/
    실제 제품/경로를 확인해 configs/download.yaml 의 nsidc_sic 를 갱신할 것.

인증:
    NSIDC 는 Earthdata 로그인 필요 (https://urs.earthdata.nasa.gov/ 가입).
    이 스크립트는 다음 순서로 자격 증명을 찾는다:
      1. 환경변수 EARTHDATA_USER + EARTHDATA_TOKEN
      2. ~/.netrc 의 nsidc.org / n5eil01u.ecs.nsidc.org 항목
    자격 증명이 없으면 안내 메시지와 함께 --check 모드로 URL 만 출력한다.

의존성: 표준 라이브러리(urllib) + netCDF4 또는 xarray (검증용, 선택).

사용 예:
    python src/ingest/download_nsidc_sic.py --check
    python src/ingest/download_nsidc_sic.py --start 2014-01-01 --end 2014-01-31
"""
from __future__ import annotations

import argparse
import base64
import getpass
import netrc
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import load_config, resolve_output_dir  # noqa: E402


def get_earthdata_credentials() -> tuple[str, str] | None:
    """Earthdata 자격 증명 반환 (user, token). 없으면 None."""
    user = os.environ.get("EARTHDATA_USER")
    token = os.environ.get("EARTHDATA_TOKEN")
    if user and token:
        return user, token
    # ~/.netrc 시도
    try:
        ni = netrc.netrc()
        for host in ("n5eil01u.ecs.nsidc.org", "nsidc.org", "urs.earthdata.nasa.gov"):
            auth = ni.authenticators(host)
            if auth and auth[0] and auth[2]:
                return auth[0], auth[2]
    except (FileNotFoundError, netrc.NetrcParseError):
        pass
    return None


def build_date_urls(base_url: str, start: date, end: date) -> list[str]:
    """일 단위 SIC 파일 후보 URL 생성.

    ⚠️  경로 패턴은 [확인 필요]. Sea Ice Index V3 일 단위 그리드는
        연도별 폴더 + 일 단위 파일 형태인 경우가 많다.
        실제 패턴 확인 후 이 함수와 download.yaml 을 갱신할 것.
    """
    urls: list[str] = []
    base = base_url.rstrip("/")
    d = start
    while d <= end:
        # 후보 1: 연도 폴더 / 일 단위 파일 (일반적 패턴)
        urls.append(f"{base}/{d.year}/sic_day_{d.isoformat()}.nc")
        # 후보 2: 월 단위 파일 (일 단위 대체)
        urls.append(f"{base}/{d.year}/sic_month_{d.year}-{d.month:02d}.nc")
        d += timedelta(days=1)
    # 중복 제거 (순서 유지)
    seen: set[str] = set()
    unique: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    return unique


def download_with_auth(url: str, dest: Path, creds: tuple[str, str] | None,
                       max_retries: int, backoff: int) -> bool:
    """인증 헤더 포함 다운로드. 성공 시 True."""
    headers = {"User-Agent": "arctic-seaice-capstone/0.1"}
    if creds:
        user, token = creds
        basic = base64.b64encode(f"{user}:{token}".encode()).decode()
        headers["Authorization"] = f"Basic {basic}"

    req = urllib.request.Request(url, headers=headers)
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".partial")
                done = 0
                with tmp.open("wb") as fh:
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  [{done*100//total:3d}%] {done/1e6:.1f} MB",
                                  end="", flush=True)
                print()
                tmp.replace(dest)
                return True
        except urllib.error.HTTPError as exc:
            print(f"  시도 {attempt}/{max_retries}: HTTP {exc.code} — {url}")
            if exc.code in (401, 403):
                print("  → Earthdata 인증 실패. EARTHDATA_USER/EARTHDATA_TOKEN 또는 ~/.netrc 확인.")
                return False
            if exc.code == 404:
                return False  # 경로 패턴이 다를 가능성 — 다음 후보로
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  시도 {attempt}/{max_retries}: {exc}")
        if attempt < max_retries:
            time.sleep(backoff * attempt)
    return False


def verify_netcdf(path: Path) -> None:
    try:
        import xarray as xr
    except ImportError:
        print("  (xarray 없음 — 검증 생략)")
        return
    try:
        with xr.open_dataset(path) as ds:
            print(f"  검증 OK: vars={list(ds.data_vars)}, dims={dict(ds.sizes)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ⚠️  검증 실패 (NetCDF 아님?): {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="NSIDC SIC 다운로드")
    ap.add_argument("--start", default=None, help="시작일 YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="종료일 YYYY-MM-DD")
    ap.add_argument("--config", default=None, help="configs/download.yaml 경로")
    ap.add_argument("--check", action="store_true", help="URL 만 출력 (다운로드 안 함)")
    ap.add_argument("--force", action="store_true", help="기존 파일 덮어쓰기")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src_cfg = cfg.get("nsidc_sic", {})
    if not src_cfg.get("enabled", True):
        print("nsidc_sic.enabled=false — 설정에서 활성화하세요.")
        return 0

    base_url = src_cfg.get("base_url", "")
    if not base_url:
        print("⚠️  nsidc_sic.base_url 이 비어 있습니다. configs/download.yaml 을 확인하세요.")
        return 1

    # 기간 결정: 인자 > 설정 periods.train
    if args.start and args.end:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
    else:
        train = cfg.get("periods", {}).get("train", {})
        start = date.fromisoformat(train.get("start", "2014-01-01"))
        end = date.fromisoformat(train.get("end", "2023-12-31"))

    out_dir = resolve_output_dir("nsidc_sic", cfg)
    max_retries = int(cfg.get("output", {}).get("max_retries", 3))
    backoff = int(cfg.get("output", {}).get("retry_backoff_sec", 5))

    creds = get_earthdata_credentials()
    print(f"출력 폴더: {out_dir}")
    print(f"기간: {start} ~ {end}")
    print(f"기본 URL: {base_url}  [확인 필요 — NSIDC 공식 페이지에서 재확인]")
    print(f"인증: {'Earthdata 자격 증명 발견' if creds else '⚠️  Earthdata 자격 증명 없음 (아래 참고)'}")
    print()

    if not creds and not args.check:
        print("Earthdata 가입: https://urs.earthdata.nasa.gov/")
        print("자격 증명 설정 방법:")
        print("  1) 환경변수:  set EARTHDATA_USER=<아이디> & set EARTHDATA_TOKEN=<암호>")
        print("  2) ~/.netrc:  machine n5eil01u.ecs.nsidc.org login <아이디> password <암호>")
        print("   (Windows: %USERPROFILE%\\_netrc)")
        print()
        print("--check 모드로 URL 패턴만 먼저 확인하세요.")
        return 1

    urls = build_date_urls(base_url, start, end)
    if args.check:
        print(f"후보 URL {len(urls)}개 (일 단위 + 월 단위):")
        for u in urls[:20]:
            print(f"  [candidate] {u}")
        if len(urls) > 20:
            print(f"  ... 외 {len(urls)-20}개")
        print("\n--check 모드: 다운로드하지 않음. 브라우저로 위 URL 접근을 확인하세요.")
        print("⚠️  경로 패턴이 실제 NSIDC 구조와 다를 수 있습니다. [확인 필요]")
        return 0

    ok, fail = 0, 0
    # 일 단위로 시도 (후보 URL 중 하나라도 성공하면 다음 날로)
    d = start
    while d <= end:
        day_urls = [u for u in urls if f"sic_day_{d.isoformat()}" in u or
                    f"sic_month_{d.year}-{d.month:02d}" in u]
        # 해당 날짜의 파일명 결정
        dest_day = out_dir / f"sic_day_{d.isoformat()}.nc"
        if dest_day.exists() and not args.force:
            print(f"[skip] {d}: 이미 존재")
            d += timedelta(days=1)
            continue
        print(f"[{d}] 시도...")
        success = False
        for url in day_urls:
            if download_with_auth(url, dest_day, creds, max_retries, backoff):
                success = True
                break
        if success:
            verify_netcdf(dest_day)
            ok += 1
        else:
            fail += 1
        d += timedelta(days=1)

    print(f"\n완료: 성공 {ok}, 실패 {fail}")
    if fail:
        print("⚠️  실패 시: NSIDC 공식 페이지에서 실제 제품/경로를 확인하고")
        print("   configs/download.yaml 의 nsidc_sic.base_url 과 build_date_urls() 를 갱신하세요.")
        print("   보유 SIC(work/labs/day02/seaice_cells.csv)는 inspect_data.py 로 먼저 분석하세요.")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())