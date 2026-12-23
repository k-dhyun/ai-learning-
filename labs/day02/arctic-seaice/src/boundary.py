"""해빙 경계·면적·이동 계산 (stub) — D2~ 단계에서 실제 구현.

설계서 §8·§9 참조:
  - 해빙 경계: SIC 15% 등치선 (contour) 추출
  - 면적: 극투사(EASE-Grid) 기준 해빙 면적 (위경도 면적 왜 보정 필요)
  - 이동: 전일 대비 경계 변위 (IIEE 계산의 기초)

⚠️  EPSG 코드(EASE-Grid·stereographic)는 [확인 필요] — epsg.io 에서 확정.
    면적 계산은 극투사 변환 후 수행 (위경도 직접 면적 계산 금지).

의존성(구현 시): geopandas / shapely / pyproj — 미설치 확인 필요.

사용 예 (구현 후):
    python src/boundary.py --sic data/processed/sic_2024.nc
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description="해빙 경계·면적 계산 (stub)")
    ap.add_argument("--sic", default=None, help="전처리된 SIC 파일 경로")
    ap.add_argument("--threshold", type=float, default=15.0,
                    help="해빙 경계 SIC 임계값 (%) — 기본 15%%")
    args = ap.parse_args()

    print("=" * 60)
    print("boundary.py — 해빙 경계·면적 (STUB)")
    print("=" * 60)
    print(f"SIC 입력: {args.sic or '(미지정)'}")
    print(f"임계값:   {args.threshold}% SIC")
    print()
    print("⚠️  아직 구현되지 않았습니다. D2~ 단계에서 구현 예정:")
    print("   - 15% SIC 등치선 추출 (scikit-image / contour)")
    print("   - 극투사 변환 후 해빙 면적 계산 (pyproj)")
    print("   - 전일 대비 경계 변위 → IIEE 입력")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
