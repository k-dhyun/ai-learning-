"""추론 서버 (stub) — D3~ 단계에서 실제 구현.

설계서 §10 참조. FastAPI 기반 추론 API:
  - POST /predict : SIC 입력 시계열 → N일 후 예측
  - GET  /health  : 서버 상태

⚠️  연구·교육용 데모 목적. 실제 선박 안전 운항을 보장하지 않는다.

의존성(구현 시): fastapi / uvicorn — 미설치 확인 필요.

사용 예 (구현 후):
    uvicorn src.infer:app --reload
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    print("=" * 60)
    print("infer.py — 추론 서버 (STUB)")
    print("=" * 60)
    print()
    print("⚠️  아직 구현되지 않았습니다. D3~ 단계에서 구현 예정:")
    print("   - FastAPI 앱 (POST /predict, GET /health)")
    print("   - 학습된 ConvLSTM 가중치 로드 → 추론")
    print("   - 연구·교육용 면책 고지 포함")
    print()
    print("MVP 웹은 Streamlit(web/app.py)을 우선 사용한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
