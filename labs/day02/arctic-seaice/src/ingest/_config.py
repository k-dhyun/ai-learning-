"""공통 설정 로더 — configs/download.yaml 을 읽어 dict 로 반환.

모든 ingest 스크립트가 이 모듈을 통해 설정을 읽는다.
설정 파일이 없거나 YAML 파싱 실패 시 명확한 오류를 낸다.

의존성: pyyaml  (미설치 시: pip install pyyaml — 학생이 직접 설치)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# 저장소 루트 = 이 파일의 3단계 위 (src/ingest/_config.py -> arctic-seaice/)
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "download.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """configs/download.yaml 을 읽어 dict 로 반환한다.

    Args:
        path: 설정 파일 경로. None 이면 기본값 configs/download.yaml.

    Returns:
        파싱된 설정 dict.

    Raises:
        FileNotFoundError: 설정 파일이 없을 때.
        ImportError: pyyaml 이 설치되지 않았을 때.
        ValueError: YAML 최상위가 dict 가 아닐 때.
    """
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyyaml 이 설치되지 않았습니다. 설치: pip install pyyaml "
            "(설치는 학생이 직접 수행 — AGENTS.md 사전 허락 규칙)"
        ) from exc

    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"설정이 dict 가 아닙니다: {cfg_path}")

    return data


def resolve_output_dir(subdir_key: str, cfg: dict[str, Any]) -> Path:
    """output.subdirs.<subdir_key> 경로를 절대 Path 로 반환하고 생성한다."""
    out = cfg.get("output", {})
    rel = out.get("subdirs", {}).get(subdir_key)
    if rel is None:
        # fallback: output.raw_dir/<subdir_key>
        rel = Path(out.get("raw_dir", "data/raw")) / subdir_key
    path = (REPO_ROOT / rel).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_bbox(cfg: dict[str, Any]) -> dict[str, float]:
    """region.bbox 를 dict 로 반환 (lat_min/max, lon_min/max)."""
    bbox = cfg.get("region", {}).get("bbox", {})
    return {
        "lat_min": float(bbox.get("lat_min", 60.0)),
        "lat_max": float(bbox.get("lat_max", 90.0)),
        "lon_min": float(bbox.get("lon_min", -180.0)),
        "lon_max": float(bbox.get("lon_max", 180.0)),
    }