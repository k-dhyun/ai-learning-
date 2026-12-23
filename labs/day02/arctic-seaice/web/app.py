"""Generate and open the local, dependency-free HTML experiment dashboard."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from build_dashboard import build


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path,
                        default=root / "experiments" / "convlstm_2022_2025" / "metrics.json")
    parser.add_argument("--no-open", action="store_true", help="생성만 하고 브라우저를 열지 않음")
    args = parser.parse_args()
    metrics_path = args.metrics if args.metrics.is_absolute() else root / args.metrics
    output = Path(__file__).with_name("dashboard.html")
    if not metrics_path.is_file():
        print(f"평가 결과가 없습니다: {metrics_path}", file=sys.stderr)
        return 1
    build(metrics_path, output)
    print(f"대시보드 생성: {output}")
    if not args.no_open:
        webbrowser.open(output.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
