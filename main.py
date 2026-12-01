"""Entry point for PSATSim (Python + Flet / Flutter Material 3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from psatsim.ui import run_app


def main() -> None:
    parser = argparse.ArgumentParser(description="PSATSim: Interactive Superscalar Power & Performance Simulator")
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run in a web browser instead of the native Flutter desktop window.",
    )
    args, _ = parser.parse_known_args()
    run_app(base_dir=Path(__file__).resolve().parent, web=args.web)


if __name__ == "__main__":
    main()
