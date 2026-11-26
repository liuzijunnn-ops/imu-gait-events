"""Command-line interface for download, evaluation, and the combined run path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from imu_gait_events import __version__
from imu_gait_events.data import default_data_dir, download_dataset


def _add_data_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for the extracted dataset (default: ./data/raw, or $IMU_GAIT_EVENTS_DATA).",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="imu-gait-events",
        description=(
            "Detect heel strike (IC) and toe-off (FC) from a thigh-worn IMU "
            "and evaluate two published methods on the Lendt (2025) public dataset."
        ),
    )
    parser.add_argument("--version", action="version", version=f"imu-gait-events {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download and extract the Lendt (2025) Zenodo dataset.")
    _add_data_dir(p_dl)
    p_dl.add_argument("--force", action="store_true", help="Re-download even if the data already exist.")

    p_ev = sub.add_parser("evaluate", help="Run both detectors and write tables and figures.")
    _add_data_dir(p_ev)
    p_ev.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV / Markdown tables.")
    p_ev.add_argument("--figure-dir", type=Path, default=Path("figures"), help="Directory for PNG figures.")
    p_ev.add_argument(
        "--tolerance-ms",
        type=float,
        default=60.0,
        help="True-positive window around each reference event (default: 60 ms).",
    )

    p_run = sub.add_parser("run", help="Download the dataset if needed, then evaluate.")
    _add_data_dir(p_run)
    p_run.add_argument("--output-dir", type=Path, default=Path("results"))
    p_run.add_argument("--figure-dir", type=Path, default=Path("figures"))
    p_run.add_argument("--tolerance-ms", type=float, default=60.0)
    p_run.add_argument("--force-download", action="store_true")

    args = parser.parse_args(argv)
    data_dir = args.data_dir if args.data_dir is not None else default_data_dir()

    if args.command == "download":
        path = download_dataset(data_dir, force=args.force)
        print(f"Dataset ready at {path}")
        return 0

    if args.command in {"evaluate", "run"}:
        if args.command == "run":
            download_dataset(data_dir, force=args.force_download)
        from imu_gait_events.evaluate import run_evaluation

        run_evaluation(
            data_dir,
            args.output_dir,
            args.figure_dir,
            tolerance_s=args.tolerance_ms / 1000.0,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
