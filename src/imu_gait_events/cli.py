"""Command-line interface for demo, download, evaluation, and the combined run path."""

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

    p_demo = sub.add_parser(
        "demo",
        help="Run both detectors on a bundled synthetic thigh IMU (no download).",
    )
    p_demo.add_argument("--figure-dir", type=Path, default=Path("figures"), help="Directory for the demo PNG.")
    p_demo.add_argument(
        "--tolerance-ms",
        type=float,
        default=80.0,
        help="True-positive window around each synthetic reference event (default: 80 ms).",
    )

    args = parser.parse_args(argv)
    data_dir = (
        args.data_dir if getattr(args, "data_dir", None) is not None else default_data_dir()
    )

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

    if args.command == "demo":
        return _run_demo(args.figure_dir, args.tolerance_ms)

    parser.print_help()
    return 1


def _run_demo(figure_dir: Path, tolerance_ms: float) -> int:
    from imu_gait_events.detect import METHOD_LABELS, METHOD_ORDER, detect
    from imu_gait_events.metrics import match_events
    from imu_gait_events.plots import plot_synthetic_demo
    from imu_gait_events.synthetic import gait_like_trial

    acc, fs, ic_times, fc_times = gait_like_trial()
    duration = acc.shape[0] / fs
    print("Synthetic thigh IMU (MIT-licensed, not a recording of a person).")
    print("This is a smoke test of the two detectors, not the Lendt (2025) evaluation in results/.")
    print(
        f"fs={fs:g} Hz, duration={duration:.1f} s, "
        f"{len(ic_times)} reference IC, {len(fc_times)} reference FC, "
        f"tolerance={tolerance_ms:.0f} ms."
    )
    detections = {}
    for method in METHOD_ORDER:
        result = detect(acc, fs, method)
        detections[method] = result
        ic = match_events(result.ic_times, ic_times, tolerance_s=tolerance_ms / 1000.0)
        fc = match_events(result.fc_times, fc_times, tolerance_s=tolerance_ms / 1000.0)
        print(f"  {METHOD_LABELS[method]}")
        print(
            f"    IC  precision={ic.precision:.3f}  recall={ic.recall:.3f}  "
            f"F1={ic.f1:.3f}  MAE={ic.mae_ms:.1f} ms"
        )
        print(
            f"    FC  precision={fc.precision:.3f}  recall={fc.recall:.3f}  "
            f"F1={fc.f1:.3f}  MAE={fc.mae_ms:.1f} ms"
        )
    dest = Path(figure_dir) / "demo_synthetic.png"
    plot_synthetic_demo(acc, fs, ic_times, fc_times, detections, dest)
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
