"""Entry point for the dynamic-resolution RGB/thermal detection project.

Default (no arguments): rebuild the result tables in data/ from the saved study summaries,
check that they reproduce the headline numbers in the report, plot the figures, and write
the numbers and plot data used by the IEEE paper (paper/generated/).
This needs only Python, NumPy and Matplotlib; no datasets or GPU.

  python run.py                 # export + check + plot
  python run.py export          # rebuild data/*.csv from results/processed/
  python run.py check           # verify headline numbers against data/
  python run.py plot            # same as: python result.py
  python run.py paper           # write paper/generated/ (numbers, plot data, table rows)
  python run.py studies         # list the full experiment pipelines
  python run.py study NAME -- ARGS...   # run one full pipeline (needs datasets/hardware)

Full experiments re-run training, evaluation or timing and need the raw datasets, model
checkpoints and (for deployment) a Jetson AGX Orin. Their saved plans record the exact arguments
used; see each study's REPORT.md under results/processed/ and the data links in data/README.md.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from reproduce import check, export_data, paper_data, plots  # noqa: E402

# Full pipelines: name -> (python module, what it does, where its saved report lives)
STUDIES = {
    "train-families": ("experiments.train_families", "Train Faster R-CNN / RetinaNet four-channel detectors on M3FD",
                       "results/processed/heldout_families_20261116/REPORT.md"),
    "train-yolo": ("train_early_fusion", "Train the four-channel YOLO26n early-fusion detector on M3FD",
                   "README.md"),
    "evaluate-families": ("experiments.evaluate_families", "Score the three frozen detectors on the M3FD held-out test",
                          "results/processed/heldout_families_20261116/REPORT.md"),
    "kaist-video": ("experiments.run_kaist_video", "Run one fixed/adaptive policy over a full KAIST sequence",
                    "docs/KAIST_VIDEO_PROTOCOL.md"),
    "kaist-analysis": ("experiments.analyze_long_kaist", "Analyze all 162 KAIST cases (accuracy, drops, latency, energy)",
                       "results/processed/kaist_long_video_20261118/analysis_20261119/REPORT.md"),
    "rgbt-transfer": ("experiments.compare_rgbt_tiny", "Frozen M3FD -> RGBT-Tiny shared-class transfer",
                      "results/processed/rgbt_tiny_comparison_20261123/REPORT.md"),
    "rgbt-detail": ("experiments.evaluate_rgbt_detail", "Larger inputs and tiling on RGBT-Tiny validation",
                    "results/processed/rgbt_detail_20261129/REPORT.md"),
    "platform-cost": ("experiments.matched_platform_cost", "Matched-input Orin vs workstation service and energy",
                      "results/processed/platform_comparison_20261123/REPORT.md"),
    "contention": ("experiments.contention_study", "CPU/GPU contention study (54 cases)",
                   "results/processed/contention_20261129/REPORT.md"),
    "camera-replay": ("experiments.camera_replay_study", "Replay timing on the recorded M364C camera session",
                      "results/processed/camera_replays_20261129/REPORT.md"),
    "dashboard": ("live_dashboard", "Live RGB/thermal dashboard with the resolution controller", "README.md"),
}


def run_default():
    export_data.main()
    print()
    failures = check.main()
    print()
    plots.main()
    paper_data.main()
    return 1 if failures else 0


def list_studies():
    width = max(map(len, STUDIES))
    for name, (module, what, report) in STUDIES.items():
        print(f"{name:<{width}}  {what}\n{'':<{width}}  python -m {module}   (details: {report})")
    return 0


def run_study(name, args):
    if name not in STUDIES:
        raise SystemExit(f"Unknown study '{name}'. Run: python run.py studies")
    module = STUDIES[name][0]
    return subprocess.call([sys.executable, "-m", module, *args], cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="all", choices=["all", "export", "check", "plot", "paper", "studies", "study"])
    p.add_argument("name", nargs="?", help="study name for the 'study' command")
    p.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed to the study (after --)")
    a = p.parse_args()
    if a.command == "all":
        return run_default()
    if a.command == "export":
        export_data.main()
        return 0
    if a.command == "check":
        return 1 if check.main() else 0
    if a.command == "plot":
        plots.main()
        return 0
    if a.command == "paper":
        paper_data.main()
        return 0
    if a.command == "studies":
        return list_studies()
    if not a.name:
        raise SystemExit("Usage: python run.py study NAME -- ARGS...")
    return run_study(a.name, [x for x in a.args if x != "--"])


if __name__ == "__main__":
    sys.exit(main())
