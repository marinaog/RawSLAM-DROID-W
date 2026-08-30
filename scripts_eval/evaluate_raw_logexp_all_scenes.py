"""
Evaluate every raw_logexp run (raw_logexp, raw_logexp_2, raw_logexp_3, ...)
across all scenes under Outputs/rawslam, and report the mean rendering
quality metrics (psnr, psnr_raw, psnr_mu, ssim, depth_l1) per scene and
overall.

By default, a run is only re-rendered if it has no cached
`posthoc_render_metrics.json` yet (e.g. produced by a previous invocation of
this script or of evaluate_rendering.py); runs that already have one are
read straight from disk. This means that after deleting some run
directories, the aggregate can be rebuilt over whatever remains without
re-rendering anything, by just re-running this script. Pass --force to
ignore the cache and re-render every run.

Usage:
    python scripts_eval/evaluate_raw_logexp_all_scenes.py
    python scripts_eval/evaluate_raw_logexp_all_scenes.py --base_dir Outputs/rawslam --stride 5
    python scripts_eval/evaluate_raw_logexp_all_scenes.py --force
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from evaluate_rendering import evaluate_run, is_run_dir, save_results  # noqa: E402

RAW_LOGEXP_RE = re.compile(r"^raw_logexp(_\d+)?$")
METRIC_KEYS = ["mean_psnr", "mean_psnr_raw", "mean_psnr_mu", "mean_ssim", "depth_l1"]


def find_raw_logexp_runs(base_dir: str):
    """Map scene_name -> list of raw_logexp run directories found under base_dir."""
    scene_runs = {}
    for scene_name in sorted(os.listdir(base_dir)):
        scene_dir = os.path.join(base_dir, scene_name, scene_name)
        if not os.path.isdir(scene_dir):
            continue
        runs = []
        for entry in sorted(os.listdir(scene_dir)):
            run_dir = os.path.join(scene_dir, entry)
            if RAW_LOGEXP_RE.match(entry) and os.path.isdir(run_dir) and is_run_dir(run_dir):
                runs.append(run_dir)
        if runs:
            scene_runs[scene_name] = runs
    return scene_runs


def load_cached_summary(run_dir: str):
    cache_path = os.path.join(run_dir, "posthoc_render_metrics.json")
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, "r") as f:
        return json.load(f)


def mean_of(summaries, key):
    vals = [s[key] for s in summaries if s.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def print_table(rows_by_label, overall_row):
    header = f"{'scene':>15} | {'#runs':>5} | " + " | ".join(f"{k:>13}" for k in METRIC_KEYS)
    print(header)
    print("-" * len(header))
    for label, s in rows_by_label.items():
        vals = " | ".join(
            f"{s[k]:>13.4f}" if s[k] is not None else f"{'':>13}" for k in METRIC_KEYS
        )
        print(f"{label:>15} | {s['num_runs']:>5} | {vals}")
    print("-" * len(header))
    vals = " | ".join(
        f"{overall_row[k]:>13.4f}" if overall_row[k] is not None else f"{'':>13}" for k in METRIC_KEYS
    )
    print(f"{'OVERALL':>15} | {overall_row['num_runs']:>5} | {vals}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate all raw_logexp runs across scenes under Outputs/rawslam and average the metrics."
    )
    parser.add_argument("--base_dir", type=str, default="Outputs/rawslam")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth keyframe (speeds up large scenes).")
    parser.add_argument(
        "--force", action="store_true",
        help="Ignore cached posthoc_render_metrics.json files and re-render every run.",
    )
    args = parser.parse_args()

    scene_runs = find_raw_logexp_runs(args.base_dir)
    if not scene_runs:
        print(f"No raw_logexp runs found under {args.base_dir}")
        return

    per_scene_summary = {}
    all_run_summaries = []

    for scene_name, run_dirs in scene_runs.items():
        run_summaries = []
        for run_dir in run_dirs:
            cached = None if args.force else load_cached_summary(run_dir)
            if cached is not None:
                print(f"\n=== {scene_name}: {os.path.relpath(run_dir)} (cached) ===")
                summary = cached
            else:
                print(f"\n=== {scene_name}: {os.path.relpath(run_dir)} ===")
                try:
                    summary, rows = evaluate_run(run_dir, device=args.device, stride=args.stride)
                except Exception as e:
                    print(f"Failed to evaluate {run_dir}: {e}")
                    continue
                save_results(run_dir, summary, rows)
            run_summaries.append(summary)
            all_run_summaries.append(summary)

        if run_summaries:
            per_scene_summary[scene_name] = {
                "num_runs": len(run_summaries),
                "run_dirs": [os.path.relpath(r) for r in run_dirs],
                **{key: mean_of(run_summaries, key) for key in METRIC_KEYS},
            }

    overall_summary = {
        "num_scenes": len(per_scene_summary),
        "num_runs": len(all_run_summaries),
        **{key: mean_of(all_run_summaries, key) for key in METRIC_KEYS},
    }

    print("\n" + "=" * 100)
    print("Per-scene mean over raw_logexp runs (repeats averaged):")
    print_table(per_scene_summary, overall_summary)

    out_path = os.path.join(args.base_dir, "raw_logexp_aggregate_summary.json")
    with open(out_path, "w") as f:
        json.dump({"per_scene": per_scene_summary, "overall": overall_summary}, f, indent=2)
    print(f"\nSaved aggregate summary to {out_path}")


if __name__ == "__main__":
    main()
