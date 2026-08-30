"""
Aggregate the training-time `final_metrics.txt` (ate rmse, psnr, ssim, lpips,
depth_l1) written by SLAM.terminate() for every srgb* and raw_logexp* run
under Outputs/rawslam, average repeated trials per scene, and print two
Python-dict-literal blocks (sRGB and HDR/raw_logexp) in the same style as
published baseline tables, e.g.:

    "Gaussian SLAM": {
        "bottles": {"psnr_mean": 20.71, "ssim_mean": 0.802, "lpips_mean": 0.360, "depth_l1_mean": 0.664},
        ...
    }

For raw_logexp (HDR) runs, psnr_mu_mean is pulled from each run's cached
`posthoc_render_metrics.json` (produced by evaluate_rendering.py /
evaluate_raw_logexp_all_scenes.py), since the mu-law PSNR isn't written by
training itself.

Usage:
    python scripts_eval/print_final_metrics_table.py
    python scripts_eval/print_final_metrics_table.py --base_dir Outputs/rawslam
"""
import argparse
import json
import os
import re

import numpy as np

FINAL_METRICS_KEYS = ["psnr", "ssim", "lpips", "depth_l1"]
# Decimal places per metric (applies to the "<metric>_mean" key printed below).
DECIMALS = {"psnr": 2, "psnr_mu": 2, "ssim": 3, "lpips": 3, "depth_l1": 3}


def parse_final_metrics(path: str):
    with open(path, "r") as f:
        lines = [line.strip() for line in f.readlines()]
    # line 0 is the "# ate rmse | psnr | ssim | lpips | depth_l1" header
    values = lines[1:6]
    if len(values) < 5:
        return None

    def to_float(v):
        return None if v == "null" else float(v)

    rmse, psnr, ssim, lpips, depth_l1 = [to_float(v) for v in values]
    return {"rmse": rmse, "psnr": psnr, "ssim": ssim, "lpips": lpips, "depth_l1": depth_l1}


def load_cached_psnr_mu(run_dir: str):
    cache_path = os.path.join(run_dir, "posthoc_render_metrics.json")
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, "r") as f:
        return json.load(f).get("mean_psnr_mu")


def find_runs(base_dir: str, name_re: re.Pattern):
    """Map scene_name -> list of run dirs (under base_dir/<scene>/<scene>/) matching name_re
    that have a final_metrics.txt (i.e. training actually completed)."""
    scene_runs = {}
    for scene_name in sorted(os.listdir(base_dir)):
        scene_dir = os.path.join(base_dir, scene_name, scene_name)
        if not os.path.isdir(scene_dir):
            continue
        runs = []
        for entry in sorted(os.listdir(scene_dir)):
            run_dir = os.path.join(scene_dir, entry)
            if name_re.match(entry) and os.path.isfile(os.path.join(run_dir, "final_metrics.txt")):
                runs.append(run_dir)
        if runs:
            scene_runs[scene_name] = runs
    return scene_runs


def mean_of(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def build_table(base_dir: str, name_re: re.Pattern, include_psnr_mu: bool = False):
    scene_runs = find_runs(base_dir, name_re)
    table = {}
    for scene_name, run_dirs in scene_runs.items():
        parsed = [parse_final_metrics(os.path.join(r, "final_metrics.txt")) for r in run_dirs]
        parsed = [p for p in parsed if p is not None]
        if not parsed:
            continue
        metrics = {key: mean_of([p[key] for p in parsed]) for key in FINAL_METRICS_KEYS}
        if include_psnr_mu:
            psnr_mu_vals = [load_cached_psnr_mu(r) for r in run_dirs]
            metrics = {"psnr_mu": mean_of(psnr_mu_vals), **metrics}
        table[scene_name] = metrics
    return table


def print_table(label: str, table: dict):
    print(f'"{label}": {{')
    for scene_name, metrics in table.items():
        parts = []
        for k, v in metrics.items():
            if v is None:
                parts.append(f'"{k}_mean": null')
            else:
                parts.append(f'"{k}_mean": {v:.{DECIMALS[k]}f}')
        print(f'    "{scene_name}": {{{", ".join(parts)}}},')
    print("}")


def main():
    parser = argparse.ArgumentParser(
        description="Print per-scene mean psnr/ssim/lpips/depth_l1 (+ psnr_mu for HDR) from final_metrics.txt / posthoc_render_metrics.json."
    )
    parser.add_argument("--base_dir", type=str, default="Outputs/rawslam")
    parser.add_argument("--srgb_label", type=str, default="Ours (sRGB)")
    parser.add_argument("--hdr_label", type=str, default="Ours (HDR)")
    args = parser.parse_args()

    srgb_re = re.compile(r"^srgb(_\d+)?$")
    raw_logexp_re = re.compile(r"^raw_logexp(_\d+)?$")

    srgb_table = build_table(args.base_dir, srgb_re, include_psnr_mu=False)
    hdr_table = build_table(args.base_dir, raw_logexp_re, include_psnr_mu=True)

    print_table(args.srgb_label, srgb_table)
    print()
    print_table(args.hdr_label, hdr_table)


if __name__ == "__main__":
    main()
