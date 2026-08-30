"""
Standalone rendering-quality evaluation for scenes that have already been trained.

For each completed run directory (one that contains cfg.yaml, video.npz and
final_gs.ply, as produced by SLAM.terminate()), this script:
  1. Reloads the config, dataset (for GT images) and trained Gaussians.
  2. Rebuilds a Camera viewpoint per keyframe from the poses stored in video.npz
     (no re-tracking/re-mapping is performed).
  3. Renders each viewpoint and computes psnr, ssim and, for raw-space runs,
     psnr_raw and the mu-law psnr_mu (Kalantari & Ramamoorthi 2017).
  4. Writes a `posthoc_render_metrics.json` summary (+ per-frame CSV) into the
     run directory and prints an aggregate table.

Usage:
    # Evaluate a single run
    python scripts_eval/evaluate_rendering.py --run_dir Outputs/rawslam/bottles/bottles/raw_logexp

    # Recursively evaluate every completed run under a directory
    python scripts_eval/evaluate_rendering.py --base_dir Outputs/rawslam
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from munch import munchify
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.utils.camera_utils import Camera
from src.utils.datasets import get_dataset
from src.utils.eval_utils import psnr_mu
from thirdparty.gaussian_splatting.gaussian_renderer import render
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
from thirdparty.gaussian_splatting.utils.image_utils import psnr
from thirdparty.gaussian_splatting.utils.loss_utils import ssim


def is_run_dir(path: str) -> bool:
    return all(
        os.path.exists(os.path.join(path, name))
        for name in ("cfg.yaml", "video.npz", "final_gs.ply")
    )


def find_run_dirs(base_dir: str):
    run_dirs = []
    for root, _dirs, _files in os.walk(base_dir):
        if is_run_dir(root):
            run_dirs.append(root)
    return sorted(run_dirs)


def raw2normal(img: torch.Tensor) -> torch.Tensor:
    """sRGB tonemap of a linear-space raw image, mirrors Mapper.raw2normal(is_torch=True)."""
    bright_factor = 0.98 / torch.quantile(img, 0.99)
    img = torch.clamp(img * bright_factor, 0.0, 1.0)

    gamma = 2.4
    slope = 12.92
    threshold = 0.04045 / slope

    out = torch.zeros_like(img)
    low = img <= threshold
    high = img > threshold
    out[low] = img[low] * slope
    out[high] = 1.055 * torch.pow(img[high], 1.0 / gamma) - 0.055
    return out


class TrainedRun:
    """Reloads everything needed to re-render a completed SLAM/mapping run."""

    def __init__(self, run_dir: str, device: str = "cuda:0"):
        self.run_dir = run_dir
        self.device = device

        self.cfg = config.load_config(os.path.join(run_dir, "cfg.yaml"))
        self.raw = bool(self.cfg.get("raw", False))
        self.use_mlp = bool(self.cfg.get("use_mlp", False))
        self.use_logexp = bool(self.cfg.get("use_logexp", False))
        self.full_resolution = bool(self.cfg["mapping"]["full_resolution"])
        self.metric_depth_reg = bool(
            self.cfg["tracking"]["backend"].get("metric_depth_reg", False)
        )

        self.frame_reader = get_dataset(self.cfg, device=device)

        use_sh = self.cfg["mapping"]["Training"]["spherical_harmonics"]
        sh_degree = 3 if use_sh else 0
        self.gaussians = GaussianModel(
            sh_degree,
            config=self.cfg,
            dataset=self.cfg.get("dataset"),
            raw=self.raw,
            use_mlp=self.use_mlp,
            use_logexp=self.use_logexp,
        )
        self.gaussians.load_ply(os.path.join(run_dir, "final_gs.ply"))
        if self.use_mlp:
            self.gaussians.load_mlp_weights(run_dir)

        if self.full_resolution:
            intrinsic_full = self.frame_reader.get_intrinsic_full_resol()
            fx, fy, cx, cy = [intrinsic_full[i].item() for i in range(4)]
            W_out, H_out = self.frame_reader.W_out_full, self.frame_reader.H_out_full
        else:
            fx, fy, cx, cy = (
                self.frame_reader.fx,
                self.frame_reader.fy,
                self.frame_reader.cx,
                self.frame_reader.cy,
            )
            W_out, H_out = self.frame_reader.W_out, self.frame_reader.H_out

        self.projection_matrix = getProjectionMatrix2(
            znear=0.01, zfar=100.0, fx=fx, fy=fy, cx=cx, cy=cy, W=W_out, H=H_out,
        ).transpose(0, 1).to(device)

        self.pipeline_params = munchify(self.cfg["mapping"]["pipeline_params"])
        self.background = torch.tensor([0, 0, 0], dtype=torch.float32, device=device)
        self.alpha_threshold = 1.0 / 65535.0 if self.raw else 1.0 / 255.0

    def build_camera(self, video_idx: int, frame_idx: int, c2w: np.ndarray) -> Camera:
        if self.full_resolution:
            color = self.frame_reader.get_color_full_resol(frame_idx).to(self.device).squeeze()
        else:
            color = self.frame_reader.get_color(frame_idx).to(self.device).squeeze()

        w2c = torch.linalg.inv(torch.from_numpy(c2w).float().to(self.device))

        camera_data = {
            "idx": video_idx,
            "gt_color": color,
            # Depth isn't needed for RGB metrics; render() never touches it.
            "est_depth": np.zeros(color.shape[-2:], dtype=np.float32),
            "est_pose": w2c,
            "features": None,
        }
        viewpoint = Camera.init_from_dataset(
            self.frame_reader, camera_data, self.projection_matrix, full_resol=self.full_resolution,
        )
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
        return viewpoint


@torch.no_grad()
def evaluate_run(run_dir: str, device: str = "cuda:0", stride: int = 1):
    run = TrainedRun(run_dir, device=device)

    video = np.load(os.path.join(run_dir, "video.npz"))
    poses = video["poses"]  # [N, 4, 4] c2w, already the final (post final-BA) poses
    timestamps = video["timestamps"]
    mono_disps = video["mono_disps"] if "mono_disps" in video.files else None

    keyframe_idxs = list(range(0, len(timestamps), max(1, stride)))

    rows = []
    for video_idx in tqdm(keyframe_idxs, desc=f"Rendering {os.path.relpath(run_dir)}"):
        frame_idx = int(timestamps[video_idx])
        viewpoint = run.build_camera(video_idx, frame_idx, poses[video_idx])

        render_pkg = render(
            viewpoint, run.gaussians, run.pipeline_params, run.background,
            alpha_threshold=run.alpha_threshold,
        )
        rendered_img = torch.clamp(render_pkg["render"].detach(), 0.0, 1.0)
        gt_image = viewpoint.original_image
        mask = gt_image > 0

        row = {"video_idx": video_idx, "frame_idx": frame_idx}

        if run.raw:
            row["psnr_raw"] = float(
                psnr(rendered_img[mask].unsqueeze(0), gt_image[mask].unsqueeze(0)).item()
            )
            row["psnr_mu"] = float(
                psnr_mu(rendered_img[mask].unsqueeze(0), gt_image[mask].unsqueeze(0)).item()
            )
            rendered_srgb = raw2normal(rendered_img)
            gt_srgb = raw2normal(gt_image)
            mask = gt_srgb > 0
        else:
            rendered_srgb = rendered_img
            gt_srgb = gt_image

        row["psnr"] = float(psnr(rendered_srgb[mask].unsqueeze(0), gt_srgb[mask].unsqueeze(0)).item())
        row["ssim"] = float(ssim(rendered_srgb.unsqueeze(0), gt_srgb.unsqueeze(0)).item())

        if mono_disps is not None and run.metric_depth_reg:
            disp = mono_disps[video_idx]
            gt_depth = np.divide(1.0, disp, out=np.zeros_like(disp), where=disp > 0).astype(np.float32)
            rendered_depth = render_pkg["depth"].detach()
            if run.full_resolution:
                rendered_depth = F.interpolate(
                    rendered_depth.unsqueeze(0), gt_depth.shape, mode="bicubic"
                ).squeeze(0)
            gt_depth_t = torch.from_numpy(gt_depth).to(device).unsqueeze(0)
            diff = torch.abs(rendered_depth - gt_depth_t) * (gt_depth_t > 0)
            valid = (gt_depth_t > 0).sum()
            if valid > 0:
                row["depth_l1"] = float((diff.sum() / valid).item())

        rows.append(row)

        del render_pkg, rendered_img, gt_image
        torch.cuda.empty_cache()

    summary = {
        "run_dir": run_dir,
        "raw": run.raw,
        "num_frames_evaluated": len(rows),
        "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
        "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
    }
    if run.raw:
        summary["mean_psnr_raw"] = float(np.mean([r["psnr_raw"] for r in rows]))
        summary["mean_psnr_mu"] = float(np.mean([r["psnr_mu"] for r in rows]))
    depth_vals = [r["depth_l1"] for r in rows if "depth_l1" in r]
    if depth_vals:
        summary["depth_l1"] = float(np.mean(depth_vals))

    return summary, rows


def save_results(run_dir: str, summary: dict, rows: list):
    import json

    with open(os.path.join(run_dir, "posthoc_render_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fieldnames = sorted({key for row in rows for key in row})
    with open(os.path.join(run_dir, "posthoc_render_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary_table(summaries: list):
    cols = ["run_dir", "num_frames_evaluated", "mean_psnr", "mean_psnr_raw", "mean_psnr_mu", "mean_ssim", "depth_l1"]
    header = " | ".join(f"{c:>20}" for c in cols)
    print(header)
    print("-" * len(header))
    for s in summaries:
        vals = []
        for c in cols:
            v = s.get(c, "")
            vals.append(f"{v:>20.4f}" if isinstance(v, float) else f"{str(v):>20}")
        print(" | ".join(vals))


def main():
    parser = argparse.ArgumentParser(description="Evaluate rendering quality of already-trained scenes.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run_dir", type=str, help="A single completed run directory (contains cfg.yaml/video.npz/final_gs.ply).")
    group.add_argument("--base_dir", type=str, help="Recursively evaluate every completed run found under this directory.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth keyframe (speeds up large scenes).")
    args = parser.parse_args()

    run_dirs = [args.run_dir] if args.run_dir else find_run_dirs(args.base_dir)
    if not run_dirs:
        print(f"No completed runs (cfg.yaml + video.npz + final_gs.ply) found under {args.base_dir}")
        return

    summaries = []
    for run_dir in run_dirs:
        if not is_run_dir(run_dir):
            print(f"Skipping {run_dir}: missing cfg.yaml/video.npz/final_gs.ply")
            continue
        try:
            summary, rows = evaluate_run(run_dir, device=args.device, stride=args.stride)
        except Exception as e:
            print(f"Failed to evaluate {run_dir}: {e}")
            continue
        save_results(run_dir, summary, rows)
        summaries.append(summary)

    print_summary_table(summaries)


if __name__ == "__main__":
    main()
