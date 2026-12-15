<h1 align="center">RawSLAM: DROID-W</h1>

<p align="center">
    <a href="https://scholar.google.com/citations?user=vg4rVmUAAAAJ&hl=es"><strong>Marina Orozco González</strong></a>
    ·
    <a href="https://scholar.google.es/citations?user=BNdMkI8AAAAJ&hl=es"><strong>Luis Merino</strong></a>
  </p>
  <p align="center"><a href="https://robotics.upo.es/">Service Robotics Lab</a> · Universidad Pablo de Olavide</p>

<h3 align="center">3DV 2027</h3>
<h3 align="center">
  <a href="https://arxiv.org/abs/2609.20589">Paper</a> |
  <a href="https://huggingface.co/datasets/marinaog00/RawSLAM">Dataset</a> |
  <a href="https://github.com/marinaog/RawSLAM">Main repository</a> |
  <a href="https://marinaog.github.io/RawSLAM/">Project Page</a>
</h3>

<p align="center">
This repository contains the version of <a href="https://github.com/MoyangLi00/DROID-W">DROID-W</a> used as a baseline in our paper <a href="https://arxiv.org/abs/2609.20589">RawSLAM: Online HDR Gaussian SLAM from Linear Radiance</a> (3DV'27).
It runs DROID-W on the RawSLAM dataset, both on standard 8-bit LDR images and on 16-bit linear HDR images with our HDR module (log-space colours and bit-depth-aware rasterization).
</p>
<br>

> [!NOTE]
> This repository is one part of the RawSLAM project: it contains our adaptation of [DROID-W](https://github.com/MoyangLi00/DROID-W).
> Our method ([RawSLAM-MonoGS](https://github.com/marinaog/RawSLAM-MonoGS)), the other baselines and the code used to record the dataset
> are listed in the [main repository](https://github.com/marinaog/RawSLAM).

---

## 1. Clone the repository

The rasterizer, `lietorch` and `simple-knn` are git submodules, so clone recursively:

```bash
git clone --recursive https://github.com/marinaog/RawSLAM-DROID-W.git
cd RawSLAM-DROID-W
```

The rasterizer is our HDR rasterizer, [RawSLAM-diff-gaussian-rasterization-w-pose](https://github.com/marinaog/RawSLAM-diff-gaussian-rasterization-w-pose),
the same one used by RawSLAM.

## 2. Install

### With Docker (recommended)

From the root of the repository:

```bash
docker build -t rawslam-droidw .
```

> **GPU architecture.** The CUDA extensions are compiled while building the image, for the GPU set by
> `TORCH_CUDA_ARCH_LIST="7.5"` in the `Dockerfile` (Turing, e.g. RTX 20xx, Quadro RTX 5000, T4).
> If you use a different GPU, change it before building, for example to `8.6` for RTX 30xx or `8.9` for RTX 40xx.
> You can check yours with `nvidia-smi --query-gpu=compute_cap --format=csv`.

Start a container with the repository mounted, so that your datasets and results stay on the host:

```bash
docker run --gpus all -it --rm \
  --ipc=host \
  -v "$(pwd)":/app \
  -w /app \
  rawslam-droidw
```

The `droid-w` conda environment is activated automatically.

### With conda

Follow the installation steps of the [original repository](https://github.com/MoyangLi00/DROID-W#installation),
from the root of this repository. They install the rasterizer from `thirdparty/diff-gaussian-rasterization-w-pose`, which is ours.

### Pretrained model

Download the pretrained model [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view?usp=sharing)
and put it in a `pretrained` folder at the root of the repository, so that it is at `pretrained/droid.pth`.

## 3. Weights & Biases

The configurations log to [Weights & Biases](https://wandb.ai). Either log in with `export WANDB_API_KEY=<your_key>`,
or change the `wandb` section of `configs/rawslam/rawslam.yaml`: set `offline: True` to log locally, without an account,
or `enable: False` to turn logging off.

## 4. Prepare the RawSLAM dataset

Download the dataset as described in
[RawSLAM-MonoGS](https://github.com/marinaog/RawSLAM-MonoGS#4-prepare-the-rawslam-dataset), so that every scene is in
`datasets/rawslam/<scene>/` inside this repository. This repository contains the same `extract.py`, so you can extract
the HDR and LDR images here:

```bash
python extract.py --scene bottles
```

If you already extracted the dataset elsewhere, mount it when starting the container instead
(add `-v /path/to/datasets/rawslam:/app/datasets/rawslam` to the `docker run` command).

## 5. Run

All runs use `run.py` with a configuration file from `configs/rawslam/<scene>/`:

| Pipeline | Input | Config |
|---|---|---|
| DROID-W | 8-bit LDR | `configs/rawslam/<scene>/<scene>.yaml` |
| DROID-W + HDR module | 16-bit linear HDR | `configs/rawslam/<scene>/<scene>_raw_l1_logexp.yaml` |

where `<scene>` is one of `bottles`, `boxes`, `cabin`, `candles`, `christmas`, `coat_rack`, `coffee`, `kitchen`, `nerdy_robot` and `small_city`.

Example on the *bottles* scene:

```bash
python run.py --config configs/rawslam/bottles/bottles.yaml                 # LDR
python run.py --config configs/rawslam/bottles/bottles_raw_l1_logexp.yaml   # HDR module
```

Results are written to `Outputs/rawslam/<scene>/`. The tracking (ATE RMSE) and rendering metrics are computed at the end of the run.


### Rendering metrics on linear radiance

`scripts_eval/evaluate_rendering.py` renders finished runs again and computes the rendering metrics, including PSNR-μ on linear radiance:

```bash
# a single run
python scripts_eval/evaluate_rendering.py --run_dir Outputs/rawslam/bottles/bottles/raw_logexp

# every finished run under a folder
python scripts_eval/evaluate_rendering.py --base_dir Outputs/rawslam
```

## Citation

If you use this code or the dataset, please cite:

```bibtex
@inproceedings{orozco2027rawslam,
  title     = {{RawSLAM}: Online {HDR} Gaussian {SLAM} from Linear Radiance},
  author    = {Orozco Gonz{\'a}lez, Marina and Merino, Luis},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027}
}
```

and the work this code is built on:

```bibtex
@inproceedings{Li2026DROIDW,
  author    = {Li, Moyang and Zhu, Zihan and Pollefeys, Marc and Barath, Daniel},
  title     = {DROID-SLAM in the Wild},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## License

This code is derived from DROID-W and is released under the same license, see [LICENSE](LICENSE).

---

The original README of DROID-W can be found in the original repository: [MoyangLi00/DROID-W](https://github.com/MoyangLi00/DROID-W).
