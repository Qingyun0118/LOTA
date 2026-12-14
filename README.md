# Bit-Resilient LOTA: Adversarial & Bit-Plane Robustness for AI-Generated Image Detection

> **Research Focus / Method Mainline**: This repository investigates and **enhances the adversarial and bit-plane perturbation robustness of LOTA (ICCV 2025)** for AI-generated image detection. Built on top of the official LOTA codebase, our work systematically diagnoses the severe vulnerability of least-bit-plane (`bits 0–2`) detectors under real-world post-processing, targeted LSB destruction, and white-box BPDA evasion attacks, and introduces a progressive suite of inference-time and architectural defenses (**Multi-Patch Fusion**, **`LOTA-AugFT`**, **`LOTA-DualPlane`**, and **`LOTA-Gate`**) to achieve substantial cross-generator robustness gains across all 8 GenImage subsets.

---

## 1. Motivation & Method Mainline

Original **LOTA** (*Bit-Planes Guided AI-Generated Image Detection*, ICCV 2025) extracts only the **least 3 bit-planes** (`low3`: bits 0–2, i.e., `((x & 7) * 36)`) and classifies a single highest-gradient `32×32` patch with a ResNet-50. While highly effective on unmodified benchmarks, our systematic security audit reveals a **bi-modal catastrophic collapse** under minimal perturbations:

- **Mode A — Near-100% AI Evasion (`Fake Recall ≈ 0%`)**: Mild lossy compression (`JPEG Q95`, PSNR `39.5 dB`) or `LSB-2/3` zeroing causes vanilla LOTA accuracy to collapse to **`50.0%`** (random guessing).
- **Mode B — Near-97% Real-Image False-Alarm Collapse (`Real Recall ≈ 0.7%–6%`)**: Imperceptible 1-bit LSB randomization (`LSB-1 Rand`, PSNR `51.1 dB`, $L_\infty = 1/255$), Gaussian noise ($\sigma=1$, `47.9 dB`), or mild resizing drops vanilla LOTA to **`50.2%–51.4%`**.
- **White-Box Vulnerability**: Under our **BPDA-PGD-10** attack (Straight-Through Estimator through discrete uint8 bit-planes), localized single-patch perturbation (`ε=2/255`, PSNR `67.6 dB`) degrades single-patch LOTA to **`69.31%`** (`ASR 30.7%`), and adaptive multi-patch attacks (`ε=2/255`) drop `k=5` fusion to **`51.75%`** (`AI evasion 95.5%`).

### Core Contributions (Robustness Mainline)

1. **Three-Tier Adversarial & Bit-Plane Robustness Benchmark** ([`src/robustness/attacks.py`](src/robustness/attacks.py), [`eval_corruptions.py`](src/robustness/eval_corruptions.py), [`eval_whitebox_pgd.py`](src/robustness/eval_whitebox_pgd.py)):
   - **Tier-1 (12 Real-World Corruptions)**: JPEG (`Q95/85/75/50`), bilinear resize (`0.75×/0.50×`), Gaussian noise (`σ=1/2/4/8`), Gaussian blur (`r=0.5/1.0`).
   - **Tier-2 (6 Targeted Low-Bit-Plane Attacks)**: Deterministic `LSB-1/2/3` zeroing and bit-randomization (`PSNR 37.9–51.2 dB`).
   - **Tier-3 (9 White-Box BPDA Evasion Attacks)**: End-to-end differentiable **BPDA-FGSM** & **BPDA-PGD-10** (`ε ∈ {2, 4, 8}/255`), contrasting non-adaptive single-patch attacks vs. adaptive joint multi-patch (`k=5`) attacks under both `reselect` and `fixed_coords` evaluation.
2. **Inference-Time Multi-Patch Scoring & Fusion** ([`src/improve/scoring.py`](src/improve/scoring.py)):
   - Supports 5 patch selection metrics (`gradient`, `local_entropy`, `laplacian_var`, `fft_hf_energy`, `random`) and Top-$k$ (`k=1, 3, 5`) probability averaging / majority voting.
   - Reduces non-adaptive single-patch white-box BPDA attack success rate (ASR) by **`3.7×–8.1×`** without retraining, and yields **`+5–9 pp`** additional synergy on dual-plane robust models.
3. **Bit-Resilient Defenses (`LOTA-AugFT` → `LOTA-DualPlane` → `LOTA-Gate`)** ([`src/robustness/models.py`](src/robustness/models.py), [`train_robust.py`](src/robustness/train_robust.py), [`train_gate.py`](src/robustness/train_gate.py)):
   - **`LOTA-AugFT`** (`low3`, 3-ch): Corruption + LSB-1..2 fine-tuning baseline demonstrating both augmentation gains (`+9.86 pp`) and the strict information-theoretic ceiling (`50.0%`) of `low3` when bits 0–2 are destroyed.
   - **`LOTA-DualPlane`** (`dual6 = low3 + mid3`, 6-ch): Extends LOTA to simultaneously ingest bits 0–2 and bits 3–5, breaking through the `low3` information-theoretic ceiling (**wins 18/18 attacks over vanilla LOTA, `+14.79 pp` mean robustness gain**).
   - **`LOTA-Gate`** (`dual6_gate`, Bit-Integrity Gated Dual-Expert MoE): Freezes the `low3` and `dual6` experts and trains a lightweight `928k`-parameter bit-integrity encoder, probability-space gate $g(x)\in(0,1)$, and bit-conditioned robust refiner—achieving **new best accuracies under total low-bit destruction (`LSB-3 Zero 71.71%`, `LSB-3 Rand 63.38%`), heavy noise (`σ=8: 59.19%`), and `+8.3 to +13.6 pp` over `LOTA-DualPlane` under non-adaptive white-box BPDA**.

---

## 2. Key Robustness Results (GenImage 8-Generator Benchmark)

All defense models are trained **strictly on `Stable_Diffusion_v1.5`** and evaluated across all **8 GenImage subsets** (`BigGAN`, `Midjourney`, `Wukong`, `SD1.4`, `SD1.5`, `ADM`, `GLIDE`, `VQDM`; 7 unseen generators).

### Tier-1 & Tier-2: 18 Corruption & Bit-Plane Attacks (8,000 Stratified Images, `gradient, k=5, mean`)

| Attack Category / Condition | Vanilla LOTA (`low3`) | `LOTA-AugFT` (`low3`) | **`LOTA-DualPlane` (`dual6`)** | **`LOTA-Gate` (`dual6_gate`)** |
|---|---:|---:|---:|---:|
| **18-Attack Mean ACC** | `52.39%` | `62.25%` (`+9.86`) | **`67.18%` (`+14.79`)** | `64.93%` (`+12.54`) |
| `JPEG Q95 / Q85 / Q75 / Q50` | `50.0% / 50.0% / 50.0% / 50.0%` | `58.1% / 59.6% / 59.3% / 57.8%` | **`61.1% / 63.3% / 63.1% / 62.7%`** | `55.6% / 58.0% / 58.8% / 59.3%` |
| `Resize 0.75× / 0.50×` | `51.35% / 50.48%` | **`70.15% / 65.31%`** | `67.71% / 64.04%` | `63.71% / 61.61%` |
| `Gauss Noise σ=1 / 2 / 4` | `50.65% / 50.24% / 52.73%` | `55.59% / 55.02% / 57.80%` | **`67.84% / 67.97% / 66.55%`** | `64.71% / 66.66% / 65.76%` |
| `Gauss Noise σ=8` | `54.08%` | `57.20%` | `56.48%` | **`59.19%`** |
| `Gauss Blur r=0.5 / 1.0` | `67.06% / 51.31%` | **`91.62%`** / `65.34%` | `78.38%` / **`65.90%`** | `74.42%` / `64.05%` |
| `LSB-1 Zero / Rand` | `64.79% / 50.29%` | **`81.61%`** / `63.76%` | `80.84%` / **`70.09%`** | `79.81%` / `65.90%` |
| `LSB-2 Zero / Rand` | `50.00% / 50.02%` | `67.38% / 55.17%` | **`73.26% / 68.17%`** | `70.54% / 65.66%` |
| **`LSB-3 Zero / Rand` (bits 0–2 wiped)** | `50.00% / 49.99%` | `50.00% / 49.92%` *(ceiling)* | `69.09% / 62.75%` | **`71.71% / 63.38%`** |

### Tier-3: White-Box BPDA Evasion (1,600 Stratified Images, `reselect`, `k=5`)

| White-Box Attack (`BPDA-PGD-10`, $L_\infty$) | Vanilla LOTA | `LOTA-AugFT` | `LOTA-DualPlane` | `LOTA-Gate` |
|---|---:|---:|---:|---:|
| Non-Adaptive Single-Patch (`ε=2/255`, `k=1 → k=5`) | `69.31% → 95.56%` | `56.19% → 85.38%` | `32.31% → 80.12%` | `34.06% → 88.44%` |
| Non-Adaptive Single-Patch (`ε=4/255`, `k=5`) | `96.31%` | `90.56%` | `79.94%` | `88.81%` |
| Non-Adaptive Single-Patch (`ε=8/255`, `k=5`) | `99.88%` | `94.19%` | `76.62%` | `90.25%` |
| Adaptive Joint `k=5` (`ε=2 / 4 / 8`) | `51.8% / 54.6% / 93.3%` | `40.2% / 67.7% / 79.5%` | `16.2% / 17.1% / 13.9%` | `14.3% / 13.7% / 21.1%` |

*(Interpretable gate routing in `LOTA-Gate`: mean clean-expert trust weight $\bar{g}$ drops monotonically as bit-plane integrity degrades: `0.738` unmodified $\to$ `0.294` JPEG Q75 $\to$ `0.114` Noise $\sigma=2$ $\to$ `0.072` LSB-3 randomization.)*

---

## 3. Repository Structure

```text
LOTA/
├── config.py, train.py, test.py, model.py, loader.py, bit_patch.py, util.py   # Official LOTA core (minimal reproducibility extensions)
├── scripts/
│   └── prepare_genimage_links.py       # Unpack GenImage archives & build official symlink layout
└── src/
    ├── improve/
    │   └── scoring.py                  # 5 patch scorings + top-k probability/vote fusion + bit-plane extractors
    ├── robustness/
    │   ├── attacks.py                  # 19 deterministic Tier-1 corruptions & Tier-2 LSB attacks + PSNR
    │   ├── models.py                   # low3 / mid3 / dual6 (DualBitPlane) / dual6_gate (LOTA-Gate MoE)
    │   ├── eval_corruptions.py         # Tier-1 & Tier-2 stratified 8-subset evaluator
    │   ├── eval_whitebox_pgd.py        # Tier-3 white-box BPDA-FGSM & BPDA-PGD-10 evaluator
    │   ├── train_robust.py             # LOTA-AugFT (low3) & LOTA-DualPlane (dual6) defense training
    │   └── train_gate.py               # LOTA-Gate frozen dual-expert MoE gate training
    └── utils/
        └── manifest.py                 # Reproducible run_manifest.json & Drive mirroring utilities
```

---

## 4. Weights, Experiment Results & Dataset Links

### 4.1 Trained Weights & Audited Results ([GitHub Release `v1.0`](https://github.com/Qingyun0118/LOTA/releases/tag/v1.0))
All trained checkpoints and audited experimental artifacts (`EXPERIMENTS.md`, `summary.csv`, `metrics.json`, `run_manifest.json`) are hosted as permanent release assets on this repository:

- **Full Bundle (`Result_v1.0.tar.gz`, 422 MB)** — includes `Result/model/*.pth` (all 4 trained weights) and all experiment logs/CSVs/JSONs:
  - Direct link: [`Result_v1.0.tar.gz`](https://github.com/Qingyun0118/LOTA/releases/download/v1.0/Result_v1.0.tar.gz) (`SHA-256: ed5c2de36faa1bee17061e28e0718845c0a89c4c1d80ac144c8c94e75d6f3d10`)
- **Metrics-Only Bundle (`Result_metrics_only_v1.0.tar.gz`, 710 KB)** — lightweight ledger, CSV/JSON summaries, and manifests (without `.pth`):
  - Direct link: [`Result_metrics_only_v1.0.tar.gz`](https://github.com/Qingyun0118/LOTA/releases/download/v1.0/Result_metrics_only_v1.0.tar.gz) (`SHA-256: ac06d7cccd0e3bcc99501d8dbbfec52bf4015c8caa9f4934342c283224224463`)

```bash
# Quick download and extract Result/ (including Result/model/*.pth)
wget https://github.com/Qingyun0118/LOTA/releases/download/v1.0/Result_v1.0.tar.gz
tar -xzf Result_v1.0.tar.gz
```

#### Trained Checkpoints in `Result/model/`

| Filename | Bit-Plane Mode | Size | SHA-256 (prefix) | Description |
|---|---|---:|---|---|
| `repro_sdv5_scaling_patch32_best.pth` | `low3` (3-ch) | 90 MB | `92418a43...` | Full from-scratch official LOTA reproduction trained 30 epochs on GenImage SD1.5 |
| `def_augft_sdv5_best.pth` | `low3` (3-ch) | 90 MB | `6a7b5114...` | `LOTA-AugFT` ablation defense (corruption + LSB-1..2 fine-tuning, 4 epochs on SD1.5) |
| `def_dualplane_sdv5_best.pth` | `dual6` (6-ch) | 91 MB | `103dfc2e...` | **`LOTA-DualPlane`** (`low3 + mid3` 6-ch defense, 4 epochs on SD1.5; best 18-attack mean `67.18%`) |
| `def_gate_sdv5_best.pth` | `dual6_gate` | 184 MB | `0a3867e9...` | **`LOTA-Gate`** (Bit-Integrity Gated Dual-Expert MoE; best on LSB-3 `71.71% / 63.38%`, Noise $\sigma=8$, and non-adaptive BPDA) |

*(Full checksums are also saved in `Result/model/SHA256SUMS.txt`.)*

#### Official Upstream Pretrained Weights (LOTA ICCV 2025)
The original LOTA authors publish pretrained weights on Baidu Netdisk and Google Drive:
- **Baidu Netdisk**: [Stable_Diffusion_v1.4](https://pan.baidu.com/s/1H0IceEHzpB_ADh5J487bkA?pwd=imjw) (code: `imjw`) | [Stable_Diffusion_v1.5](https://pan.baidu.com/s/1h9qN-tWjZrXT1wQsHhZBpw?pwd=a942) (code: `a942`)
- **Google Drive**: [Stable_Diffusion_v1.4](https://drive.google.com/file/d/1KLKkdRhQxZGClAxo4yK8D90FXPVYw02y/view?usp=drive_link) | [Stable_Diffusion_v1.5](https://drive.google.com/file/d/1ZY6pKYkLSWDKXoiCnPtgeFD5xs4VS5F0/view?usp=drive_link)

*(Note: Upstream Google Drive links are frequently rate-limited for automated CLI tools such as `gdown`; our full from-scratch SD1.5 reproduction `repro_sdv5_scaling_patch32_best.pth` is directly bundled in `Result_v1.0.tar.gz` for turnkey reproduction.)*

---

### 4.2 Environment & Dataset Links

#### Requirements
- Python `>= 3.10`, PyTorch `>= 2.1` (required for `torch.amp.autocast(device_type="cuda")` `--amp` support; tested on NVIDIA L4 24GB with `bf16` AMP). Note that upstream `requirements.txt` pins legacy `torch==1.12.1` from the original LOTA release—for our robustness suite and `--amp` scripts, install PyTorch `>= 2.1` matching your CUDA toolkit along with `torchvision`, `numpy`, `pillow`, and `opencv-python`.
- *Offline weight-loading note*: Upstream `model.py` (`OfficialLOTAModel`) initializes `resnet50(pretrained=True)` before loading a local checkpoint, so on first run PyTorch caches `resnet50-19c8e357.pth` in `~/.cache/torch/hub/checkpoints/` (or pre-populate that cache for fully air-gapped environments).

#### GenImage Dataset Links (External — Not Hosted in Repo)
We train strictly on `Stable_Diffusion_v1.5` (`319,274` images) and evaluate across all 8 generators (`100,000` test images total; `8,000` stratified for Tier-1/2 and `1,600` stratified for Tier-3 white-box BPDA):
- **Official GenImage Repository**: [https://github.com/GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage)
- **HuggingFace Mirror (used in our experiments, pinned revision `71c983e6`)**: [https://huggingface.co/datasets/jzousz/GenImage](https://huggingface.co/datasets/jzousz/GenImage)
  - Test set (`genimage_test.zip`, `25.41 GB`, 8 generators, `100,000` images)
  - SD1.5 training set (`stable_diffusion_v_1_5/`, 31 split zip shards, `98.52 GB`, `319,274` images)

#### Expected GenImage Directory Layout
All scripts expect the canonical 8-subset GenImage layout under `<GENIMAGE_ROOT>`:
```text
<GENIMAGE_ROOT>/
├── ADM/val/{ai,nature}/
├── BigGAN/val/{ai,nature}/
├── GLIDE/val/{ai,nature}/
├── Midjourney/val/{ai,nature}/
├── Stable_Diffusion_v1.4/val/{ai,nature}/
├── Stable_Diffusion_v1.5/{train,val}/{ai,nature}/
├── VQDM/val/{ai,nature}/
└── Wukong/val/{ai,nature}/
```
If unpacking from raw GenImage archives on Colab/Linux, run:
```bash
python3 scripts/prepare_genimage_links.py \
  --drive-datasets-dir /path/to/archives \
  --work-dir /content/data
```

---

## 5. Reproduction & Usage Commands

### 5.1 Official LOTA Baseline Training & Full 100k Evaluation
*(Note: `config.py` uses `--choices`, `--epoch`, `--batchsize`, and `--save_path`.)*
```bash
# Retrain vanilla LOTA (low3, ImageNet-pretrained ResNet-50 backbone) on SD1.5 (30 epochs, bf16 AMP)
python3 train.py \
  --choices 0 0 0 0 1 0 0 0 \
  --image_root /content/data/GenImage \
  --save_path runs/repro_sdv5_official \
  --bit_mode scaling --patch_size 32 --patch_mode random \
  --epoch 30 --batchsize 64 --lr 1e-4 --amp --cudnn_benchmark --gpu_id 0

# Evaluate across all 8 GenImage subsets (100,000 images)
python3 test.py \
  --choices 1 1 1 1 1 1 1 1 \
  --load runs/repro_sdv5_official/Network_best.pth \
  --image_root /content/data/GenImage \
  --bit_mode scaling --patch_size 32 --patch_mode max \
  --save_path runs/eval_official_100k --gpu_id 0
```

### 5.2 Defense Training (`LOTA-AugFT`, `LOTA-DualPlane`, `LOTA-Gate`)
```bash
# 1) LOTA-AugFT (3-ch low3 corruption + LSB-1..2 fine-tuning ablation)
python3 src/robustness/train_robust.py \
  --defense aug_ft \
  --image-root /content/data/GenImage \
  --init-weights weights/repro_sdv5_scaling_patch32_best.pth \
  --save-path runs/def_train_augft_sdv5 \
  --epochs 4 --batch-size 64 --lr 5e-5 --amp --cudnn-benchmark

# 2) LOTA-DualPlane (6-ch low3+mid3 dual bit-plane defense)
python3 src/robustness/train_robust.py \
  --defense dual_plane \
  --image-root /content/data/GenImage \
  --init-weights weights/repro_sdv5_scaling_patch32_best.pth \
  --save-path runs/def_train_dualplane_sdv5 \
  --epochs 4 --batch-size 64 --lr 5e-5 --amp --cudnn-benchmark

# 3) LOTA-Gate (Bit-Integrity Gated Dual-Expert MoE; freezes both experts)
python3 src/robustness/train_gate.py \
  --image-root /content/data/GenImage \
  --clean-weights weights/repro_sdv5_scaling_patch32_best.pth \
  --robust-weights runs/def_train_dualplane_sdv5/Network_best.pth \
  --save-path runs/def_train_gate_sdv5 \
  --epochs 3 --batch-size 64 --lr 3e-4 --amp --cudnn-benchmark
```

### 5.3 Three-Tier Robustness Evaluation
Set `--bit-plane-mode` to `low3` (Vanilla / `LOTA-AugFT`), `dual6` (`LOTA-DualPlane`), or `dual6_gate` (`LOTA-Gate`):
```bash
# Tier-1 & Tier-2: 19 corruption & LSB conditions (8,000 stratified images, 500/class/subset)
python3 src/robustness/eval_corruptions.py \
  --image-root /content/data/GenImage \
  --weights runs/def_train_gate_sdv5/Network_best.pth \
  --bit-plane-mode dual6_gate \
  --output-dir runs/eval_corruptions_gate_sub8k \
  --scores gradient local_entropy --ks 1 3 5 --aggregations mean vote \
  --per-class 500 --seed 42 --amp

# Tier-3: White-Box BPDA-FGSM & BPDA-PGD-10 (1,600 stratified images, 100/class/subset)
python3 src/robustness/eval_whitebox_pgd.py \
  --image-root /content/data/GenImage \
  --weights runs/def_train_gate_sdv5/Network_best.pth \
  --bit-plane-mode dual6_gate \
  --output-dir runs/eval_whitebox_gate_sub1600 \
  --per-class 100 --eps-list 2 4 8 --pgd-steps 10 --batch-size 16 --seed 42
```

Every run writes structured `metrics.json`, `summary.csv`, and an auditable `run_manifest.json` (recording exact `git_commit`, arguments, hardware, seed, and `success` status).

---

## 6. Upstream Citation & Acknowledgments

This project builds upon the official ICCV 2025 **LOTA** repository ([Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_LOTA_Bit-Planes_Guided_AI-Generated_Image_Detection_ICCV_2025_paper.html) / [arXiv](https://arxiv.org/abs/2510.14230)), which itself borrows partially from [CNNDetection](https://github.com/PeterWang512/CNNDetection), [PatchCraft](https://github.com/cvlcgabriel/PatchCraft), and [SSP](https://github.com/bcmi/SSP-AI-Generated-Image-Detection).

```bibtex
@InProceedings{Wang_2025_ICCV,
    author    = {Wang, Hongsong and Cheng, Renxi and Zhang, Yang and Han, Chaolei and Gui, Jie},
    title     = {LOTA: Bit-Planes Guided AI-Generated Image Detection},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {17246-17255}
}
```
