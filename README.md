# Low-Bit Attacks and Defenses for AI-Generated Image Detection with LOTA

Wei Jicheng · Zhejiang University

[Release v1.0](https://github.com/Qingyun0118/LOTA/releases/tag/v1.0) · [Check the paper results](#check-the-paper-results) · [Run the evaluations](#run-the-evaluations) · [Appendix B run index](#appendix-b-run-index)

How much can a detector recover by looking at more patches when an image changes? We study the scaling variant of [LOTA (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_LOTA_Bit-Planes_Guided_AI-Generated_Image_Detection_ICCV_2025_paper.html), which classifies a single patch using the three least significant bits of each color channel. We vary both the number of patches and the bits available to the detector.

## Findings

- **Two kinds of error.** At JPEG quality 95, five-patch LOTA missed every generated image in the balanced sample. Randomizing the lowest bit instead caused it to flag 99.3% of photographs. Both results were close to chance in overall accuracy.
- **What survives erasure.** Clearing the three lowest bits makes every patch identical to a detector restricted to those bits. LOTA-DualPlane also reads the next three bits. Across 18 image-wide perturbations, it raised mean five-patch accuracy from 52.4% to 67.2%, at a cost on unmodified images.
- **What the gate changes.** LOTA-Gate combines the original and extended detectors at each patch. After three-bit clearing, it raised 757 fewer false alarms than LOTA-DualPlane but missed 547 more generated images.
- **Where averaging helps.** In the separate white-box evaluation, five-patch LOTA-Gate achieved 88.44% accuracy when the attacker edited one patch and 14.25% when it targeted all five together. Both used ten steps and a limit of two intensity levels per channel. The joint attack also covered a larger area.

### Reading the paper

| Paper location | Images and comparison | Where to look |
|---|---|---|
| Section 4.1 | 100,000 unmodified images, one patch, eight subsets | `metrics.json` → `avg_subset_accuracy`. Our reproduction averaged 99.29% versus 98.6% for the matching SD 1.5 scaling model in Wang et al., Table 1. |
| Figures 1 and 4c | Two frozen classifiers and their gate, 4,000 validation images per condition | [Model](src/robustness/models.py) and the final `history` entry of the gate training run. These weights describe conditions used for checkpoint selection. |
| Figures 2, 3 and 4a–b | 8,000 images, 500 per class per generator | `summary.csv` → `real_recall`, `fake_recall` and `overall_acc`. Figure 4b averages `lsb_zero_3` and `lsb_rand_3`. |
| Table 1 | Seven generator subsets excluded from training and checkpoint selection | `cross_gen_macro_acc` at five patches. The example below reproduces all four columns. |
| Figure 5 | 1,600 images, 100 per class per generator | Ten-step rows of the white-box `summary.csv`. Compare `adv_acc_reselect_pct` with `adv_acc_fixed_pct`. Attack success uses only initially correct predictions for each patch count. |

All four models trained on Stable Diffusion v1.5 with seed 42. Its validation directory also contributes images to the benchmark, which is why Table 1 reports transfer separately. The subsets were not checked for duplicate image content across directories. The white-box attack holds the initial locations fixed during optimization and uses one random start for projected gradient descent. Its measured accuracy is specific to that attack.

## Check the paper results

[Release v1.0](https://github.com/Qingyun0118/LOTA/releases/tag/v1.0) has two downloads. Choose the [metrics archive](https://github.com/Qingyun0118/LOTA/releases/download/v1.0/Result_metrics_only_v1.0.tar.gz) to check the paper without a GPU or GenImage. Choose the [full archive](https://github.com/Qingyun0118/LOTA/releases/download/v1.0/Result_v1.0.tar.gz) to run inference with the four trained checkpoints. The source archives provided by GitHub contain the repository code.

Clone the [repository](https://github.com/Qingyun0118/LOTA) and run the Bash blocks from its root in the same shell. Set `bundle=full` before the first block to include the weights. The two archives unpack into separate directories under `runs/`.

```bash
set -euo pipefail
bundle=${bundle:-metrics}
case "$bundle" in
  metrics)
    asset=Result_metrics_only_v1.0.tar.gz
    digest=ac06d7cccd0e3bcc99501d8dbbfec52bf4015c8caa9f4934342c283224224463
    ;;
  full)
    asset=Result_v1.0.tar.gz
    digest=ed5c2de36faa1bee17061e28e0718845c0a89c4c1d80ac144c8c94e75d6f3d10
    ;;
  *) echo "Choose metrics or full" >&2; exit 1 ;;
esac
dest="$PWD/runs/v1.0-$bundle"
mkdir -p "$dest"
curl -fL --retry 3 "https://github.com/Qingyun0118/LOTA/releases/download/v1.0/$asset" -o "$dest/$asset"
printf '%s  %s\n' "$digest" "$dest/$asset" | sha256sum -c -
tar -xzf "$dest/$asset" -C "$dest"
export RESULTS="$dest/Result"
if [[ "$bundle" == full ]]; then
  (cd "$RESULTS/model" && sha256sum -c SHA256SUMS.txt)
fi
```

### Reproduce Table 1 from the CSV files

The first column uses unmodified images. For each remaining column, the code gives equal weight to the 12 processing conditions and six bit edits. It excludes the `clean` row. The image-wide CSV already reports accuracies as percentages.

```bash
python3 - <<'PY'
import csv
import os
from pathlib import Path
from statistics import mean

root = Path(os.environ["RESULTS"])
print("Detector         Clean  Grad/mean  Ent/mean  Grad/vote")
for name in ("repro", "augft", "dualplane", "gate"):
    path, = root.glob(f"20261214_*corruptions*_{name}_sub8k/summary.csv")
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["k"] == "5"]

    def scores(rank, pool):
        return {r["attack"]: float(r["cross_gen_macro_acc"]) for r in rows
                if r["score"] == rank and r["aggregation"] == pool}

    clean = scores("gradient", "mean")["clean"]
    averages = []
    for rule in [("gradient", "mean"), ("local_entropy", "mean"), ("gradient", "vote")]:
        values = scores(*rule)
        del values["clean"]
        assert len(values) == 18
        averages.append(mean(values.values()))
    print(f"{name:13} {clean:8.2f}", *(f"{x:9.2f}" for x in averages))
PY
```

For example, the gradient and mean column gives **66.27%** for LOTA-DualPlane on the seven held-out sources. The 67.2% figure above includes all eight sources.

## Run the evaluations

### Environment and data

Use a CUDA-enabled installation of PyTorch and matching torchvision. The 13 manifests record Python 3.13.18, PyTorch 2.14.1+cu130 and an NVIDIA L4. The upstream [requirements.txt](requirements.txt) pins an older PyTorch release. The robustness scripts use `torch.amp.autocast`. For a fresh environment, select the [PyTorch build for your GPU](https://pytorch.org/get-started/locally/) and install the remaining packages.

```bash
python3 -m pip install numpy Pillow opencv-python-headless scipy
python3 -c 'import torch, torchvision, cv2; print(torch.__version__, torch.cuda.is_available())'
```

[model.py](model.py) initializes ImageNet weights before loading a checkpoint. Allow the first run to download `resnet50-19c8e357.pth` or populate the PyTorch Hub checkpoint cache in advance.

Obtain [GenImage](https://github.com/GenImage-Dataset/GenImage) from the project or the [dataset mirror](https://huggingface.co/datasets/jzousz/GenImage) at revision `71c983e6`. Evaluation needs `genimage_test.zip`. Training also needs the split archives in `stable_diffusion_v_1_5/`. Put the working data on local SSD. The [preparation script](scripts/prepare_genimage_links.py) expects `unzip` and uses `7z` for the training shards.

```bash
python3 scripts/prepare_genimage_links.py \
  --drive-datasets-dir /path/to/archives --work-dir /content/data --test-only
export DATA=/content/data/GenImage
```

For training, omit `--test-only`. For an existing dataset, set `DATA` to the root containing `<subset>/val/{ai,nature}/` for BigGAN, Midjourney, Wukong, Stable_Diffusion_v1.4, Stable_Diffusion_v1.5, ADM, GLIDE and VQDM. Training reads `Stable_Diffusion_v1.5/train/{ai,nature}/`.

### Checkpoints

The commands below use the full archive. Published checkpoint names differ from the `Network_best.pth` filenames written by training. The SHA-256 value in each run manifest identifies the corresponding file.

| Detector | Filename in `Result/model/` | Input mode | Training |
|---|---|---|---|
| LOTA | `repro_sdv5_scaling_patch32_best.pth` | `low3` | Scaling model, 30 epochs, selected epoch 28 |
| LOTA-AugFT | `def_augft_sdv5_best.pth` | `low3` | Four further epochs with augmented images |
| LOTA-DualPlane | `def_dualplane_sdv5_best.pth` | `dual6` | Four further epochs with low and middle bits |
| LOTA-Gate | `def_gate_sdv5_best.pth` | `dual6_gate` | Three epochs training the head over frozen experts |

### Evaluate the released models

Set `DATA` as above and download the full archive first. Run the following block in Bash with an unused output directory. It evaluates the clean reproduction once and then runs each robustness protocol for all four models. The sampled sets can overlap, so the three evaluation sizes should be read separately.

```bash
set -euo pipefail
weights="$PWD/runs/v1.0-full/Result/model"
out="$PWD/runs/paper-eval"
base="$weights/repro_sdv5_scaling_patch32_best.pth"
mkdir -p "$out"

python3 test.py --choices 1 1 1 1 1 1 1 1 \
  --image_root "$DATA" --load "$base" --save_path "$out/clean100k" \
  --bit_mode scaling --patch_size 32 --patch_mode max \
  --val_batchsize 64 --num_workers 8 --seed 42 --gpu_id 0

evaluate_detector() {
  local name="$1" mode="$2" checkpoint="$3"
  local scores=(gradient local_entropy)
  if [[ "$name" == repro ]]; then
    scores+=(fft_hf_energy)
  fi
  python3 src/robustness/eval_corruptions.py \
    --image-root "$DATA" --weights "$checkpoint" --bit-plane-mode "$mode" \
    --output-dir "$out/${name}_sub8k" --per-class 500 --seed 42 \
    --scores "${scores[@]}" --ks 1 3 5 --aggregations mean vote \
    --batch-size 32 --micro-batch-size 128 --num-workers 8 --amp --gpu-id 0

  python3 src/robustness/eval_whitebox_pgd.py \
    --image-root "$DATA" --weights "$checkpoint" --bit-plane-mode "$mode" \
    --output-dir "$out/${name}_sub1600" --per-class 100 --seed 42 \
    --eps-list 2 4 8 --pgd-steps 10 --batch-size 16 --gpu-id 0
}

evaluate_detector repro low3 "$base"
evaluate_detector augft low3 "$weights/def_augft_sdv5_best.pth"
evaluate_detector dualplane dual6 "$weights/def_dualplane_sdv5_best.pth"
evaluate_detector gate dual6_gate "$weights/def_gate_sdv5_best.pth"
```

Each run writes `metrics.json` and `run_manifest.json`. The two robustness evaluators also write `summary.csv`. Check `success`, the commit and the weight hash before comparing results. Fresh runs record their own paths and current Git commit. For the precise historical invocations, use the manifests in the download.

<details>
<summary>Train the four models from the Stable Diffusion v1.5 split</summary>

The training split contains 319,274 images. Start with the ImageNet-initialized baseline. Both fine-tuning runs use its best checkpoint, and gate training uses the baseline and DualPlane checkpoints. These commands start fresh. The recorded baseline and AugFT runs resumed from earlier checkpoints, so their final manifests include a resume argument.

```bash
set -euo pipefail
train="$PWD/runs/paper-train"
mkdir -p "$train"
python3 train.py --choices 0 0 0 0 1 0 0 0 \
  --image_root "$DATA" --save_path "$train/repro" \
  --bit_mode scaling --patch_size 32 --patch_mode random \
  --epoch 30 --batchsize 64 --val_batchsize 64 --lr 1e-4 \
  --num_workers 8 --seed 42 --gpu_id 0 --amp --cudnn_benchmark

for defense in aug_ft dual_plane; do
  python3 src/robustness/train_robust.py --defense "$defense" \
    --image-root "$DATA" --init-weights "$train/repro/Network_best.pth" \
    --save-path "$train/$defense" --epochs 4 --batch-size 64 --lr 5e-5 \
    --max-val-per-class 2000 --num-workers 8 --seed 42 --gpu-id 0 \
    --amp --cudnn-benchmark
done

python3 src/robustness/train_gate.py --image-root "$DATA" \
  --clean-weights "$train/repro/Network_best.pth" \
  --robust-weights "$train/dual_plane/Network_best.pth" \
  --save-path "$train/gate" --epochs 3 --batch-size 64 --lr 3e-4 \
  --clean-weight 2.0 --gate-loss-weight 0.3 --refiner-loss-weight 0.3 \
  --max-val-per-class 2000 --num-workers 8 --seed 42 --gpu-id 0 \
  --amp --cudnn-benchmark
```

</details>

## Appendix B run index

Table 2 in Appendix B identifies 13 runs by directory and source commit. Match runs by ID and commit when using an older copy of `EXPERIMENTS.md`. Its figure and table numbers can refer to an earlier draft. The released experiments span three commits. A checkout of [53572d6](https://github.com/Qingyun0118/LOTA/tree/53572d6) contains all four model definitions.

| Paper location | Directory under `Result/` | Commit |
|---|---|---|
| Section 4.1, baseline evaluation | `20261213_repro_eval_sdv5_trained_full100k` | `51278b6` |
| Section 4.1, baseline training | `20261213_repro_train_sdv5_official` | `51278b6` |
| Section 3.3, AugFT | `20261214_def_train_augft_sdv5` | `965231a` |
| Section 3.3, DualPlane | `20261214_def_train_dualplane_sdv5` | `965231a` |
| Figures 1 and 4c, Gate | `20261214_def_train_gate_sdv5` | `53572d6` |
| Figures 2–4 and Table 1, LOTA | `20261214_atk_corruptions_lsb_repro_sub8k` | `965231a` |
| Figures 3–4 and Table 1, AugFT | `20261214_def_eval_corruptions_augft_sub8k` | `965231a` |
| Figures 3–4 and Table 1, DualPlane | `20261214_def_eval_corruptions_dualplane_sub8k` | `965231a` |
| Figures 3–4 and Table 1, Gate | `20261214_def_eval_corruptions_gate_sub8k` | `53572d6` |
| Figure 5, LOTA | `20261214_atk_whitebox_bpda_repro_sub1600` | `965231a` |
| Figure 5, AugFT | `20261214_def_eval_whitebox_augft_sub1600` | `965231a` |
| Figure 5, DualPlane | `20261214_def_eval_whitebox_dualplane_sub1600` | `965231a` |
| Figure 5, Gate | `20261214_def_eval_whitebox_gate_sub1600` | `53572d6` |

<details>
<summary>Verify the extracted release against this index</summary>

After the download step, run this check from the repository root. It reads the index above and verifies the original run IDs, commit prefixes, seed, completion status and expected result files. In the full archive, it also matches the four checkpoint digests to the training and evaluation manifests.

```bash
python3 - <<'PY'
import json
import os
import re
from pathlib import Path

root = Path(os.environ["RESULTS"])
index = Path("README.md").read_text(encoding="utf-8")
runs = dict(re.findall(r"`(2026121[34]_\w+)` \| `([0-9a-f]{7})`", index))
assert len(runs) == 13, "Expected the 13 entries from Appendix B"
digests = set()
for name, commit in runs.items():
    folder = root / name
    m = json.loads((folder / "run_manifest.json").read_text())
    assert m["exp_id"] == name and m["git_commit"].startswith(commit), name
    assert m["success"] and not m["git_dirty"] and m["seeds"] == [42], name
    assert (folder / "metrics.json").is_file(), name
    if name.endswith(("_sub8k", "_sub1600")):
        assert (folder / "summary.csv").is_file(), name
    digests.add(m["weights"]["sha256"])
assert len(digests) == 4
if (root / "model" / "SHA256SUMS.txt").is_file():
    checks = (root / "model" / "SHA256SUMS.txt").read_text().splitlines()
    assert digests == {line.split()[0] for line in checks if line.strip()}
print("Verified 13 Appendix B runs and four distinct checkpoint references.")
PY
```

</details>

## Upstream work

Our experiments build on Wang et al.'s [LOTA paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_LOTA_Bit-Planes_Guided_AI-Generated_Image_Detection_ICCV_2025_paper.html) and code. The baseline in our study uses the reproduced SD 1.5 checkpoint. The original authors' pretrained weights are listed separately below.

<details>
<summary>Upstream checkpoints, acknowledgments and citation</summary>

- Baidu Netdisk · [Stable_Diffusion_v1.4](https://pan.baidu.com/s/1H0IceEHzpB_ADh5J487bkA?pwd=imjw) (code `imjw`) | [Stable_Diffusion_v1.5](https://pan.baidu.com/s/1h9qN-tWjZrXT1wQsHhZBpw?pwd=a942) (code `a942`)
- Google Drive · [Stable_Diffusion_v1.4](https://drive.google.com/file/d/1KLKkdRhQxZGClAxo4yK8D90FXPVYw02y/view?usp=drive_link) | [Stable_Diffusion_v1.5](https://drive.google.com/file/d/1ZY6pKYkLSWDKXoiCnPtgeFD5xs4VS5F0/view?usp=drive_link)

The original code also draws on [CNNDetection](https://github.com/PeterWang512/CNNDetection), [PatchCraft](https://github.com/cvlcgabriel/PatchCraft) and [SSP](https://github.com/bcmi/SSP-AI-Generated-Image-Detection).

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

</details>
