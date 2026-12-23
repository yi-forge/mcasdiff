# MCAS-Diff: Measurement-Constrained Arbitrary-Scale Diffusion for MRI Super-Resolution

Official implementation of **MCAS-Diff** by Kaiyi Wang, Chunsheng Yang, Mengrui Miao, Quan Tao, and Limin Zheng.

MCAS-Diff performs arbitrary-scale super-resolution for single-modality MRI. For each anatomy and target grid, a single model supports multiple input resolutions.

## Requirements

The experiments used Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, and CUDA 12.1. After installing PyTorch and torchvision, install the remaining dependencies with the following command.

```bash
python -m pip install fastmri==0.1.1 numpy scipy scikit-image PyYAML Pillow imageio matplotlib tensorboardX tqdm
```

## Clone

```bash
git clone https://github.com/yi-forge/mcasdiff.git
cd mcasdiff
```

## Dataset

### fastMRI

We used brain AXT2 and knee PD scans from [fastMRI](https://fastmri.med.nyu.edu/).

Save each preprocessed slice in a `.mat` file as a variable named `img` with shape `[2, H, W]`. The two channels store the real and imaginary parts of the same slice, respectively. For magnitude-only brain images, set the imaginary part to zero.

## Usage

Run the scripts from the repository root using your local data and checkpoint paths. Before running, replace the `/path/to/...` dataset and experiment paths and the `<...>` checkpoint placeholders in the YAML configuration files with paths on your machine.

### Training

Run `train.py` with a configuration from `configs/train/`. For example, `brain_256.yml` trains the brain model on a 256 × 256 target grid.

### Testing

Choose a configuration from `configs/infer/` and provide a checkpoint for the corresponding anatomy and target grid. Use the 256 × 256 model for 4× and 6.4× super-resolution and the 320 × 320 model for 5× and 8×.
