# IF-U-NoPo: Intrinsic-Free Multi-View NoPoSplat

Fully feed-forward 3D reconstruction from multiple **unposed, uncalibrated**
RGB images: no camera poses, no intrinsics, no test-time optimization.
Built on [NoPoSplat](https://github.com/cvg/NoPoSplat), developed as a course
project for **3D Vision** at ETH Zurich.

**Team:** Yihua Li, Chenhuan Cai, Haoliang Shang, Jiayi Chen
**Report:** [assets/IF_U_NoPo_report.pdf](assets/IF_U_NoPo_report.pdf)

## What this adds on top of NoPoSplat

- **Multi-view global fusion.** NoPoSplat's two-view decoder is replaced by a
  Fast3R-inspired global fusion transformer (24 layers, all-to-all attention)
  that processes many unposed views in a single forward pass. Image-index
  positional embeddings identify the source view of each token and mark the
  canonical reference; an index-pool sampling strategy improves generalization
  to view counts beyond those seen in training. All Gaussians are predicted
  directly in the canonical frame of the first view.
- **Intrinsic-free operation.** A differentiable intrinsic estimator
  (NeWCRFs backbone) predicts per-pixel incidence fields, which are projected
  into embeddings and fused with the image tokens. This removes the need for
  ground-truth camera intrinsics.

Everything else (ViT encoder, DPT-style Gaussian heads, camera conventions,
dataset preparation) follows upstream NoPoSplat.

## Results (RealEstate10K)

Intrinsic-estimation ablation, 4 input views:

| Method                       | PSNR ↑ | SSIM ↑  | LPIPS ↓ |
|------------------------------|--------|---------|---------|
| w/ ground-truth intrinsics   | 23.84  | 0.8043  | 0.1885  |
| w/o intrinsics               | 22.43  | 0.7465  | 0.2190  |
| **Ours (estimated)**         | **22.61** | **0.7536** | **0.2111** |

Our intrinsic estimation consistently outperforms the no-intrinsic baseline
on all three metrics and narrows the gap to the model trained with
ground-truth intrinsics. With four input views, reconstruction quality is
comparable to the four-view variant of vanilla NoPoSplat. See the report for
qualitative comparisons and validation curves.

## Work distribution

As stated in the report: Chenhuan Cai, Yihua Li proposed the intrinsic estimation
module; Haoliang Shang, Yihua Li, and Jiayi Chen implemented the fusion
transformer module and the image-index positional embeddings.

## Installation

Python 3.10+, PyTorch 2.1.2, CUDA 11.8 (higher versions should also work).

```bash
git clone https://github.com/Li-Yihua/MV-NoPoSplat
cd MV-NoPoSplat
conda create -y -n ifunopo python=3.10
conda activate ifunopo
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Download the [MASt3R](https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth)
weights into `pretrained_weights/`. Optional RoPE CUDA kernels: see the
[NoPoSplat README](https://github.com/cvg/NoPoSplat#installation).

## Datasets

See [DATASETS.md](DATASETS.md). No dataset files are redistributed here.

## Running

```bash
# Training (4 input views, RealEstate10K)
python -m src.main +experiment=re10k_fast3r_4view.yaml

# Evaluation (novel view synthesis)
python -m src.main +experiment=re10k_fast3r_4view.yaml mode=test \
  dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
  checkpointing.load=〈checkpoint path〉 test.save_image=true
```

## Acknowledgements

Built on [NoPoSplat](https://github.com/cvg/NoPoSplat) (Ye et al., 2024).
The global fusion design draws on [Fast3R](https://arxiv.org/abs/2501.13928);
the intrinsic estimator builds on incidence fields from
[Tame a Wild Camera](https://arxiv.org/abs/2306.10988) (NeurIPS 2023).
Upstream NoPoSplat in turn builds on pixelSplat, DUSt3R, and CroCo.
This repository retains the upstream license; see [LICENSE](LICENSE).

## Citation

This is a course project, not a publication. If you use this code, please
cite the original NoPoSplat paper:

```bibtex
@article{ye2024noposplat,
  title   = {No Pose, No Problem: Surprisingly Simple 3D Gaussian Splats from Sparse Unposed Images},
  author  = {Ye, Botao and Liu, Sifei and Xu, Haofei and Xueting, Li and Pollefeys, Marc and Yang, Ming-Hsuan and Songyou, Peng},
  journal = {arXiv preprint arXiv:2410.24207},
  year    = {2024}
}
```