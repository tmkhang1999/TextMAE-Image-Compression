<div align="center">

# TextMAE: Text-Guided Masked Autoencoders for Low-Bitrate Image Compression

**TextMAE sends only the informative patches of an image plus one sentence of text, and a decoder rebuilds the rest.**

**Khang Tran** with **Khoi Tran** &middot; Mentored project (Dr. Thang Nguyen, FPT Software AI Center), Sep 2023 to Mar 2024

[![Portfolio](https://img.shields.io/badge/Portfolio-tmkhang1999.github.io-181717)](https://tmkhang1999.github.io)
[![Research page](https://img.shields.io/badge/Project-Research_page-181717)](https://tmkhang1999.github.io/research.html)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C)
![License](https://img.shields.io/badge/License-Unlicense-lightgrey)

<img src="assets/figures/readme/overview-anim.svg" width="100%" alt="Animated TextMAE overview: select patches, code them with the MAE and LIC codec, decode, then refine with SDXL guided by a BLIP caption sent as text">

</div>

**Figure 1.** TextMAE on Kodak image kodim23. The encoder keeps the 144 most informative of 196 patches (gray means dropped) and codes them with a learned codec. A one-sentence caption is sent as plain text. The decoder fills in the dropped patches, and a diffusion refiner uses the caption to restore detail.

## Overview

Most image codecs spend the same effort on every region, including smooth sky and blurred background that a neural network can fill in by itself. We ask whether a codec can send only the informative patches and rebuild a good image at very low bit rates. TextMAE drops the easy patches and codes the rest with a learned codec. It adds a one-sentence caption, so that a diffusion model can restore detail.

## Contributions

1. **A patch score** that multiplies a structure score (quad-tree segmentation) and a texture score (absolute Laplacian), so smooth patches are dropped and edges are kept.
2. **A Masked Autoencoder codec.** A ViT-B Masked Autoencoder (MAE) encodes only the kept patches and predicts the dropped ones, and a learned image compression (LIC) part turns the features into a small bitstream.
3. **Caption-guided refinement.** A BLIP caption travels with the bitstream as plain text and guides a Stable Diffusion XL refiner at the decoder.

Terms used below. **MAE** (Masked Autoencoder) is a Vision Transformer trained to rebuild an image from a few visible patches. **LIC** (learned image compression) is the part that turns features into a bitstream: transforms, a quantizer and an entropy coder.

## Method

Figure 1 shows the three stages. Light blue boxes are the MAE backbone and dark blue boxes the LIC part, both trained here. Orange boxes are handcrafted or entropy coding, and white boxes are frozen pretrained models.

**First, patch selection.** Every 16x16 patch receives a score. It is the product of a *structure* score (quad-tree segmentation) and a *texture* score (absolute Laplacian), normalised to [0, 1]. Smooth patches score low because the decoder can infer them from their neighbours. The default *percentile sampling* keeps 144 of 196 patches. It always keeps the top score bucket. It shares the rest of the budget across the other buckets by the softmax of their mean score. A *multinomial* variant samples patches in proportion to their score.

**Second, the learned codec.** It has two parts. The MAE backbone (ViT-B) encodes only the kept patches and, at the end, predicts all patches from them. The LIC part compresses the features. The transform $g_a$ maps the 12 x 12 token grid to the latent $y$. A hyperprior and a channel-wise context model predict a Gaussian for each of 12 slices of $y$. These predictions drive an rANS arithmetic coder.

The decoder must know where the kept patches belong, so their positions are sent as Huffman-coded side information. The decoder inserts a learned mask token at each of the 52 dropped positions and predicts all 196 patches. The codec is trained end to end with a rate-distortion loss. In this loss, $\mathcal{L}_{\text{VGG}}$ compares VGG-16 features and $\lambda$ balances size against quality:

$$
\mathcal{L} = \underbrace{\mathbb{E}\left[-\log_2 p(\hat y \mid \hat z) - \log_2 p(\hat z)\right] / N_{\text{pixels}}}_{\text{rate (bpp)}} + \lambda \left(0.25\,(1-\mathrm{SSIM}) + 10\,\lVert x-\hat x\rVert_1 + 0.1\,\mathcal{L}_{\text{VGG}}\right)
$$

<p align="center">
  <img src="assets/figures/readme/codec-dark.svg" width="100%" alt="MAE codec and entropy model">
</p>

**Figure 2.** Detail of the learned codec. (a) The MAE (ViT) encoder and the LIC transform <i>g<sub>a</sub></i> map the kept patches to the latent <i>y</i>. The latent is quantized (Q) and arithmetic-coded (AE / AD). Then <i>g<sub>s</sub></i> and the MAE decoder rebuild the image and insert mask tokens at the dropped positions. (b) The LIC entropy model predicts a Gaussian (&mu;, &sigma;) for every latent.

**Third, text guidance.** BLIP describes the original image in one sentence, and the caption is sent with the bitstream as plain text. At the decoder, the Stable Diffusion XL refiner runs image-to-image on $\hat x$ with the caption as its prompt, so the detail it adds matches what the image shows. The full rate is the bits of $y$, $z$, the patch positions and the caption, divided by the number of pixels.

<p align="center">
  <img src="assets/figures/patch_selection.png" width="100%" alt="Patch scores and selection on kodim23">
</p>

**Figure 3.** Scoring and selection on Kodak `kodim23`. Gray patches are dropped before encoding. The eyes, beaks and feather edges are kept.

## Results

We tested the model on two Kodak images (kodim20 and kodim23) and show what it does in pictures.

1. **The score keeps what matters.** Heads, beaks and feather edges are kept, and smooth background is dropped (Figure 3).
2. **The decoder fills in the dropped patches.** The decoded image keeps the layout and the colours of the original (Figure 4, middle).
3. **The caption restores texture.** The refiner brings back feather texture and a sharp eye (Figure 4, right).

<p align="center">
  <img src="assets/figures/refinement.jpg" width="85%" alt="Original, decoded and caption-guided refinement, with a zoom on one head">
</p>

**Figure 4.** A real run of the refinement stage on an Apple M3 Pro (`tools/refine_example.py`). The caption "there are two parrots that are standing next to each other" is 58 bytes of text.

## Next steps

1. Judge the refiner with perceptual metrics such as LPIPS and FID.

## Related work

TextMAE builds on the hyperprior and channel-wise entropy models of Ball&eacute; et al. (2018) and Minnen & Singh (2020), and on the Masked Autoencoder of He et al. (2022). Text-guided compression at ultra-low bit rates appeared in parallel: Text + Sketch (Lei et al., 2023) and PerCo (Careil et al., ICLR 2024) send a caption and regenerate the image with a diffusion model. TextMAE differs in that it keeps a conventional codec for the important patches and uses the caption only to refine the result, so the output stays anchored to the transmitted pixels.

## Quick start

```bash
git clone https://github.com/tmkhang1999/TextMAE-Image-Compression.git && cd TextMAE-Image-Compression
bash scripts/setup.sh                                                    # dependencies (timm 0.4.5) and MAE weights

bash scripts/scores.sh datasets/kodak_train datasets/kodak_test         # patch scores, once per dataset
bash scripts/train.sh datasets/kodak_train weights                      # train the codec
bash scripts/evaluate.sh weights/best_model.pth datasets/kodak results  # real bitstream: PSNR, MS-SSIM, bpp
bash scripts/refine.sh datasets/kodak results results_refined          # BLIP caption + SDXL (CUDA, MPS or CPU)
```

Every script prints its options when run without arguments, and `python -m src.training --help` lists all training options (`--model`, `--num_keep_patches`, `--patch_selection`, `--pretrained`, `--lambda`). Training expects `datasets/<name>/{train,val}/*.png` and testing `datasets/<name>/*.png`; the scores go to `datasets/<name>_scores/`, and the Kodak images are included. `python -m tools.figures.make_figures` rebuilds the figures of this README, and `python tools/figures/make_readme_figs.py` then makes their dark, animated versions.

```
models/    TextMAE (MAE + LIC), patch selection, text guidance (BLIP, SDXL)
src/       training.py, inference.py, refine.py, scores.py, losses/, utils/
scripts/   train.sh, evaluate.sh, refine.sh, scores.sh, setup.sh
tools/     figures/ (README figures), prepare_imagenet.py
```

## Citation and acknowledgements

This project was mentored by Dr. Thang Nguyen (FPT Software AI Center) and built together with Khoi Tran. It builds on [MAE](https://github.com/facebookresearch/mae), [CompressAI](https://github.com/InterDigitalInc/CompressAI), [BLIP](https://github.com/salesforce/BLIP) and the [Stable Diffusion XL refiner](https://github.com/Stability-AI/generative-models).

```bibtex
@misc{tran2024textmae,
  author       = {Tran, Khang and Tran, Khoi},
  title        = {TextMAE: Text-Guided Masked Autoencoders for Low-Bitrate Image Compression},
  year         = {2024},
  note         = {Mentored project, FPT Software AI Center, September 2023 to March 2024},
  howpublished = {\url{https://github.com/tmkhang1999/TextMAE-Image-Compression}}
}
```
