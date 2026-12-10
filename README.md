<div align="center">

# TextMAE: Text-Guided Masked Autoencoders for Low-Bitrate Image Compression

**TextMAE tests whether selected image patches and a short caption can support low-bitrate reconstruction.**

**Minh Khang Tran and Khoi Tran** &middot; Research project, 2023 to 2024 &middot; Mentored by Dr. Thang Nguyen, FPT Software AI Center

[![Portfolio](https://img.shields.io/badge/Portfolio-Research-A34730)](https://tmkhang1999.github.io/research.html#textmae)
[![License](https://img.shields.io/badge/License-Unlicense-292724)](LICENSE)

<img src="assets/2.png" width="85%" alt="Masked inputs and reconstructions on Kodak">

</div>

**Figure 1.** Historical Kodak examples with dropped patches and decoded images. Their displayed bit rates have not been reverified.

## In short

| | |
|:--|:--|
| **Problem** | Conventional codecs also spend bits on regions a learned decoder might predict from nearby patches. |
| **Goal** | Test whether sending selected patches and a caption can reconstruct an image at a low rate. |
| **Idea** | Select patches, code them with a Masked Autoencoder and entropy model, then refine the decoded image with caption guidance. |
| **Result** | Historical experiments on two Kodak images reported about **22 dB at 0.02 bpp** before refinement. The original rate cannot be verified because patch-position bits may be missing; the present evaluator counts them as one byte per index. |

The original checkpoints are unavailable and the code changed after those experiments. The chart below is a record of that small study, not a verified comparison of complete file sizes. See [Limitations](#limitations) before interpreting the rate-distortion curve.

<p align="center">
  <img src="assets/figures/overview.svg" width="100%" alt="TextMAE overview: select patches, code them, decode, refine with a caption">
</p>

**Figure 2.** TextMAE in three stages: select patches, code them with the learned codec, and refine the decoded image with a caption.

## How it works

1. Score each 16 x 16 patch for structure and texture, then keep 144 of 196 patches.
2. Code the kept patches with an MAE and entropy model. The current evaluator also sends 196 one-byte patch indices.
3. Rebuild the image, then use a BLIP caption to guide an SDXL refiner. The refiner can add plausible detail that differs from the original.

<details>
<summary>Model, patch selection and refinement details</summary>

Four terms are used throughout. **bpp** (bits per pixel) is the file size divided by the number of pixels, so lower means a smaller file. **PSNR** (in dB) measures how close the decoded image is to the original, so higher means a more faithful image. **MAE** (Masked Autoencoder) is a Vision Transformer trained to rebuild an image from a few visible patches; here it encodes the kept patches and fills in the dropped ones. **LIC** (learned image compression) is the part that turns features into a small bitstream: transforms, a quantizer and an entropy coder.

1. A patch-selection rule that scores each patch by structure and texture and drops the patches a decoder can infer from their neighbours.
2. A learned codec that pairs a Masked Autoencoder (ViT-B) with a hyperprior and channel-wise entropy model, so only the kept patches are coded.
3. Caption-guided refinement: a one-sentence BLIP caption (about 0.009 bpp) steers an SDXL refiner at the decoder.

Figure 2 shows the three stages. Peach boxes are trained components, butter boxes are handcrafted selection or entropy coding, and white boxes are frozen pretrained models. Historical rates on arrows have the same accounting limit described above.

**First, patch selection.** Every 16x16 patch receives a score: the product of a *structure* score (quad-tree segmentation) and a *texture* score (absolute Laplacian), normalised to [0, 1]. Smooth patches score low because the decoder can infer them from their neighbours. The default *percentile sampling* keeps 144 of 196 patches: it always keeps the top score bucket and shares the rest of the budget across the other buckets by the softmax of their mean score. A *multinomial* variant samples patches in proportion to their score.

<p align="center">
  <img src="assets/figures/patch_selection.png" width="100%" alt="Patch scores and selection on kodim23">
</p>
**Figure 3.** Scoring and selection on Kodak `kodim23`. Gray patches are dropped before encoding; the eyes, beaks and feather edges are kept.

**Second, the learned codec.** The MAE backbone (ViT-B) encodes only the kept patches. A hyperprior and channel-wise entropy model code the latent features. The decoder needs the patch positions as side information; the current evaluator sends each of the 196 indices as one byte. It inserts mask tokens at the dropped positions and predicts the full image. Training uses a rate-distortion loss:

$$
\mathcal{L} = \underbrace{\mathbb{E}\left[-\log_2 p(\hat y \mid \hat z) - \log_2 p(\hat z)\right] / N_{\text{pixels}}}_{\text{rate (bpp)}} + \lambda \left(0.25\,(1-\mathrm{SSIM}) + 10\,\lVert x-\hat x\rVert_1 + 0.1\,\mathcal{L}_{\text{VGG}}\right)
$$

<p align="center">
  <img src="assets/figures/codec.svg" width="100%" alt="MAE codec and entropy model">
</p>
**Figure 4.** Detail of the learned codec. (a) The MAE (ViT) encoder and the LIC transform <i>g<sub>a</sub></i> map the kept patches to the latent <i>y</i>, which is quantized (Q) and arithmetic-coded (AE / AD); <i>g<sub>s</sub></i> and the MAE decoder reconstruct the image, inserting mask tokens at the dropped positions. (b) The LIC entropy model predicts a Gaussian (&mu;, &sigma;) for every latent.

**Third, text guidance.** BLIP describes the original image in one sentence. At the decoder, the Stable Diffusion XL refiner uses that caption to add plausible detail. The current evaluation code counts latent and patch-position bits; it does not include caption or container metadata in its bpp output.

<p align="center">
  <img src="assets/figures/refinement.jpg" width="85%" alt="Decoded vs caption-guided refinement">
</p>
**Figure 5.** A real run of this stage on an Apple M3 Pro (<code>tools/refine_example.py</code>). The caption <i>"there are two parrots that are standing next to each other"</i> costs 58 bytes (+0.009 bpp). The refiner restores feather texture and a sharp eye, but it redraws the facial stripes differently from the original.


</details>

## Results

<p align="center">
  <img src="assets/figures/rd_kodak.png" width="85%" alt="Rate-distortion on two Kodak images">
</p>

**Figure 6.** Historical rate-distortion results on two 224 x 224 Kodak images, before refinement. The TextMAE checkpoints are unavailable, and their rates may omit patch-position bits; the curves cannot establish a fair file-size comparison with JPEG or WebP.

| Image | Low rate | Medium rate | High rate |
|:------|:------:|:------:|:------:|
| Aircraft (kodim20) | 0.020 bpp / 22.44 dB | 0.07 bpp / 25.6 dB | 0.15 bpp / 27.8 dB |
| Parrots (kodim23)  | 0.018 bpp / 22.2 dB  | 0.06 bpp / 26.1 dB | 0.12 bpp / 27.5 dB |

**Table 1.** Historical TextMAE PSNR and reported rate at three operating points on two Kodak images, before refinement. Rates have not been reverified.

The historical numbers suggest that selected-patch coding is worth testing, but the missing position-bit accounting prevents a supported claim that TextMAE beats JPEG or WebP at equal complete file size.

<p align="center">
  <img src="assets/1.png" width="85%" alt="Kodak aircraft">
</p>

## Limitations

- **The evaluation is small.** It covers two Kodak images at three rates, and no run without patch dropping was done, so the contribution of each idea is not measured.
- **Generated detail is plausible, not faithful.** The refiner invents texture that fits the caption (see the facial stripes above). It can look better while scoring lower in PSNR, so a perceptual metric such as LPIPS or FID would judge it more fairly.
- **The historical rates may omit patch positions.** The previous Huffman representation needed 1,508 bits for 196 distinct indices, about 0.030 bpp at 224 x 224, and its code table was not counted. The current evaluator uses 196 bytes, or 0.031 bpp, without a code table. Neither version's bpp output includes the caption (58 bytes in the example, about 0.009 bpp) or container metadata.
- **The decoder is heavy.** BLIP and SDXL need about 8 GB of weights, and refining one 1024 x 1024 image takes about a minute on an M3 Pro (64 and 82 s in two runs). This suits archival storage more than real-time use.
- **The code changed after the experiments.** Three bugs were fixed: the decoder is now placed correctly (each kept token was one position off), the texture map uses the original image, and ties between equal scores are broken at random. The old checkpoints are therefore not compatible and would need retraining.

## Next steps

1. Evaluate on all of Kodak and add a run without patch dropping, so the contribution of each idea is measured.
2. Sort the kept tokens by index to send a 196-bit mask instead of one byte per position, and retrain.
3. Report a perceptual metric (LPIPS or FID) next to PSNR for the refined images.

## Quick start

```bash
git clone https://github.com/tmkhang1999/TextMAE-Image-Compression.git && cd TextMAE-Image-Compression
bash scripts/setup.sh                                                    # dependencies (timm 0.4.5) and MAE weights

bash scripts/scores.sh datasets/kodak_train datasets/kodak_test         # patch scores, once per dataset
bash scripts/train.sh datasets/kodak_train weights                      # train the codec
bash scripts/evaluate.sh weights/best_model.pth datasets/kodak results  # latent and position bits; no caption/container
bash scripts/refine.sh datasets/kodak results results_refined          # BLIP caption + SDXL (CUDA, MPS or CPU)
```

Every script prints its options when run without arguments, and `python -m src.training --help` lists all training options (`--model`, `--num_keep_patches`, `--patch_selection`, `--pretrained`, `--lambda`). Training expects `datasets/<name>/{train,val}/*.png` and testing `datasets/<name>/*.png`; the scores go to `datasets/<name>_scores/`, and the Kodak images are included. `python -m tools.figures.make_figures` rebuilds the figures of this README.

```
models/    TextMAE (MAE + LIC), patch selection, text guidance (BLIP, SDXL)
src/       training.py, inference.py, refine.py, scores.py, losses/, utils/
scripts/   train.sh, evaluate.sh, refine.sh, scores.sh, setup.sh
tools/     figures/ (README figures), prepare_imagenet.py
```

## Related work

TextMAE builds on the hyperprior and channel-wise entropy models of Ball&eacute; et al. (2018) and Minnen & Singh (2020), and on the Masked Autoencoder of He et al. (2022). Text-guided compression at ultra-low bit rates appeared in parallel: Text + Sketch (Lei et al., 2023) and PerCo (Careil et al., ICLR 2024) send a caption and regenerate the image with a diffusion model. TextMAE differs in that it keeps a conventional codec for the important patches and uses the caption only to refine the result, so the output stays anchored to the transmitted pixels.

## Acknowledgements and citation

This project builds on [MAE](https://github.com/facebookresearch/mae), [CompressAI](https://github.com/InterDigitalInc/CompressAI), [BLIP](https://github.com/salesforce/BLIP) and the [Stable Diffusion XL refiner](https://github.com/Stability-AI/generative-models).

```bibtex
@misc{tran2023textmae,
  author       = {Minh Khang Tran and Khoi Tran},
  title        = {TextMAE: Text-Guided Masked Autoencoders for Low-Bitrate Image Compression},
  year         = {2023},
  howpublished = {\url{https://github.com/tmkhang1999/TextMAE-Image-Compression}}
}
```
