# SeedVR2 Destripe

![SeedVR2 Destripe — vertical stripe correction for ComfyUI](assets/cover.png)

[![Latest release](https://img.shields.io/github/v/release/Zoltar358-ComfyUI/ComfyUI-SeedVR2-Destripe?label=latest&color=46ddbe)](https://github.com/Zoltar358-ComfyUI/ComfyUI-SeedVR2-Destripe/releases/latest)

Reduce regular vertical bands without blurring the whole image. The node estimates a repeating brightness offset from nearby columns at the same position in each stripe cycle. It subtracts that offset equally from RGB channels. No additional models or downloads are required.

**1.0.1** — Registry cover and icon. Image processing is unchanged.

## Install

Run `comfy node install seedvr2-destripe` once available on the Registry, or clone this repository into `ComfyUI/custom_nodes`. Restart ComfyUI and search for **SeedVR2 Destripe (Zoltar358)** under **Zoltar358 → Image**. Install only one copy.

## Connect

`SeedVR2 output → SeedVR2 Destripe → Watermark or Save Image`

Apply before resizing. Use the same image at 100% zoom to compare with bypass. Start with the defaults tested on a SeedVR2 7B FP16 portrait.

| Setting | Default | How to adjust |
|---|---:|---|
| spacing | 16 | Distance between bands in output pixels. Match the artifact, not the VAE tile size. |
| strength | 1.0 | Zero bypasses. Reduce if bands reverse or fabric changes. |
| detail_protection | 1.0 | Increase to give textured regions less influence on the estimate. |
| skin_only | on | Soft warm RGB mask, not face detection. May miss skin under some lighting or include warm objects. Disable for full-frame correction. |

Uses ComfyUI's PyTorch, automatically selecting CUDA when available. Accepts IMAGE batches. Regular textures at the selected spacing may be affected. Not intended for irregular seams or horizontal lines.
