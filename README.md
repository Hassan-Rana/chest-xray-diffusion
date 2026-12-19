# Synthetic chest X-rays for data augmentation

A **class-conditional diffusion model** (DDPM with classifier-free guidance) that generates synthetic
chest X-rays of normal lungs and pneumonia. The question it answers: **does training on synthetic
X-rays help a pneumonia classifier?**

Course project for Generative Networks, MSc Data Science, University of Debrecen. Written in PyTorch
and run on Google Colab (one T4 GPU).

![synthetic samples](figures/synthetic_samples.png)

## Pipeline

1. **Data**: Kaggle *Chest X-Ray Images (Pneumonia)*, 5,856 images. The official validation split
   (16 images) is merged into training and a stratified 10 % validation set is drawn. Images are
   64 × 64 px grayscale. The test set (624 images) is never shown to the diffusion model.
2. **Conditional U-Net** (9.0 M parameters): sinusoidal time embedding, a learned class embedding in
   every residual block, self-attention at 16 × 16, a cosine noise schedule and EMA weights.
   10 % label dropout teaches the same network the unconditional score that classifier-free guidance
   needs.
3. **Sampling**: DDIM, 50 steps, guidance ε̂ = ε(x, ∅) + w · (ε(x, y) − ε(x, ∅)).
4. **Memorisation check**: distance from each synthetic image to its nearest training image.
5. **Usefulness**: 10,000 synthetic images (w = 2, balanced classes) are generated. An ImageNet-pretrained ResNet-18 is trained on real, real + synthetic and
   synthetic-only data. Real data is used at 10 %, 25 % and 100 % of the training set, over 3 seeds,
   and the classifier is always tested on the real test set.
6. **Image quality**: Inception FID, plus a *domain FID* computed in the feature space of an X-ray
   classifier.

## Results (v1)

**Guidance sweep.** Each row uses the same starting noise and only the guidance weight w changes.
Higher w makes the classes more distinct but less varied.

![guidance sweep](figures/guidance_sweep.png)

**Does synthetic data help the classifier?** Test-set results, mean ± std over 3 seeds:

| Training data | Balanced accuracy | AUC |
|---|---:|---:|
| 10 % real | 0.856 ± 0.012 | 0.957 ± 0.008 |
| 10 % real + equal amount synthetic | **0.881 ± 0.024** | 0.959 ± 0.005 |
| 25 % real | 0.846 ± 0.019 | 0.964 ± 0.007 |
| 25 % real + equal amount synthetic | 0.868 ± 0.020 | 0.960 ± 0.006 |
| 100 % real | 0.856 ± 0.014 | **0.973 ± 0.002** |
| 100 % real + equal amount synthetic | 0.865 ± 0.020 | 0.968 ± 0.004 |
| **Synthetic only** (4,708 images, as many as the real set) | 0.863 ± 0.025 | 0.955 ± 0.008 |

![usefulness](figures/usefulness.png)

What this shows:

* **A classifier trained only on synthetic X-rays matches one trained on all the real ones** in balanced
  accuracy (0.863 vs 0.856), and reaches an AUC of 0.955 against 0.973. The generator has captured
  most of what separates the two classes.
* **Adding synthetic images raises balanced accuracy by about 2.5 points with little real data**, and
  the best ratio is 1 : 1. The AUC does not move, though, and the gains are within the spread between
  seeds. Part of the balanced-accuracy gain likely comes from the synthetic set being class-balanced,
  which shifts the decision threshold, rather than from new information. v2 is designed to separate
  these effects (see below).
* **No memorisation.** Synthetic images are *further* from their nearest training image (median L2
  distance 1,697) than real unseen test images are (1,505), so the model is not copying patients.

**Image quality.** Both sets are compared with the real test set at the same size and class mix:

| Set | Inception FID | Domain FID |
|---|---:|---:|
| Real training images (floor) | 27.9 | 408 |
| Synthetic, w = 2 | 48.2 | 449 |

![FID vs guidance](figures/fid_vs_guidance.png)

Both FIDs are lowest at w = 1 (Inception 45.2, domain 110) and rise steadily with stronger guidance.
At w = 5 they reach 52.5 and 992, a sign that guidance trades diversity for class sharpness.

**Known problems in v1** (visible in the sample grids): some pneumonia samples come out almost black or
almost white. The dataset's exposure varies a lot between machines, and ε-prediction fixes a wrong
global brightness early in sampling.

## v2: designed fixes, not yet trained

`notebooks/xray_diffusion_v2.ipynb` changes one thing for each v1 problem:

| v1 problem | v2 change |
|---|---|
| near-black / near-white samples | per-image contrast normalisation, **v-prediction**, and an automatic filter for degenerate samples |
| less varied synthetic set | training set generated at w = 1 (best FID) |
| pretrained ResNet already at its ceiling | an extra small CNN trained **from scratch**, and a 5 % data setting |
| gain partly a threshold shift | threshold tuned on validation, plus a separate "balance only" strategy |
| only mixing tried | four strategies: real · mix · balance · pretrain on synthetic → fine-tune on real |
| 3 seeds, no statistics | 5 seeds with paired t-tests |
| biased domain-FID floor | feature classifier trained without the held-out reference images |

The full v2 run takes about 4 hours on a T4, more than the free Colab compute allowed, so the reported
results are from v1. The v2 notebook resumes from Google Drive after a disconnect, so it can be run over
several sessions.

## Run it

Open a notebook in Google Colab, choose a GPU runtime and run all cells. The dataset downloads
automatically through `kagglehub`. Set `QUICK = True` first for a 10-minute end-to-end test.

```
notebooks/xray_diffusion_augmentation.ipynb   v1, with all outputs (the results above)
notebooks/xray_diffusion_v2.ipynb             v2, improved design
results/v1_results.md                         all v1 numbers in tables
figures/                                      figures exported from the v1 notebook
```

## Limitations

64 × 64 px resolution, one dataset from one hospital (the generator may also learn
hospital-specific artefacts), and 3 seeds in v1. Synthetic medical images are a research tool here,
not a replacement for real clinical data.

Muhammad Hassan · MSc Data Science, University of Debrecen
