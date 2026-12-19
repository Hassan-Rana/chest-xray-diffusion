# v1 results

Chest X-Ray Images (Pneumonia), 64 × 64 px. Train 4,708 (1,214 normal / 3,494 pneumonia), validation 524, test 624 (234 / 390).
Diffusion model: 9.0 M parameters, 40,000 steps, guidance w = 2.0 for the synthetic training pool (5,000 images per class).
Classifier: ImageNet-pretrained ResNet-18, selected by validation AUC, evaluated on the real test set. 3 seeds (mean ± std).

## Classifier results

| Real data | Synthetic : real | Accuracy | Balanced accuracy | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| 10 % | 0 | 0.886 ± 0.008 | 0.856 ± 0.012 | 0.914 ± 0.005 | 0.957 ± 0.008 |
| 10 % | 0.5 | 0.884 ± 0.022 | 0.854 ± 0.029 | 0.913 ± 0.015 | 0.956 ± 0.007 |
| 10 % | 1 | 0.903 ± 0.015 | 0.881 ± 0.024 | 0.926 ± 0.010 | 0.959 ± 0.005 |
| 10 % | 2 | 0.882 ± 0.006 | 0.852 ± 0.009 | 0.912 ± 0.006 | 0.953 ± 0.009 |
| 25 % | 0 | 0.880 ± 0.013 | 0.846 ± 0.019 | 0.911 ± 0.009 | 0.964 ± 0.007 |
| 25 % | 0.5 | 0.865 ± 0.031 | 0.825 ± 0.042 | 0.902 ± 0.020 | 0.962 ± 0.008 |
| 25 % | 1 | 0.882 ± 0.019 | 0.868 ± 0.020 | 0.906 ± 0.021 | 0.960 ± 0.006 |
| 25 % | 2 | 0.881 ± 0.038 | 0.846 ± 0.053 | 0.912 ± 0.024 | 0.965 ± 0.005 |
| 100 % | 0 | 0.889 ± 0.009 | 0.856 ± 0.014 | 0.917 ± 0.005 | 0.973 ± 0.002 |
| 100 % | 0.5 | 0.884 ± 0.020 | 0.848 ± 0.028 | 0.914 ± 0.013 | 0.971 ± 0.005 |
| 100 % | 1 | 0.896 ± 0.014 | 0.865 ± 0.020 | 0.922 ± 0.009 | 0.968 ± 0.004 |
| 100 % | 2 | 0.876 ± 0.025 | 0.838 ± 0.034 | 0.909 ± 0.017 | 0.972 ± 0.003 |
| synthetic only (4,708) | – | 0.892 ± 0.019 | 0.863 ± 0.025 | 0.919 ± 0.014 | 0.955 ± 0.008 |

Synthetic-only / real-only balanced accuracy: 0.863 / 0.856 = 1.01.

## Memorisation

Median L2 distance to the nearest training image: real test images 1504.9, synthetic images 1696.8.

## Image quality (vs the real test set, same size and class mix)

| Set | Inception FID | Domain FID |
|---|---:|---:|
| real train (floor) | 27.88 | 408.24 |
| synthetic, w = 2.0 | 48.24 | 449.22 |

| Guidance w | Inception FID | Domain FID |
|---:|---:|---:|
| 1.0 | 45.21 | 110.29 |
| 1.5 | 46.20 | 243.75 |
| 2.0 | 47.12 | 424.18 |
| 3.0 | 48.43 | 673.40 |
| 5.0 | 52.45 | 991.88 |

Note: the domain-FID floor is biased in v1 (its feature classifier was trained on the same real training images it is compared with); v2 fixes this.
