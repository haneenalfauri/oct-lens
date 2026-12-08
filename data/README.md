# Data

## Expected layout

```
data/
├── raw/
│   ├── OCT2017/        # train/ test/, each with CNV, DME, DRUSEN, NORMAL
│   └── OCTDL/          # external test set (Optovue): OCTDL_labels.csv + OCTDL/<disease>/
```

## Datasets

| Dataset | Role | Device | Classes used | Source |
|---|---|---|---|---|
| OCT2017 (Kermany et al., 2018) | Train / validation / internal test | Spectralis | CNV, DME, DRUSEN, NORMAL | [Mendeley Data v3](https://data.mendeley.com/datasets/rscbjbr9sj/3) (`ZhangLabData.zip`, OCT folder only) or [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/kermany2018) |
| OCTDL (Kulyabin et al., 2024) | External test | Optovue Avanti RTVue XR | NO, AMD (MNV and drusen), DME | [Mendeley Data](https://data.mendeley.com/datasets/sncdhf53xc/4) |

## Splits

- **Validation:** ~10% of OCT2017 training *patients*, split by the patient ID in each file name (`<CLASS>-<patient>-<n>.jpeg`), so no patient appears in both train and validation.
- **Internal test:** the OCT2017 test set. Used once, for final results. The Kaggle copy uses the version 2 split (968 test images), in which 546 of the 609 test patient IDs also appear in training and 24 test images are byte-identical to training images, as first reported by Tampu et al. (2022). Training images with those IDs are removed (`exclude_test_patients: true` in the config). The version 3 split on Mendeley Data (1,000 test images) is reported to have no patient overlap.
- **External test:** OCTDL is never used for training or tuning.
- The Kaggle copy also contains a 32-image `val/` folder, which is too small to tune on and is not used, and a duplicate nested `OCT2017/` folder, which can be deleted.

## Label mapping for external evaluation

OCTDL uses a different label set. OCTDL grades AMD by stage, so it maps onto all four OCT2017 classes; results are also reported with CNV and drusen merged into AMD.

| OCT2017 class | OCTDL (disease / condition) | OCTDL images |
|---|---|---|
| CNV | AMD / MNV (late AMD) | 717 |
| DRUSEN | AMD / drusen (early AMD) | 266 |
| DME | DME | 147 |
| NORMAL | NO | 332 |

Excluded: OCTDL AMD with suspected MNV (248 images, stage uncertain) and classes without a counterpart (ERM, RAO, RVO, VID).

## Citations

- Kermany DS, Goldbaum M, Cai W, et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*. 2018;172(5):1122-1131. doi:10.1016/j.cell.2018.02.010. Data: Kermany D, Zhang K, Goldbaum M. Large Dataset of Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images. Mendeley Data, v3. doi:10.17632/rscbjbr9sj.3
- Tampu IE, Eklund A, Haj-Hosseini N. Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images. *Scientific Data*. 2022. doi:10.1038/s41597-022-01618-6
- Kulyabin M, et al. OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods. *Scientific Data*. 2024;11:365. doi:10.1038/s41597-024-03182-7. Data: Mendeley Data, v4. doi:10.17632/sncdhf53xc.4

## Licenses

- OCT2017 and OCTDL: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on their Mendeley Data pages. Reuse, including figures that show their images, requires attribution to the citations above. The OCT2017 page also states that the images are made available for research use only.
- The Kaggle copy of OCT2017 is a mirror; cite the original authors, not the mirror.
- The datasets are not redistributed in this repository. The Grad-CAM figures in `docs/figures/` show a few scans from each dataset with attribution.
