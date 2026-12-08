# OCT-Lens

**Retinal OCT disease classification, with cross-device robustness evaluation and Grad-CAM explanations.**

> Research and portfolio project. **Not for clinical use.**

---

## Why this project

Deep learning models for OCT often look excellent on the dataset they were trained on and then degrade on scans from a different device or clinic. OCT-Lens is a pipeline that:

1. **Classifies** OCT B-scans (CNV, DME, drusen, normal)
2. **Measures robustness** by training on one device (Spectralis) and testing on another (Optovue)
3. **Explains** predictions with Grad-CAM heatmaps

## Demo app

Upload one OCT B-scan and the app shows the predicted class (CNV, DME, drusen or normal), the confidence for each class, and a Grad-CAM heatmap of where the model looked.

To run it on your own computer:

1. Install the project with the app extras (see [Quickstart](#quickstart)): `pip install -e ".[app]"`
2. Nothing else to set up: on first run the app downloads the trained model (`best.pt`) from the [v1.0 release](https://github.com/haneenalfauri/oct-lens/releases/tag/v1.0) into `outputs/cls_resnet18_oct2017/`. To use your own model instead, train one or set the `OCTLENS_CHECKPOINT` environment variable to its path.
3. Start the app from the repository folder:

   ```bash
   python -m streamlit run app/app.py
   ```

4. Your browser opens at http://localhost:8501. Click **Browse files** and choose a PNG or JPEG B-scan.

The model was trained on Spectralis scans and is less accurate on other devices (see Results). It is a research demo and must not be used for diagnosis.

## Results

Classification uses ResNet-18 (ImageNet-pretrained, 224 px), with the checkpoint chosen by validation macro-F1. The OCT2017 test set is the one in the Kaggle copy of the dataset, which uses the version 2 split (968 B-scans, 242 per class); every test patient is removed from training first (see below).

| Task | Train → Test | Metric | Score |
|---|---|---|---|
| Classification | OCT2017 → OCT2017 (held-out patients) | Macro F1 | 0.988 |
| Classification | OCT2017 → OCTDL (Optovue) | Macro F1 | 0.806 |

**OCT2017 split leakage:** the version 2 split of OCT2017 is known to share patients between training and test ([Tampu et al., 2022](https://doi.org/10.1038/s41597-022-01618-6)). In this copy, 546 of the 609 test patient IDs also appear in training (27,692 training images), and 24 test images are exact copies of training images. OCT-Lens drops those patients from training, so the test score measures performance on unseen patients. All 12 remaining errors are drusen predicted as CNV, two stages of AMD that look alike on OCT. Keeping the test patients in training raises test macro-F1 to 0.997 (3 errors), even though that model scores lower on its own patient-disjoint validation set (0.908 vs 0.932); it also trains on 54% more images, so part of the gap may come from extra data.

**Key finding:** the same model drops from 0.988 to 0.806 macro-F1 on OCTDL, scans from a different device (Optovue) and clinic. Most of the drop comes from early AMD: only 47% of drusen scans are recognized, and 42% are called CNV. With CNV and drusen merged into one AMD class, macro-F1 is 0.885, so the model still finds AMD on the new device but cannot tell its stages apart. 9% of normal scans are called DME.

<table>
<tr>
<td><img src="docs/figures/domain_shift.png" alt="Performance on a new OCT device" width="300"></td>
<td><img src="docs/figures/confusion_matrices.png" alt="Confusion matrices on OCT2017 and OCTDL" width="470"></td>
</tr>
</table>

**Where the model looks (Grad-CAM).** On OCT2017 the heatmaps fall on the lesion for CNV, the intraretinal cysts for DME and the RPE bumps for drusen. On OCTDL the model still attends to the RPE in drusen scans it misclassifies, yet calls them CNV with near-certain confidence.

![Grad-CAM on OCT2017 test scans](docs/figures/gradcam_oct2017.png)

![Grad-CAM on OCTDL drusen scans](docs/figures/gradcam_octdl_drusen.png)

<details><summary>Training curves and the leakage comparison</summary>

![Training and validation loss](docs/figures/training_curves.png)

![Errors with and without test patients in training](docs/figures/leakage.png)

</details>

Regenerate the figures with `python scripts/make_figures.py` and `python scripts/make_gradcam.py`.

## Trained model

The trained classifier used for all results above is published with the [v1.0 release](https://github.com/haneenalfauri/oct-lens/releases/tag/v1.0) as [`best.pt`](https://github.com/haneenalfauri/oct-lens/releases/download/v1.0/best.pt). It is the patient-disjoint model (test patients removed from training). See the [model card](MODEL_CARD.md) for intended use and limitations. Research use only, not for clinical decisions.

```bash
python -m octlens.evaluate --checkpoint outputs/cls_resnet18_oct2017/best.pt
```

## Datasets

All data is public and must be downloaded separately; see [`data/README.md`](data/README.md). The datasets are not redistributed here. The Grad-CAM figures show a few scans from OCT2017 and OCTDL, credited under their CC BY 4.0 licenses.

| Dataset | Role | Device |
|---|---|---|
| OCT2017 (Kermany et al., 2018) | Classification: train, validation, internal test | Spectralis |
| OCTDL (Kulyabin et al., 2024) | Classification: external test | Optovue |

## Project structure

```
oct-lens/
├── configs/            # YAML experiment configs
├── data/               # download instructions (raw data is git-ignored)
├── src/octlens/
│   ├── data/           # datasets, transforms
│   ├── models/         # model builder (timm)
│   ├── utils/          # config, seeding, metrics
│   ├── explain.py      # Grad-CAM
│   ├── train.py        # training entry point
│   └── evaluate.py     # evaluation, including OCTDL
├── app/                # Streamlit demo app
├── scripts/            # figure generation
├── docs/figures/       # figures used in this README
├── tests/
└── MODEL_CARD.md
```

## Quickstart

```bash
git clone https://github.com/haneenalfauri/oct-lens.git
cd oct-lens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"

# train
python -m octlens.train --config configs/classification.yaml

# evaluate on the OCT2017 test set, then on OCTDL
python -m octlens.evaluate --checkpoint outputs/cls_resnet18_oct2017/best.pt
python -m octlens.evaluate --checkpoint outputs/cls_resnet18_oct2017/best.pt --dataset octdl
```

## Tests

```bash
pytest
```

## Model card

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, limitations, and evaluation details.

## License

MIT. Datasets are subject to their own licenses.

## Author

**Haneen Alfauri**, PhD candidate, Washington University in St. Louis
