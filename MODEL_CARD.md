# Model Card: OCT-Lens

## Intended use
Research and education: demonstrating OCT classification and evaluating robustness to device shift.
**Not intended for clinical diagnosis or patient care.**

## Model
- Classifier: ResNet-18 (timm), ImageNet-pretrained, fine-tuned on 224 x 224 B-scans (grayscale repeated to 3 channels). Class-weighted cross-entropy, AdamW, cosine schedule, 20 epochs; checkpoint chosen by validation macro-F1.

## Weights
- File: [`best.pt`](https://github.com/haneenalfauri/oct-lens/releases/download/v1.0/best.pt) (v1.0 release), a PyTorch checkpoint with the model weights, the training configuration and the class names.
- License: the weights are released for research and education with this repository. They were fine-tuned from ImageNet-pretrained ResNet-18 weights on OCT2017 (CC BY 4.0); please credit Kermany et al. (2018) when using them.
- Load with `torch.load(path, weights_only=False)`. Only load checkpoints from sources you trust.

## Training data
OCT2017 (Kermany et al., 2018; Spectralis). Patients in the official test set are removed from training, leaving 50,033 training and 5,759 validation B-scans, split by patient. Classes are imbalanced (CNV 19,886; NORMAL 20,569; DME 6,033; DRUSEN 3,545 in training), so the loss is weighted by inverse class frequency. Augmentation: horizontal flips, small shifts and rotations, brightness and contrast jitter.

## Evaluation
OCT2017 test set from the Kaggle copy, version 2 split (968 B-scans, 242 per class, no patient overlap with training after removing shared patients): accuracy 0.988, macro-F1 0.988. OCTDL (Optovue, 1,462 B-scans mapped to the same four classes): accuracy 0.854, macro-F1 0.806; 0.885 with CNV and drusen merged into AMD.

## Limitations and known failure modes
- On the OCT2017 test set, all 12 errors are drusen classified as CNV (12 of 242 drusen scans).
- Trained on a single device (Spectralis). On OCTDL (Optovue) only 47% of drusen scans are recognized (42% are called CNV), and 9% of normal scans are called DME.
- The version 2 split of OCT2017 shares most test patients with training (Tampu et al., 2022); results that use it without removing them overstate performance.

## Ethical considerations
Public, de-identified datasets only. Results may not generalize across populations, devices, or clinics.
