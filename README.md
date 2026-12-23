# Model-Q: removing format and compression shortcuts in image tampering localization

Code for the paper:

> Safa Hikmat, Jamila H. Soud. *Removing Format and Compression Shortcuts for a More Reliable Evaluation of Deep Learning-Based Image Tampering Detection and Localization.*

CASIA v2.0 and IMD2020 were merged within leakage-free splits. All images were re-saved as JPEG
(quality 95, 4:4:4 chroma subsampling), so the file format and JPEG tables no longer reveal the class.
Model-Q is an ensemble of three ResNet34 + SRM networks (seeds 2026, 2027 and 2028), each run with four flips.

The trained weights are released separately (see **Weights** below).

## Quick start: run Model-Q on your own images

```
pip install -r requirements.txt
python predict.py --weights WEIGHTS_FOLDER --input my_image.jpg
python predict.py --weights WEIGHTS_FOLDER --input my_folder/ --thresholds imd2020 --out results/
```

`WEIGHTS_FOLDER` must contain `seed2026.pt`, `seed2027.pt` and `seed2028.pt`.
For each image, `predict.py` saves a binary mask (`_mask.png`) and a probability map (`_prob.png`),
and prints the image-level score. It runs on a GPU if one is available, otherwise on the CPU.

`predict.py` is a single self-contained file. It repeats the inference of the paper: native resolution,
512 × 512 tiles with a stride of 384, four flips per network, logits averaged over the 12 passes.
We checked it against the saved outputs of the paper (the four images of Fig. 3). The probability maps
differed by at most 0.003, and the F1 scores were the same.

Frozen thresholds (chosen on validation data only):

| Threshold set | Pixel threshold | Image threshold |
|---|---|---|
| `casia` (CASIA v2.0; also used for CASIA v1.0) | 0.393 | 0.634 |
| `imd2020` | 0.698 | 0.973 |

## Data

The datasets are not included. Please obtain them from their original sources:

- CASIA v2.0 and CASIA v1.0 (Dong et al., 2013)
- IMD2020 (Novozamsky et al., 2020)

`data/splits.csv` lists all 14,809 images of the merged dataset with their split (train, validation or test),
dataset, group ID (images of the same source photo share a group and never cross splits), class, tamper type,
original file name, original format and size, and the path of the re-saved file and its mask.

| Split | CASIA v2.0 (Au / Tp) | IMD2020 (Au / Tp) | Total |
|---|---|---|---|
| Train | 5,328 / 3,509 | 291 / 1,420 | 10,548 |
| Validation | 656 / 479 | 41 / 192 | 1,368 |
| Test | 1,507 / 906 | 82 / 398 | 2,893 |

## Scripts used in the paper (in order)

The scripts are released as they were run; only their header comments were removed for this release (the table below says what each script does). They were written for Windows and Python IDLE (F5).
Each one has a SETTINGS block at the top: set the data paths there before running.
Most scripts first run with `MODE = 'SMOKE'` (a few images) and then with `MODE = 'FULL'`.
They also check file hashes (SHA-256), so a changed input file stops the run on purpose.

| Step | Script | What it does | Paper |
|---|---|---|---|
| 1 | `01_SPLIT/01_SPLIT/SPLIT.py` | Leakage-free split of IMD2020 (by source photo) | 3.1 |
| 2 | `merge_casia_imd2020.py` | Merges CASIA v2.0 and IMD2020 inside each split | 3.1 |
| 3 | `resave_all_q95.py` | Re-saves every image as JPEG Q95 4:4:4 (Pillow) | 3.3 |
| 4 | `09b_METADATA_SHORTCUT_Q95.py` | Metadata-only classifier (format, geometry, file size, JPEG tables) | 3.2, Table 2 |
| 5 | `10_Q95_TRAIN/TRAIN_Q95.py` | Trains one Model-Q network (set `MODEL = 'r34'` and `SEED`) | 4.1, 4.2 |
| 6 | `12_Q95_ENSEMBLE/12_ENSEMBLE_Q95.py` | Chooses the ensemble and freezes thresholds on validation data | 4.3 |
| 7 | `15_Q95_TEST/15_TEST_Q95.py` | One-time test of Model-Q and Model-O (original and re-saved files, CASIA v1.0) | 5.1, Table 3 |
| 8 | `21_PAIRED_BOOTSTRAP/21_PAIRED_BOOTSTRAP.py` | Paired cluster bootstrap, Model-Q vs Model-O | 5.2, Table 4 |
| 9 | `16_MISSED_TEST/16_MISSED_TEST.py` | Missed images and small tampered areas | 5.1, 5.3, Table 3 |
| 10 | `27_FIG3_EXAMPLES/27_FIG3_EXAMPLES.py` | Example maps (Fig. 3) | 5.3 |
| 11 | `24_TRUFOR_V1/24_TRUFOR_V1.py`, `25_CATNET_V1/25_CATNET_V1.py` | TruFor and CAT-Net on CASIA v1.0 with our metric code | 5.4 |
| 12 | `26_COMPARE_METHODS/26_COMPARE_METHODS.py` | Comparison table and bootstrap | 5.4, Table 5 |
| 13 | `17_Q95_JPEG/`, `19_IMD_JPEG/` | JPEG re-compression tests (Q95, 85, 75, 65) | 5.5, Fig. 4 |
| 14 | `20_V1_JPEG/20_V1_JPEG_FINAL.py`, `20b_V1_Q100_444.py` | CASIA v1.0 at Q100 with 4:4:4 and 4:2:0 | 5.5, Table 6 |
| 15 | `22_ORIG_CONTROL/TRAIN_ORIG_CONTROL.py`, `22b_TEST_CONTROL.py`, `22c_TEST_CONTROL_SEEDS.py` | Control-O: trained on original files, tested against the matching Model-Q member | 4.5, 5.6, Table 7 |
| 16 | `23_PAPER2_FIGURES/` | Figures 1, 2 and 4 | – |

Shared code used by these scripts:

- `03_TRAIN/` – data reading, tiling, training loop and the RGB + SRM model (`casia_recipe/`)
- `04_JOINT/` – joint CASIA + IMD2020 training helpers
- `05_JOINT_JPEG/`, `08_JPEG_FINAL/` – training, ensemble selection and test code of the comparison model (Model-O)
- `CASIA_v1/` – CASIA v1.0 file check, reading and JPEG re-compression helpers, and the reading helpers they use

Notes:

- Training needs the initial weights `initial_srm_state.pt` (in the weights archive).
  Set its path in `03_TRAIN/TRAIN_IMD.py` (`INITIAL38`).
- The CASIA v1.0 scripts read images with helpers from our earlier CASIA-only pipeline. They are in
  `CASIA_v1/01_Code/` and `CASIA_v1/Stage51_Evaluation_Code/`. Set their folders in
  `CASIA_v1/2-evaluation/60_casia_v1_cross_dataset.py` (`FINAL_DIR`) and `CASIA_v1/01_Code/52_ensemble_tta.py` (`CODE51`).
  To run Model-Q on CASIA v1.0 images, `predict.py` is enough.
- TruFor and CAT-Net code and weights come from their authors' repositories.

## Weights

The weights archive holds:

| File | Contents |
|---|---|
| `seed2026.pt`, `seed2027.pt`, `seed2028.pt` | The three Model-Q networks (EMA weights of the best validation epoch) |
| `initial_srm_state.pt` | Starting weights of the decoder, heads and SRM branch, used before training (the ResNet34 encoder starts from torchvision's ImageNet weights) |
| `thresholds.json` | Frozen thresholds of Model-Q |
| `SHA256SUMS.txt` | File hashes |

## Environment

Python 3.14, PyTorch 2.14 (CUDA 12.6), torchvision 0.29, NumPy 2.5, OpenCV 5.0, Pillow 12.3, scikit-learn 1.9.
Training was done on one NVIDIA RTX 4050 laptop GPU (6 GB).

## Citation

If you use this code or the weights, please cite the paper above.
