# Osteosarcoma segmentation on plain radiographs (BTXRD)

Code for the Bachelor thesis *Towards Enhancing Deep Learning Segmentation of Osteosarcoma: Baseline vs Enhanced Comparison Stratified by Lesion Margin Difficulty* (Menna Ahmed Saad, German International University, 2027).

The thesis compares nine conditions of a U-Net with a ResNet34 encoder on osteosarcoma and normal X-rays from the public BTXRD dataset.

## Pipeline

1. **Audit** the dataset and remove duplicates.
2. **Preprocess** every X-ray to 512 × 512.
3. **Balance** the groups. The smaller group is enlarged with rotated, scaled and sheared copies until both groups have the same size (osteosarcoma 295 → 1,866; other malignant 45 → 1,516). The same number of images in the larger group is also changed.
4. **Split by X-ray ID**, after balancing. An X-ray and all its copies always go to the same set. The notebook stops if an X-ray is in two sets.
5. **Stage 1** (transfer learning): train on benign and other malignant tumours, 40 epochs.
6. **Stage 2**: train each condition on osteosarcoma and normal X-rays, 30 epochs.
7. **Test** on the balanced test set (283 osteosarcoma and 280 normal images). The original test X-rays alone are reported as an additional check.

| Set | Osteosarcoma X-rays | Osteosarcoma images | Normal images |
|---|---|---|---|
| Training | 206 | 1,305 | 1,306 |
| Validation (originals only) | 44 | 44 | 280 |
| Test | 45 | 283 | 280 |

## Conditions and results

Results on the balanced test set, mean over the training seeds 42, 7 and 123 (Dice with standard deviation).

| Condition | What is added | Dice | HD95 (px) | False alarms |
|---|---|---|---|---|
| Unbalanced baseline | no balancing in training | 0.600 ± 0.022 | 47.6 | 12.5% |
| Baseline | nothing | 0.621 ± 0.025 | 29.1 | 6.3% |
| Augmentation only | new random rotation, scale and shear every time | 0.627 ± 0.033 | 58.4 | 23.7% |
| Boundary loss only | boundary loss (Kervadec et al.), weight 1 | 0.650 ± 0.012 | 48.1 | 28.9% |
| Attention gates only | gates on the four skip connections | 0.659 ± 0.008 | 44.2 | 21.5% |
| TTA only | six-view test-time augmentation | 0.604 ± 0.014 | 29.2 | 1.8% |
| Transfer only | starts from the Stage 1 weights | 0.677 ± 0.048 | 45.7 | 29.2% |
| Four enhancements | augmentation + boundary loss + gates + TTA | 0.622 ± 0.021 | 30.5 | 7.6% |
| Full pipeline | four enhancements + transfer | 0.643 ± 0.035 | 27.1 | 6.5% |

The 283 osteosarcoma test images come from 45 different X-rays, so the bootstrap draws X-rays and not images. The 95% interval of the Dice change lies above zero only for Transfer only with seed 7 and Attention gates only with seed 123.

## Files

- `osteosarcoma_balance_first_pipeline.ipynb`: the complete experiment, from the audit to the test results and figures.
- `combine_seeds.ipynb`: combines the results of the three seeds. Runs on CPU.
- `splits/`: the fixed osteosarcoma split (206 / 44 / 45 X-ray IDs). Normal and Stage 1 X-rays are split inside the notebook with split seed 42.

## Data

The X-rays are **not** included. Download BTXRD from its original source (Yao et al., 2025, *Scientific Data*, doi:10.1038/s41597-024-04311-y).

## Running

The notebook is written for Google Colab with a T4 GPU.

1. In the settings cell, set `DRIVE_DATASET` to the folder on your Google Drive that holds the BTXRD `images` and `Annotations` folders, or set it to `None` to download the data from Kaggle.
2. Set `SEED` to 42, 7 or 123. Keep `SPLIT_SEED = 42` and `RUN_SET = 'all'`.
3. Optional phone notifications: replace `YOUR_NTFY_TOPIC` with your own topic from the ntfy app.
4. Choose **Runtime → Run all**. Progress is saved to Google Drive every 3 epochs, so a run can continue after a disconnect.
5. Each run writes `results_balance_first_seed<SEED>.zip` with all tables and figures, without the model weights.
6. Unzip the three archives into one folder and run `combine_seeds.ipynb`.

In the thesis, seed 42 was run on Google Colab (Tesla T4, PyTorch 2.14.1), and seeds 7 and 123 were run on Kaggle (GPU T4 x2, PyTorch 2.11.0). All runs used the same X-rays in every set.
