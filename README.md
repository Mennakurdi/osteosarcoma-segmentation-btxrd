# Osteosarcoma segmentation on plain radiographs (BTXRD)

Code for the Bachelor thesis *Where the Edge Blurs: A Controlled Study of U-Net Enhancements for Osteosarcoma Segmentation on Plain Radiographs* (Menna Ahmed Saad, German International University, 2027).

The thesis compares nine experimental conditions of a U-Net with a ResNet34 encoder on the osteosarcoma radiographs of the public BTXRD dataset.

## Pipeline

1. Audit the dataset, remove duplicates and split the images (split seed 42).
2. Preprocess every radiograph to 512 × 512.
3. **Balance the training data by offline augmentation.** Rotated, scaled and sheared versions are created once, before training, until both groups have the same size. Stage 1: 40 other malignant images become 1,364, equal to benign. Stage 2: 206 osteosarcoma images become 1,306, equal to normal. The same number of images in the larger group is also transformed, and its size does not change. Every image is used once per epoch. Validation and test images are never balanced or augmented.
4. Stage 1, transfer learning: train on benign and other malignant tumours.
5. Stage 2: train each condition on osteosarcoma and normal radiographs.
6. Evaluate on the test set and compare every condition with the balanced Baseline.

| Condition | Balanced data | What is added |
|---|---|---|
| Unbalanced baseline | no | nothing; reference that shows the effect of balancing, with the same number of updates |
| Baseline | yes | nothing; U-Net + ResNet34 (ImageNet), BCE + soft Dice |
| Transfer only | yes | starts from the Stage 1 weights |
| Augmentation only | yes | a new random rotation, scale and shear of the original image in every epoch |
| Boundary loss only | yes | boundary loss (Kervadec et al.), weight 1 |
| Attention gates only | yes | additive attention gates on the four skip connections |
| TTA only | yes | six-view test-time augmentation on the Baseline model |
| Four enhancements | yes | augmentation + boundary loss + attention gates + TTA |
| Full pipeline | yes | four enhancements + transfer |

## Files

- `osteosarcoma_balanced_pipeline.ipynb`: the complete experiment in one notebook: dataset audit, splits, preprocessing, balancing, Stage 1 and Stage 2 training, prediction with and without TTA, evaluation, paired bootstrap and figures. Written for a Kaggle notebook with one T4 GPU.
- `combine_seeds.ipynb`: combines the result archives of several training seeds (mean and standard deviation over seeds, paired change per seed). Runs on CPU.
- `splits/`: the fixed osteosarcoma split used in every run (206 training, 44 validation and 45 test image IDs). Normal and Stage 1 images are split inside the notebook with split seed 42.

## Data

The images are **not** included. Download BTXRD from its original source (Yao et al., 2025, *Scientific Data*) and attach the images, the annotations and the `splits/` folder to the notebook as Kaggle datasets. The notebook searches `/kaggle/input` for them.

## Running

1. Settings cell: set `SEED` (training seed: 42, 7 or 123) and keep `RUN_SET = 'all'` for all nine conditions. `SPLIT_SEED` stays 42.
2. Optional phone notifications: replace `YOUR_NTFY_TOPIC` with your own topic from the free ntfy app.
3. Run the notebook with **Save & Run All**. Each run writes `results_balanced_seed<SEED>.zip` with all tables and figures. Model checkpoints are not in the archive.
4. Attach the outputs of the three balanced runs to `combine_seeds.ipynb` and run it.

All nine conditions are run with the training seeds 42, 7 and 123.
