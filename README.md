# Osteosarcoma segmentation on plain radiographs (BTXRD)

Code for the Bachelor thesis *Towards Enhancing Deep Learning Segmentation of Osteosarcoma: Baseline vs Enhanced Comparison Stratified by Lesion Margin Difficulty* (Menna Ahmed Saad, German International University, 2027).

The thesis compares a U-Net with a ResNet34 encoder against nine experimental conditions on the osteosarcoma radiographs of the public BTXRD dataset:

| Condition | What changes |
|---|---|
| Baseline | U-Net + ResNet34 (ImageNet), BCE + soft Dice |
| Sampling only | equal numbers of osteosarcoma and normal draws per epoch |
| Transfer only | Stage 1 pretraining on benign and other malignant BTXRD tumours |
| Augmentation only | paired rotation, scale and shear |
| Boundary loss only | boundary loss (Kervadec et al.), weight 1 |
| Attention gates only | additive attention gates on the four skip connections |
| TTA only | six-view test-time augmentation on the Baseline model |
| Four enhancements | augmentation + boundary loss + attention gates + TTA |
| Full pipeline | four enhancements + balanced sampling + transfer |

## Files

- `osteosarcoma_full_pipeline.ipynb`: the complete experiment in one notebook: dataset audit, splits, preprocessing, Stage 1 and Stage 2 training, prediction with and without TTA, evaluation, paired bootstrap and figures. Written for a Kaggle notebook with one T4 GPU.
- `combine_seeds.ipynb`: combines the result archives of several training seeds (mean and standard deviation over seeds, paired change per seed). Runs on CPU.
- `splits/`: the fixed osteosarcoma split used in every run (206 training, 44 validation and 45 test image IDs). Normal and Stage 1 images are split inside the notebook with split seed 42.

## Data

The images are **not** included. Download BTXRD from its original source (Yao et al., 2025, *Scientific Data*) and attach the images, the annotations and the `splits/` folder to the notebook as Kaggle datasets. The notebook searches `/kaggle/input` for them.

## Running

1. Settings cell: set `SEED` (training seed) and `RUN_SET` (`'all'` for all nine conditions, `'key'` for Baseline, TTA only, Four enhancements and Full pipeline). `SPLIT_SEED` stays 42.
2. Optional phone notifications: replace `YOUR_NTFY_TOPIC` with your own topic from the free ntfy app.
3. Run the notebook with **Save & Run All**. Each run writes `results_seed<SEED>.zip` with all tables and figures.
4. Attach the archives of all seeds to `combine_seeds.ipynb` and run it.

In the thesis, seed 42 ran all conditions, and seeds 7 and 123 ran the key conditions.
