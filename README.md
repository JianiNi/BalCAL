# Balancing Two Classifiers via A Simplex ETF Structure for Model Calibration

This repository provides a reference implementation of BalCAL.

## Training

Run the commands from the repository root. Create the environment with `conda env create -f requirements.yaml` and activate it with `conda activate balcal`. The datasets are downloaded to `./data` on first use.

To train BalCAL with WRN-28-10, replace the placeholders below.

```bash
python3 src/experiments/00_train_models.py \
    --model BalCAL \
    --loss CE \
    --epochs 600 \
    --accelerator gpu \
    --seed <SEED> \
    --dataset <DATASET> \
    --batch_size 256 \
    --delta <Delta>
```

Use `CIFAR10`, `CIFAR100` or `SVHN` for `<DATASET>`, an integer for `<SEED>` (1 in the paper) and the target confidence factor δ for `<Delta>`. For CPU training, replace `--accelerator gpu` with `--accelerator cpu --num_workers 0`.

This implementation defaults to logit fusion. Use `--fusion probability` for probability fusion as defined in Eq. (8) of the paper. Use `--batch-scaling` to enable batch-wise ETF weight scaling for training and validation losses.

## Evaluation

Training prints the path to the checkpoint with the lowest validation loss. Create `eval_path_files/<MODEL_PATHS>.txt` and list one trusted checkpoint from this version per line. Keep the original checkpoint filenames.

```bash
python3 src/experiments/01_eval_models.py \
    --save_file_name <SAVEFILE_NAME> \
    --model_name_file <MODEL_PATHS>
```

Pass both names without extensions. Results are saved in `eval_table_metrics/<SAVEFILE_NAME>.json`. Use a new output name if checkpoint basenames repeat. Accuracy and confidence are fractions. Calibration errors are percentages. Brier is averaged over samples and classes.

## Implementation notes

The ETF scaling factor β defaults to 1. The search for γ combines binary search with additional candidate evaluation and local refinement.

The implementation was reconstructed from the available code and the paper and has not been fully re-evaluated under the original experimental settings.

## References

Our code is mainly based on [`TST and V-TST`](https://github.com/MJordahn/Decoupled-Layers-for-Calibrated-NNs). Thanks to the authors!

