# TC Classifier

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

TC Classifier fine-tunes a TorchXRayVision `densenet121-res224-chex` model for binary chest X-ray classification. It uses nested train/validation/test folds, freezes the DenseNet backbone, and trains only a binary classification head.

## Requirements

- Python
- PyTorch and TorchVision
- TorchXRayVision
- CUDA is optional; the training script automatically uses CUDA when available

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installations may require a platform-specific wheel; follow the instructions for your operating system and CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/).

## Dataset preparation

The current training entry point reads a Shenzhen-format dataset. Its CSV must contain these columns:

- `project_id`: filename stem for a PNG image
- `target`: binary label accepted by PyTorch as a float

The CSV index is used to align each row with the nested split indices.

```csv
,project_id,target
0,case_001,1
1,case_002,0
```

Place the images in a directory and organize the data like this:

```text
/dataset/
├── splits.pkl
├── dataset.csv
└── images/
    ├── case_001.png
    ├── case_002.png
    └── ...
```

The serialized `splits.pkl` file must contain nested lists in this shape:

```text
[outer_folds]
└── [inner_folds]
    ├── train_indices
    ├── validation_indices
    └── test_indices
```

No split-generation utility is included in this repository.

## Configuration

Run training from the repository root. Copy the environment template:

```bash
cp .assets/example.env paths.env
```

Set the three Shenzhen paths in `paths.env`:

```dotenv
shenzen_splits="/absolute/path/to/splits.pkl"
shenzen_csv="/absolute/path/to/dataset.csv"
shenzen_images="/absolute/path/to/images"
```

`paths.env` is loaded automatically by `src/train.py` and is ignored by Git.

## Training

Run:

```bash
python src/train.py
```

The script uses:

- Batch size: `32`
- Optimizer: Adam
- Learning rate: `0.001`
- Maximum patience loop: `5`
- Validation-loss neighborhood delta: `0.005`
- Binary cross-entropy with logits
- 100 candidate thresholds from `0.0` to `1.0`

For every inner fold, the script creates a fresh model, trains the `1024 -> 1` classifier head, evaluates validation loss and sensitivity/specificity at each threshold, and evaluates the selected checkpoint on the test fold.

## Outputs

The script creates these files in the current working directory:

- `raw_log.csv`: training and validation metrics for each epoch
- `main_log.csv`: test metrics for each completed fold
- `winner.pkl`: the highest-performing model, its threshold, and `sp_value`

If `raw_log.csv` or `main_log.csv` already exists, the tracker asks before overwriting it. The winner is serialized with Python `pickle`; load it only from a trusted source.

## Project structure

```text
.
├── .assets/example.env               # Environment-variable template
├── requirements.txt                  # Python package dependencies
├── src/
│   ├── train.py                      # Training loop, evaluation, and hyperparameters
│   ├── tracker.py                    # CSV metric logging
│   ├── datasets/
│   │   └── kfold.py                  # PyTorch datasets for nested splits
│   ├── transforms/
│   │   └── densenet121.py            # 224 x 224 grayscale normalization transform
│   └── utils/
│       ├── helper_functions.py       # Environment, model, and split helpers
│       ├── metrics.py                # Sensitivity, specificity, and SP metrics
│       └── preload.py                # In-memory image loading
└── README.md
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
