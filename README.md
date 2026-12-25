# TC Classifier

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

TC Classifier fine-tunes a TorchXRayVision `densenet121-res224-chex` model for binary chest X-ray classification. It uses nested train/validation/test folds, freezes the DenseNet backbone, and trains only a binary classification head.

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- TorchXRayVision
- TorchCodec
- MLflow
- Pandas and python-dotenv
- CUDA is optional; the entry point selects CUDA automatically when it is available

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

Run training from the repository root. Create a local environment file named `paths.env`:

```bash
touch paths.env
```

Set the three Shenzhen paths in `paths.env`:

```dotenv
shenzen_splits="/absolute/path/to/splits.pkl"
shenzen_csv="/absolute/path/to/dataset.csv"
shenzen_images="/absolute/path/to/images"
```

Python-dotenv loads `paths.env` automatically through `src/train.py`. Files ending in `.env` are ignored by Git.

## Training

Run:

```bash
python src/train.py
```

The script uses:

- Batch size: `64`
- Declared learning rate: `0.001`
- Declared early-stopping patience: `5`
- Declared validation-loss neighborhood delta: `0.001`
- CUDA device selection with float32 and mixed-precision mode constants
- MLflow SQLite tracking at `sqlite:///mlflow.db`
- MLflow experiment name: `tc_train`

The script loads the preprocessed frame into memory and creates a preloaded training, validation, and test dataset for every inner fold. It supports linear (`1024 -> 1`) and dropout (`1024 -> 512 -> 1`) classifier heads through `get_model()`.

The repository also contains epoch, training, evaluation, and metric helpers. The current `src/train.py` entry point prepares the split DataLoaders and MLflow runs; it does not yet invoke the epoch loop to execute model training.

## Outputs

The entry point configures MLflow and starts a run named `Fold <outer><inner>` for every nested split. Set a writable MLflow database location before running, or change `mlflow.set_tracking_uri()` in `src/train.py`.

Training utilities also provide sensitivity, specificity, SP value, ROC storage, image preloading, split sampling, and float32/bfloat16/float16 training and evaluation steps.

## Project structure

```text
.
├── .vscode/settings.json             # Workspace settings
├── .gitignore                        # Ignored environments, caches, and test files
├── requirements.txt                  # Python package dependencies
├── src/
│   ├── train.py                      # Training loop, evaluation, and hyperparameters
│   ├── engine/
│   │   ├── epoch.py                  # Epoch orchestration
│   │   ├── metrics.py                # Threshold, sensitivity, specificity, SP, and ROC metrics
│   │   ├── datasets/
│   │   │   └── kfold.py              # Preloaded and disk-backed split datasets
│   │   └── step/
│   │       ├── train.py              # Batched training step
│   │       └── evaluate.py           # Inference and loss evaluation step
│   └── utils/
│       ├── helper_functions.py       # Environment, model, split, seed, and preload helpers
│       └── transforms/
│           └── densenet121.py        # 224 x 224 DenseNet normalization transform
└── README.md
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
