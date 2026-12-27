# Tuberculosis Classifier

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

A collection of modules designed to auxiliate experiments with fine-tuning TorchXRayVision DenseNet pre-trained models

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- TorchXRayVision
- TorchCodec
- MLflow
- Pandas and python-dotenv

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

Set the data paths in `paths.env`:

```dotenv
foo_splits="/absolute/path/to/splits.pkl"
foo_csv="/absolute/path/to/dataset.csv"
foo_images="/absolute/path/to/image/folder"
```

Python-dotenv loads `paths.env` automatically through `src/train.py`. Files ending in `.env` are ignored by Git.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
