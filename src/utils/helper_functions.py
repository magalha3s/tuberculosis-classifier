from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Literal


Splits: TypeAlias = list[list[list[list[np.int64]]]]
Fold: TypeAlias = list[list[np.int64]]
Index: TypeAlias = tuple[int, int]

import os
import pickle
import random
from copy import deepcopy
from pathlib import Path

import torch
import torchxrayvision as xrv


def in_delta_neighborhood(
    metric: float,
    checkpoint_metric: float,
    delta: float,
    best: Literal["smaller", "bigger"],
) -> bool:
    """
    Check if 'metric' is in the delta neighborhood of 'checkpoint_metric'

    Args
    ----------
    metric : float
        Metric to be evaluated.

    checkpoint_metric: float
        Last best metric.

    best: "smaller" or "bigger"
        If the new metric (better then previous) is better because it is smaller or because it is bigger.

    delta: float
        The minimum percentual size of neighborhood, in relation to the 'checkpoint_metric'.
    """

    if checkpoint_metric == float("inf") or checkpoint_metric == float("-inf"):
        return False

    elif checkpoint_metric == 0:
        raise ZeroDivisionError("checkpoint metric can't be zero")

    diff = (
        checkpoint_metric - metric if best == "smaller" else metric - checkpoint_metric
    )

    return diff / checkpoint_metric < delta


def manual_seed(seed: int) -> None:
    """
    Set seed for operations in torch, torch.cuda and random.
    """

    torch.manual_seed(seed)

    torch.cuda.manual_seed(seed)

    random.seed(seed)


def get_model(
    weights: str | None = "densenet121-res224-chex",
    head: Literal["dropout", "linear"] = "linear",
    freeze_backbone: bool = True,
) -> Generator[xrv.models.DenseNet]:
    """
    Function to setup a generator outputing adapted DenseNet() models

    Args
    ----------
    weights: str
        Choose what pretained weights use

    head: dropout or linear
        Option to select a specific classifier layer.

    freeze_backbone: bool
        Option to control if the model backbone will be frozen or not.

    Return
    ----------
    model: DenseNet
        Instance of the DenseNet model of torchxrayvision library, adapted for binary classification.
    """

    seed = 1
    while True:
        manual_seed(seed)

        if head == "linear":
            classifier = torch.nn.Linear(1024, 1)

        elif head == "dropout":
            classifier = torch.nn.Sequential(
                torch.nn.Linear(1024, 512),
                torch.nn.Dropout(0.2),
                torch.nn.ReLU(),
                torch.nn.Linear(512, 1),
            )

        else:
            raise RuntimeError(f"invalid value for 'head': {head}")

        model = xrv.models.DenseNet(weights=weights, apply_sigmoid=False)

        model.op_threshs = None  # type: ignore

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        model.classifier = classifier  # type: ignore

        yield model
        seed += 1


def get_splits(path: str | Path) -> list[tuple[Index, Fold]]:
    """
    This function loads the splits from a .pkl file and return a list version of then
    """

    splits: list[tuple[Index, Fold]]

    if isinstance(path, str):
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    splits = []
    with open(path, "rb") as file:
        for i, outter_fold in enumerate(pickle.load(file)):
            for j, inner_fold in enumerate(outter_fold):
                splits.append(((i, j), inner_fold))

    return splits


def sample_splits(
    path: str | Path, size: int, seed: int = 67
) -> list[tuple[Index, Fold]]:

    manual_seed(seed)

    sample = []
    splits_dict = {index: inner_fold for index, inner_fold in get_splits(path)}

    for _ in range(size):
        key = random.choice(list(splits_dict.keys()))

        sample.append((key, splits_dict.pop(key)))

        # avoid training set colision.
        i, j = key

        if j >= i:
            j += 1

        ni, nj = j, i

        if nj >= ni:
            nj -= 1

        del splits_dict[(ni, nj)]

    return sample


def get_env(name: str) -> tuple[str, str, str]:

    splits_path = os.getenv(f"{name}_splits")

    if splits_path is None:
        raise RuntimeError("splits variable not found")

    csv_path = os.getenv(f"{name}_csv")

    if csv_path is None:
        raise RuntimeError("csv variable not found")

    image_path = os.getenv(f"{name}_images")

    if image_path is None:
        raise RuntimeError("image variable not found")

    return splits_path, csv_path, image_path


def get_metrics(
    epochs: int,
) -> dict[int, dict[str, float]]:
    metrics = {
        "loss_train": 0.0,
        "loss_val": 0.0,
        "sensitivity_val": 0.0,
        "specificity_val": 0.0,
        "sum_product_val": 0.0,
    }

    metrics_per_batch = {}

    for epoch in range(epochs):
        metrics_per_batch[epoch] = deepcopy(metrics)

    return metrics_per_batch

def get_test_metrics() -> dict[str, float]:
    metrics = {
        "loss_test": 0.0,
        "sensitivity_test": 0.0,
        "specificity_test": 0.0,
        "sum_product_test": 0.0,
    }

    return metrics


def avg_metrics(metrics: dict[str, float], size: int) -> None:
    """Avarege a metrics dict for a factor 'size', intended to use with a
    dict that accumulates values.
    """
    for key, value in metrics.items():
        metrics[key] = value / size
