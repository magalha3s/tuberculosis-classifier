from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchxrayvision.models import DenseNet
    from typing import Literal, Any, Optional
    from torch.utils.data import DataLoader
    from metrics import Metric

# external libs
import torch

# local modules
from step.train import train_step
from step.evaluate import evaluate_step

# logging
import logging

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')


def epoch_step(model: DenseNet,
               optimizer: torch.optim.Optimizer,
               criterion: Any,
               train_dataloader: DataLoader,
               validation_dataloader: DataLoader,
               measure: Metric,
               batch_norm: bool,
               device: Literal["cuda","cpu"],
               train_precision: Literal["f32", "bf16", "f16"] | None = None,
               validation_precision: Literal["f32", "bf16", "f16"] | None = None,
               grad_scaler: Optional[torch.amp.GradScaler] = None) -> dict[str, float]:

    metrics_dict: dict[str, float]

    metrics_dict = {
                    "train_loss": .0,
                    "validation_loss": .0,
                    "validation_sensitivity": .0,
                    "validation_specificity": .0,
                    "validation_sp": .0,
                   }

    if train_precision is None:
        train_precision = "f32"

    if validation_precision is None:
        validation_precision = "f32"

    for X_train, y_train in train_dataloader:

        X_train = X_train.to(device, non_blocking = True)
        y_train = y_train.to(device, non_blocking = True)

        batch_loss = train_step(model = model,
                                optimizer = optimizer,
                                criterion = criterion,
                                X = X_train,
                                y = y_train,
                                batch_norm = batch_norm,
                                device = device,
                                precision = train_precision,
                                grad_scaler = grad_scaler)

    metrics_dict["train_loss"] = 0

    measure.reset()

    for X_validation, y_validation in validation_dataloader:

        X_validation = X_validation.to(device, non_blocking = True)
        y_validation = y_validation.to(device, non_blocking = True)

        evaluate_step(model = model,
                      criterion = criterion,
                      X = X_validation,
                      y = y_validation,
                      device = device,
                      precision = validation_precision)

    metrics_dict["validation_loss"] = 0
    metrics_dict["validation_sensitivity"] = 0
    metrics_dict["validation_specificity"] = 0
    metrics_dict["validation_sp"] = 0

    measure.reset()

    return metrics_dict