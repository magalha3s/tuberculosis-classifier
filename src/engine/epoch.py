from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Literal

    from torch import Tensor
    from torch.utils.data import DataLoader
    from torchxrayvision.models import DenseNet

import torch

from .step.evaluate import evaluate_step
from .step.train import train_step


def epoch_step(
    model: DenseNet,
    optimizer: torch.optim.Optimizer,
    criterion: Any,
    train_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    batch_norm_freeze: bool,
    device: Literal["cuda", "cpu"],
    train_precision: Literal["f32", "bf16", "f16"] | None = None,
    validation_precision: Literal["f32", "bf16", "f16"] | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Perform a epoch step.

    Args
    ----------
    model : DenseNet
        Instance of the DenseNet() class from torchxrayvision library.

    optimizer: torch.optim.Optimizer,
        Torch compatible optimizer.

    criterion: Any
        Torch compatible loss function.

    train_dataloader: DataLoader
        Torch compatible DataLoader used in training.

    validation_dataloader: DataLoader
        Torch compatible DataLoader in validation.

    batch_norm_freeze: bool
        Make BatchNorm layers stay in evaluation mode during training (intended for fine tuning classifier layer).

    device: "cuda" or "cpu"
        Default device for torch operations.

    train_precision: "f32" or "bf16" or "f16"
        Controls AMP usage in training, f32 make operations with default torch.float32,
        set to bf16 to enable AMP with torch.bfloat16 and f16 to set AMP with torch.float16
        (f16 mode requires gradient scaler).

    validation_precision: "f32" or "bf16" or "f16"
        Controls AMP usage in validation, f32 make operations with default torch.float32,
        set to bf16 to enable AMP with torch.bfloat16 and f16 to set AMP with torch.float16
        (f16 mode requires gradient scaler).

    grad_scaler: torch.amp.GradScaler or None
        Required if "f16" precision is selected in train_precision.

    Return
    ----------
    loss_train_sum, loss_val_sum , y_pred_val, y_target_val: torch.Tensor
        Detached values obtained during training and validation (loss_train_sum and loss_val_sum are the sum of all model input losses).
        The calcule of indiviual metrics is responsability of the training loop.
    """

    if train_precision is None:
        train_precision = "f32"

    if validation_precision is None:
        validation_precision = "f32"

    loss_train_sum = torch.tensor(0, device=device, dtype=torch.float)

    loss_val_sum = torch.tensor(0, device=device, dtype=torch.float)

    y_pred_val = torch.tensor([], device=device, dtype=torch.float)

    y_target_val = torch.tensor([], device=device, dtype=torch.float)

    for X_train_batch, y_train_batch in train_dataloader:
        X_train_batch = X_train_batch.to(device, non_blocking=True)
        y_train_batch = y_train_batch.to(device, non_blocking=True)

        batch_loss_train = train_step(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            X=X_train_batch,
            y=y_train_batch,
            batch_norm_freeze=batch_norm_freeze,
            device=device,
            precision=train_precision,
            grad_scaler=grad_scaler,
        )

        loss_train_sum += batch_loss_train.detach() * X_train_batch.size(dim=0)

    for X_val_batch, y_val_batch in validation_dataloader:
        X_val_batch = X_val_batch.to(device, non_blocking=True)
        y_val_batch = y_val_batch.to(device, non_blocking=True)

        loss_val_batch, pred_val_batch = evaluate_step(
            model=model,
            criterion=criterion,
            X=X_val_batch,
            y=y_val_batch,
            device=device,
            precision=validation_precision,
        )

        loss_val_sum += loss_val_batch.detach() * X_val_batch.size(dim=0)

        y_target_val = torch.cat((y_target_val, y_val_batch.detach()))

        y_pred_val = torch.cat((y_pred_val, pred_val_batch.detach()))

    return loss_train_sum, loss_val_sum, y_pred_val, y_target_val
