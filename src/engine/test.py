from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Literal

    from torch import Tensor
    from torch.utils.data import DataLoader
    from torchxrayvision.models import DenseNet

import torch

from .step.evaluate import evaluate_step


def test_eval(
    model: DenseNet,
    criterion: Any,
    test_dataloader: DataLoader,
    device: Literal["cuda", "cpu"],
    test_precision: Literal["f32", "bf16", "f16"] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Perform the evaluation of the test subset.

    Args
    ----------
    model : DenseNet
        Instance of the DenseNet() class from torchxrayvision library.

    criterion: Any
        Torch compatible loss function.

    test_dataloader: DataLoader
        Torch compatible DataLoader.

    device: "cuda" or "cpu"
        Default device for torch operations.

    test_precision: "f32" or "bf16" or "f16"
        Controls AMP usage, f32 make operations with default torch.float32,
        set to bf16 to enable AMP with torch.bfloat16 and f16 to set AMP with torch.float16
        (f16 mode requires gradient scaler).

    Return
    ----------
    loss_sum, y_pred, y_target: torch.Tensor
        Detached values obtained during test evaluation (loss_sum is the sum of all model input losses).
        The calcule of indiviual metrics is responsability of the training loop.
    """

    loss_sum = torch.tensor(0, device=device, dtype=torch.float)

    y_target = torch.tensor([], device=device, dtype=torch.float)

    y_pred = torch.tensor([], device=device, dtype=torch.float)

    if test_precision is None:
        test_precision = "f32"

    for X_batch, y_batch in test_dataloader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        loss_batch, pred_batch = evaluate_step(
            model=model,
            criterion=criterion,
            X=X_batch,
            y=y_batch,
            device=device,
            precision=test_precision,
        )

        loss_sum += loss_batch.detach() * X_batch.size(dim=0)

        y_target = torch.cat((y_target, y_batch.detach()))

        y_pred = torch.cat((y_pred, pred_batch.detach()))

    return loss_sum, y_pred, y_target
