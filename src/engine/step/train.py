from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchxrayvision.models import DenseNet
    from typing import Literal, Any, Optional

# external libs
import torch

# logging
import logging

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def train_step(model: DenseNet,
               optimizer: torch.optim.Optimizer,
               criterion: Any,
               X: torch.Tensor,
               y: torch.Tensor,
               batch_norm: bool,
               device: Literal["cuda","cpu"],
               precision: Literal["f32", "bf16", "f16"] = "f32",
               grad_scaler: Optional[torch.amp.GradScaler] = None) -> torch.Tensor:
    """
    Function to train with a batch.

    Args
    ----------
    model : DenseNet
        Instance of the DenseNet() class from torchxrayvision library.

    optimizer: torch.optim.Optimizer
        Torch compatible optimizer.

    criterion: Any
        Torch compatible loss function.

    X: torch.Tensor
        Model input tensor with shape: (B,C,H,W). Tensor is expected to already 
        be in the correct device.

    y: torch.Tensor
        Model label tensor with shape: (B). Tensor is expected to already 
        be in the correct device.

    batch_norm: bool
        Controls weather freeze or not BatchNorm layer.

    precision: "f32" or "bf16" or "f16"
        Controls AMP usage, f32 make operations with default torch.float32, 
        set to bf16 to enable AMP with torch.bfloat16 and f16 to set AMP with torch.float16
        (f16 mode requires gradient scaler).

    Return
    ----------
    loss: torch.Tensor
        batch loss
    """

    if X.device.type != device or y.device.type != device:
        raise ValueError("tensor type and device mismatch")

    if precision == "f32":
        autocast = False
        autocast_dtype = None

    elif precision == "bf16":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not supported")

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 not supported")

        if device != "cuda":
            raise RuntimeError("CUDA is mandatory for 'bf16'")

        autocast = True
        autocast_dtype = torch.bfloat16

    elif precision == "f16":

        if not isinstance(grad_scaler, torch.amp.GradScaler):
            raise ValueError("float16 precision requires scaler")
        else:
            scaler = grad_scaler

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not supported")

        if device != "cuda":
            raise RuntimeError("CUDA is mandatory for 'f16'")

        autocast = True
        autocast_dtype = torch.float16

        logging.warning("usage float16 format can cause instability")

    else:
        raise ValueError(f"invalid precision {precision}")

    model.train()

    if not batch_norm:
        model.features.eval()

    with torch.autocast(device_type = device, dtype = autocast_dtype, enabled = autocast):
        
        y_logit = model(X).squeeze(1)

        if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
            loss = criterion(y_logit, y)
        
        else:
            y_prob = torch.sigmoid(y_logit)

            loss = criterion(y_prob, y)

    if precision == "f32" or precision == "bf16":
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    elif precision == "f16":
        optimizer.zero_grad()

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

    return loss