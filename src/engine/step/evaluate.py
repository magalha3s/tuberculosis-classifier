from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchxrayvision.models import DenseNet
    from typing import Literal, Any

# external libs
import torch

# logging
import logging

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')

@torch.inference_mode()
def evaluate_step(model: DenseNet,
                  criterion: Any,
                  X: torch.Tensor,
                  y: torch.Tensor,
                  device: Literal["cuda", "cpu"],
                  precision: Literal["f32", "bf16", "f16"] = "f32") -> tuple[torch.Tensor, torch.Tensor]:
    """
    Function to evaluate a batch.

    Args
    ----------
    model : DenseNet
        Instance of the DenseNet() class from torchxrayvision library.

    criterion: Any
        Torch compatible loss function.

    X: torch.Tensor
        Model input tensor with shape: (B,C,H,W). Tensor is expected to already 
        be in the correct device.

    y: torch.Tensor
        Model label tensor with shape: (B). Tensor is expected to already 
        be in the correct device.

    precision: "f32" or "bf16" or "f16"
        Controls AMP usage, f32 make operations with default torch.float32, 
        set to bf16 to enable AMP with torch.bfloat16 and f16 to set AMP with torch.float16.

    Return
    ----------
    loss, y_prob:
        batch loss and y_prob is the predicted batch probabilities after sigmoid activation.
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

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not supported")

        if device != "cuda":
            raise RuntimeError("CUDA is mandatory for 'f16'")

        autocast = True
        autocast_dtype = torch.float16

        logging.warning("usage of float16 can cause innacurate model evaluation")

    else:
        raise ValueError(f"invalid precision {precision}")

    model.eval()

    with torch.autocast(device_type = device, dtype = autocast_dtype, enabled = autocast):
        
        y_logit = model(X).squeeze(1)

        if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
            y_prob = torch.sigmoid(y_logit)

            loss = criterion(y_logit, y)
        
        else:
            y_prob = torch.sigmoid(y_logit)

            loss = criterion(y_prob, y)

    return loss, y_prob