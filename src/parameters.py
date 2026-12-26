from typing import Literal, overload

from torch.cuda import is_available

parameters_dict: dict[str, float | int | Literal["cuda", "cpu"] | bool]

parameters_dict = {
    "lr": 0.001,
    "batch_size": 64,
    "epochs": 30,
    "patience": 5,
    "delta": 0.001,
    "device": "cuda" if is_available() else "cpu",
    "amp": True,
}


@overload
def get_param(key: Literal["epochs"]) -> int: ...


@overload
def get_param(key: Literal["batch_size"]) -> int: ...


@overload
def get_param(key: Literal["patience"]) -> int: ...


@overload
def get_param(key: Literal["delta"]) -> float: ...


@overload
def get_param(key: Literal["lr"]) -> float: ...


@overload
def get_param(key: Literal["device"]) -> Literal["cuda", "cpu"]: ...


@overload
def get_param(key: Literal["amp"]) -> bool: ...


def get_param(
    key: Literal["epochs", "batch_size", "patience", "delta", "lr", "device", "amp"],
) -> int | float | Literal["cuda", "cpu"] | bool:
    """
    This function is dedicated to manage training hyperparameters in a centralized way, this  avoids needing to declare these
    parameters manually in similar training files.
    """

    if key not in parameters_dict:
        raise KeyError

    else:
        return parameters_dict[key]
