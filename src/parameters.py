from typing import Literal, overload

# parameters

parameters_dict: dict[str, float | int]

parameters_dict = {
    "lr": 0.001,
    "batch_size": 64,
    "epochs": 30,
    "patience": 5,
    "delta": 0.001,
}

lr = 0.001
batch_size = 64
epochs = 30
patience = 5
delta = 0.001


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


def get_param(
    key: Literal["epochs", "batch_size", "patience", "delta", "lr"],
) -> int | float:

    if key not in parameters_dict:
        raise KeyError

    else:
        return parameters_dict[key]
