from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    import torch

from numpy import linspace
from torchmetrics.classification import BinaryRecall as BinarySensitivity
from torchmetrics.classification import BinarySpecificity


class ClassificationMetric:
    thresholds: list[float]
    sensitivity_metric: dict[int, BinarySensitivity]
    specificity_metric: dict[int, BinarySpecificity]
    checkpoint: dict[Literal["threshold", "sensitivity", "specificity", "sum_product"], float]

    def __init__(
        self,
        device: Literal["cuda", "cpu"],
        start: float = 0.4,
        stop: float = 0.6,
        thresholds: int = 30,
    ) -> None:
        """
        Collection of usefull metrics for classification problems.

        Args
        ----------
        device : "cuda" or "cpu"
            Where to store torchmetrics objects

        start: float
            Threshold to start metrics creation

        stop: float
            Last threshold (inclusive)

        thresholds: int
            How many thresholds to make between start and stop.
        """

        self.sensitivity_metric = {}

        self.specificity_metric = {}

        self.thresholds = linspace(start=start, stop=stop, num=thresholds + 1).tolist()

        for index, threshold in enumerate(self.thresholds):
            self.sensitivity_metric[index] = BinarySensitivity(threshold=threshold).to(
                device
            )

            self.specificity_metric[index] = BinarySpecificity(threshold=threshold).to(
                device
            )

        self.checkpoint = {
            "threshold": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "sum_product": 0.0,
        }

    def reset(self) -> None:
        """Reset all metrics states to their default value"""

        for index in self.sensitivity_metric:
            self.sensitivity_metric[index].reset()

            self.specificity_metric[index].reset()

        for metric in self.checkpoint:
            self.checkpoint[metric] = 0.0

    def update(self, y_pred: torch.Tensor, y_target: torch.Tensor) -> None:
        """Update metrics related to sum-product"""

        for index in self.sensitivity_metric:
            self.sensitivity_metric[index].update(preds=y_pred, target=y_target)

            self.specificity_metric[index].update(preds=y_pred, target=y_target)

    def compute(self) -> dict[Literal["threshold", "sensitivity", "specificity", "sum_product"], float]:
        for index in self.sensitivity_metric:
            sensitivity = self.sensitivity_metric[index].compute().item()

            specificity = self.specificity_metric[index].compute().item()

            sum_product = (((sensitivity + specificity) / 2) ** (0.5)) * (
                (sensitivity * specificity) ** 0.25
            )

            if sum_product > self.checkpoint["sum_product"]:
                self.checkpoint["threshold"] = self.thresholds[index]
                self.checkpoint["sensitivity"] = sensitivity
                self.checkpoint["specificity"] = specificity
                self.checkpoint["sum_product"] = sum_product

        return self.checkpoint

    def __getitem__(
        self, key: Literal["threshold", "sensitivity", "specificity", "sum_product"]
    ) -> float:
        if key not in self.checkpoint:
            raise KeyError

        return self.checkpoint[key]
