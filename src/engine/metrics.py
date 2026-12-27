from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    from torch import Tensor

import torch
from numpy import linspace
from torchmetrics.classification import BinaryRecall as BinarySensitivity
from torchmetrics.classification import BinarySpecificity


class MedicalMetricThreshold:
    thresholds: list[float]
    sensitivity_metric: dict[int, BinarySensitivity]
    specificity_metric: dict[int, BinarySpecificity]

    def __init__(
        self,
        device: Literal["cuda", "cpu"],
        start: float = 0.4,
        stop: float = 0.6,
        thresholds: int = 30,
    ) -> None:
        """
        Collection of usefull metrics with threshold search.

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

        self.device = device

    def update(self, y_pred: Tensor, y_target: Tensor) -> None:
        """Update metrics related to sum-product"""

        for index in self.sensitivity_metric:
            self.sensitivity_metric[index].update(preds=y_pred, target=y_target)

            self.specificity_metric[index].update(preds=y_pred, target=y_target)

    def compute(
        self,
    ) -> tuple[Tensor, Tensor, Tensor, float]:
        checkpoint_sensitivity = torch.tensor(0, device=self.device, dtype=torch.float)

        checkpoint_specificity = torch.tensor(0, device=self.device, dtype=torch.float)

        checkpoint_sum_product = torch.tensor(0, device=self.device, dtype=torch.float)

        checkpoint_threshold = 0.0

        for index in self.sensitivity_metric:
            sensitivity = self.sensitivity_metric[index].compute()

            specificity = self.specificity_metric[index].compute()

            sum_product = (((sensitivity + specificity) / 2) ** (0.5)) * (
                (sensitivity * specificity) ** 0.25
            )

            if sum_product > checkpoint_sum_product:
                checkpoint_sensitivity = sensitivity

                checkpoint_specificity = specificity

                checkpoint_sum_product = sum_product

                checkpoint_threshold = self.thresholds[index]

        return (
            checkpoint_sensitivity,
            checkpoint_specificity,
            checkpoint_sum_product,
            checkpoint_threshold,
        )

    def reset(self) -> None:
        """Reset all metrics states to their default value"""

        for index in self.sensitivity_metric:
            self.sensitivity_metric[index].reset()

            self.specificity_metric[index].reset()

    def __repr__(self) -> str:
        return f"MedicalMetricThreshold(device='{self.device}', search_range({self.thresholds[0]:.1f},{self.thresholds[-1]:.1f}), thresholds={len(self.thresholds) - 1})"


class MedicalMetric:
    threshold: float
    sensitivity_metric: BinarySensitivity
    specificity_metric: BinarySpecificity

    def __init__(
        self,
        threshold: float,
        device: Literal["cuda", "cpu"],
    ) -> None:
        """
        Collection of usefull metrics for classification problems (single threshold).

        Args
        ----------
        threshold: float
            Threshold to use in metrics.

        device : "cuda" or "cpu"
            Where to store metrics
        """

        if not (0 <= threshold <= 1):
            raise ValueError(f"invalid threshold {threshold}")

        self.sensitivity_metric = BinarySensitivity(threshold=threshold).to(device)

        self.specificity_metric = BinarySpecificity(threshold=threshold).to(device)

        self.threshold = threshold

        self.device = device

    def update(self, y_pred: torch.Tensor, y_target: torch.Tensor) -> None:
        """Update state with predictions and targets"""

        self.sensitivity_metric.update(preds=y_pred, target=y_target)

        self.specificity_metric.update(preds=y_pred, target=y_target)

    def compute(
        self,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute metrics and return sensitivity, specificity and sum-product"""

        sensitivity = self.sensitivity_metric.compute()

        specificity = self.specificity_metric.compute()

        sum_product = (((sensitivity + specificity) / 2) ** (0.5)) * (
            (sensitivity * specificity) ** 0.25
        )

        return sensitivity, specificity, sum_product

    def reset(self) -> None:
        """Reset metric state variables to their default value."""

        self.sensitivity_metric.reset()

        self.specificity_metric.reset()

    def __repr__(self) -> str:
        return f"MedicalMetric(device='{self.device}', threshold={self.threshold})"
