from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal, Optional

# external libs
import torch
import torchmetrics. classification as torchmetrics
from torchmetrics import MeanMetric
from numpy import linspace
from typing import overload

class Metric():
    """Class used to store and measure data about the training procress"""

    _roc_dict: dict[int,dict[int,tuple[torch.Tensor,torch.Tensor]]]
    thresholds: list[float]

    def __init__(self,
                 thresholds: int = 81,
                 device: Literal["cuda", "cpu"] = "cpu") -> None:
        
        self.thresholds = linspace(start = 0.1,
                                   stop = 0.9,
                                   num = thresholds,
                                   dtype = float).tolist()

        # threshold sensitive metrics
        self.sensitivity = {threshold: torchmetrics.BinaryRecall(threshold).to(device) for threshold in self.thresholds}

        self.specificity = {threshold: torchmetrics.BinarySpecificity(threshold).to(device) for threshold in self.thresholds}

        # general metrics
        self.mean = MeanMetric().to(device)

        self.roc = torchmetrics.BinaryROC(21).to(device)

        # data storage
        self._roc_dict = {}


    def reset(self) -> None:
        """Reset all metrics inside the class"""    

        for threshold in self.thresholds:
            self.sensitivity[threshold].reset()

            self.specificity[threshold].reset()

        self.mean.reset()
        self.roc.reset()

    def update(self, 
               key: Literal["mean", "sp", "best-threshold", "roc"],
               y_pred: Optional[torch.Tensor] = None,
               y_target: Optional[torch.Tensor] = None,
               i: Optional[int] = None,
               j: Optional[int] = None,
               threshold: Optional[float] = None,
               value: torch.Tensor | float | None = None,
               weight: torch.Tensor | float | None = None) -> None:
        
        """Wrapper for update methods in Measure class using keys"""

        if key == "mean":
            if not isinstance(value, (torch.Tensor, float)) or value is None :
                raise TypeError(f"invalid type for 'value': {type(value)}")

            if not isinstance(weight, (torch.Tensor, float)) and weight is not None:
                raise TypeError(f"invalid type for 'weight': {type(weight)}")
            
            self.mean.update(value = value,
                             weight = weight)

        elif key == "sp":
            if not isinstance(y_pred, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_pred)}")
            
            if not isinstance(y_target, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_target)}")

            elif not isinstance(threshold, float) or threshold is None:
                raise TypeError(f"invalid type for 'threshold': {type(threshold)}")

            self._update_single_sp(threshold = threshold,
                                   y_pred = y_pred,
                                   y_target = y_target)

        elif key == "best-threshold":
            if not isinstance(y_pred, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_pred)}")
            
            if not isinstance(y_target, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_target)}")

            self._update_sp(y_pred = y_pred,
                            y_target = y_target)

        elif key == "roc":

            if not isinstance(y_pred, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_pred)}")
            
            if not isinstance(y_target, torch.Tensor):
                raise TypeError(f"invalid type for 'y_pred': {type(y_target)}")

            if not isinstance(i, int):
                raise TypeError(f"invalid type for 'i': {type(i)}")

            if not isinstance(j, int):
                raise TypeError(f"invalid type for 'j': {type(j)}")

            self._update_roc(i = i,
                             j = j,
                             y_pred = y_pred,
                             y_target = y_target)

        else:
            raise KeyError(key)

    @overload
    def compute(self, key: Literal["mean"], threshold: Optional[float] = None) -> float: ...

    @overload
    def compute(self, key: Literal["sp"], threshold: Optional[float] = None) -> tuple[float, float, float]: ...

    @overload
    def compute(self, key: Literal["best-threshold"], threshold: Optional[float] = None) -> tuple[float, float, float, float]: ...

    @overload
    def compute(self, key: Literal["roc"], threshold: Optional[float] = None) -> None: ...

    def compute(self,
                key: Literal["mean", "sp", "best-threshold", "roc"],
                threshold: Optional[float] = None,
                i: Optional[int] = None,
                j: Optional[int] = None) -> float | tuple[float, float, float] | tuple[float, float, float, float] | None:

        """Wrapper for compute methods inside Meause class"""

        if key == "mean":
            return self._compute_mean()

        elif key == "sp":
            if not isinstance(threshold, float):
                raise TypeError(f"invalid type for threshold: {type(threshold)}")

            return self._compute_single_metrics(threshold)

        elif key == "best-threshold":
            return self._compute_best_threshold()

        elif key == "roc":
            if not isinstance(i, int):
                raise TypeError(f"invalid type for 'i': {type(i)}")

            if not isinstance(j, int):
                raise TypeError(f"invalid type for 'j': {type(j)}")

            self._compute_roc(i, j)

        else:
            raise KeyError(key)


    def _update_sp(self,
               y_pred: torch.Tensor,
               y_target: torch.Tensor) -> None:

        """Update values inside metrics for computation"""

        for threshold in self.thresholds:
            self.sensitivity[threshold].update(preds = y_pred,
                                               target = y_target)
            
            self.specificity[threshold].update(preds = y_pred,
                                               target = y_target)

    def _update_single_sp(self, 
                      threshold: float,
                      y_pred: torch.Tensor,
                      y_target: torch.Tensor) -> None:

        if threshold not in self.thresholds:
            raise KeyError

        self.sensitivity[threshold].update(preds = y_pred,
                                           target = y_target)

        self.specificity[threshold].update(preds = y_pred,
                                           target = y_target)

    def _update_mean(self,
                    value: float | torch.Tensor,
                    weight: float | torch.Tensor | None) -> None:

        self.mean.update(value = value,
                         weight = weight)

    def _update_roc(self,
                   i: int,
                   j: int,
                   y_pred: torch.Tensor,
                   y_target: torch.Tensor) -> None:

        if i not in self._roc_dict.keys():
            self._roc_dict[i] = {}

        if j not in self._roc_dict[i].keys():
            self._roc_dict[i][j] = (torch.tensor(0), torch.tensor(0))

        self.roc.update(preds = y_pred,
                        target = y_target)


        

    def _compute_best_threshold(self) -> tuple[float, float, float, float]:
        """Return a tuple, with the higher possible sp-metric and the thresgold which makes it"""
        best_sp = float("-inf")
        best_sen = float("-inf")
        best_spe = float("-inf")
        best_threshold = 0

        
        for threshold in self.thresholds:

            sen = self.sensitivity[threshold].compute().item()

            spe = self.specificity[threshold].compute().item()

            sp: float = (((sen + spe)/2)**(0.5)) * ((sen*spe)**0.25)

            if sp > best_sp:    
                best_sp = sp
                best_threshold = threshold
                best_sen = sen
                best_spe = spe

            elif abs(sp - best_sp) < 1e-5 and sen > best_sen:
                best_sp = sp
                best_threshold = threshold
                best_sen = sen
                best_spe = spe                 


        return best_threshold, best_sen, best_spe, best_sp

    def _compute_single_metrics(self, 
                                threshold: float) -> tuple[float, float, float]:

        if threshold not in self.thresholds:
            raise KeyError

        sen = self.sensitivity[threshold].compute().item()

        spe = self.specificity[threshold].compute().item()

        sp: float = (((sen + spe)/2)**(0.5)) * ((sen*spe)**0.25)

        return sen, spe, sp

    def _compute_mean(self) -> float:
        return self.mean.compute().item()

    def _compute_roc(self,
                    i: int,
                    j: int) -> None:

        fpr, tpr, _ = self.roc.compute()
        
        self._roc_dict[i][j] = (fpr, tpr)

    def roc_dict(self) -> dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        return self._roc_dict
