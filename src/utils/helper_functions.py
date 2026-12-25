from __future__ import annotations
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    import torchxrayvision as xrv
    from torchvision.transforms import v2
    from typing import Literal, Generator

Splits : TypeAlias = list[list[list[list[np.int64]]]]
Fold: TypeAlias = list[list[np.int64]]
Index: TypeAlias = tuple[int, int]

# external Libs
import torch
import pandas as pd
from torchcodec.decoders._image_decoders import decode_image

# native Libs
import pickle
import random
import time
import os
from pathlib import Path

# logging
import logging

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def in_delta_neighborhood(metric: float, 
                          checkpoint_metric: float, 
                          delta: float, 
                          best: Literal["smaller", "bigger"]) -> bool:

    """
    Check if 'metric' is in the delta neighborhood of 'checkpoint_metric'

    Args
    ----------
    metric : float
        Metric to be evaluated.
 
    checkpoint_metric: float
        Last best metric.

    best: "smaller" or "bigger"
        If the new metric (better then previous) is better because it is smaller or because it is bigger.

    delta: float
        The minimum percentual size of neighborhood, in relation to the 'checkpoint_metric'.
    """

    if checkpoint_metric == float("inf") or checkpoint_metric == float("-inf"):
        return False

    elif checkpoint_metric == 0:
        raise ZeroDivisionError("checkpoint metric can't be zero")

    diff = checkpoint_metric - metric if best == "smaller" else metric - checkpoint_metric

    return diff/checkpoint_metric < delta

def manual_seed(seed: int) -> None:

    """
    Set seed for operations in torch, torch.cuda and random.
    """

    torch.manual_seed(seed)
    
    torch.cuda.manual_seed(seed)

    random.seed(seed)
    
def get_model(apply_sigmoid: bool = False,
              freeze_backbone: bool = True,
              weights: str = "densenet121-res224-chex",
              head: Literal["dropout", "linear"] = "linear") -> Generator[xrv.models.DenseNet]:
    
    """
    Function to setup a generator outputing adapted DenseNet() models

    Args
    ----------
    apply_sigmoid : bool
        If enabled, apply a sigmoid activation in the model logit output.
 
    freeze_backbone: bool
        Option to control if the model backbone will be frozen or not.

    head: dropout or linear
        Option to select a specific classifier layer.

    Return
    ----------
    model DenseNet():
        Instance of the DenseNet() model of torchxrayvision library, adapted for binary classification.
    """
    seed = 1
    while True:
        
        manual_seed(seed)

        if head == "linear":

            classifier = torch.nn.Linear(1024, 1)
        
        elif head == "dropout":

            classifier = torch.nn.Sequential(
                torch.nn.Linear(1024, 512),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(512,1)
            )

        else:
            raise RuntimeError(f"invalid value for 'head': {head}")


        model = xrv.models.DenseNet(weights = weights, apply_sigmoid = apply_sigmoid)
        model.op_threshs = None                                                                            # type: ignore

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        model.classifier = classifier                                                                      # type: ignore

        yield model
        seed += 1

def get_splits(path: str | Path) -> list[tuple[Index, Fold]]:

    """
    This function loads the splits from a .pkl file and return a list version of then
    """

    splits: list[tuple[Index, Fold]]

    if isinstance(path,str):
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    splits = []
    with open(path, "rb") as file:

        for i, outter_fold in enumerate(pickle.load(file)):

            for j, inner_fold in enumerate(outter_fold):

                splits.append(((i, j), inner_fold))

    return splits

def sample_splits(path: str | Path, 
                  size: int, 
                  seed: int = 67) :

    manual_seed(seed)

    sample = []
    splits_dict = {index: inner_fold for index, inner_fold in get_splits(path)}

    for _ in range(size):
        key = random.choice(list(splits_dict.keys()))

        sample.append(splits_dict.pop(key))

        # avoid training split colision 
        i, j = key

        if j >= i:
            j += 1

        ni, nj = j, i

        if nj >= ni:
            nj -= 1

        del splits_dict[(ni,nj)]

    return sample

def get_env(name: str) -> tuple[str, str, str]:

    splits_path = os.getenv(f"{name}_splits")

    if splits_path is None:
        raise RuntimeError("splits variable not found")

    csv_path = os.getenv(f"{name}_csv")

    if csv_path is None:
        raise RuntimeError("csv variable not found")

    image_path = os.getenv(f"{name}_images")

    if image_path is None:
        raise RuntimeError("image variable not found")

    return splits_path, image_path, csv_path

def preload_images( csv_path: str | Path, 
                   img_folder: str | Path, 
                   transform: v2.Compose | v2.Transform | None = None, 
                   extension: Literal[".png", ".jpg", "jpeg"] = ".png",
                   debug: bool = False) -> pd.DataFrame:
        
        """
        Due to the use of a small dataset, this function is useful to speedup training process. It loads every image
        of the dataset in RAM, and apply the desired transform, making it ready for use in training procress, because every
        dataset will only hold a list of pointers to the actual image tensor objects. This function is RAM usage aware, and
        prints a log of ram usage and loading time after execution

        Args
        ----------
        csv_path : str or Path
            Absolute path of the .csv containing the relations between indexes and image paths in disk.

        img_folder: str or Path
            The parent folder where all images are.

        transform: Compose or Transform
            The transform that will be applied after image decoding.

        debug: bool
            Enables the debug option (enable this option disables image decode).

        Return
        ----------
        frame DataFrame:
            DataFrame containing 3 columns 'project_id', 'target' and 'img' (where the decoded image relative to project_id 
            is).
        """

        loaded_image_column: list[torch.Tensor]
        loaded_image_column_debug: list[str]
        

        if isinstance(csv_path, str):
            csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        if isinstance(img_folder, str):
            img_folder = Path(img_folder)

        if not img_folder.exists():
            raise FileNotFoundError(img_folder)

        loading_start = time.time()

        frame = pd.read_csv(filepath_or_buffer = csv_path,
                            index_col = 0)      

        frame = frame[["project_id","target"]]

        if "project_id" not in frame.columns:
            raise  RuntimeError("'project_id' column not found in csv")

        if "target" not in frame.columns:
            raise RuntimeError("'target' column not found in csv")

        loaded_image_column = []
        loaded_image_column_index = []

        if debug:
            loaded_image_column_debug = []

        for index, project_id in frame["project_id"].items():
            project_id: str

            img_path = img_folder / (project_id + extension)

            if not img_path.exists():
                raise FileNotFoundError(img_path)

            if not debug:
                img_raw = decode_image(source = img_path,
                                       mode = "GRAY")

                if transform is not None:
                    img_raw = transform(img_raw)
            
                loaded_image_column.append(img_raw)
            
            else:
                loaded_image_column_debug.append(project_id)
            
            loaded_image_column_index.append(index)


        frame["img"] = pd.Series(data = loaded_image_column if not debug else loaded_image_column_debug,
                                 index = loaded_image_column_index)

        loading_end = time.time()

        logging.info(f"preload took: {loading_end - loading_start:.2f}s")

        return frame

        