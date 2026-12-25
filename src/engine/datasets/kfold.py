from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from typing import Literal
    from torchvision.transforms import Compose

# External libs
import torch

from torch.utils.data import Dataset
from torchcodec.decoders._image_decoders import decode_image

# Native Libs
from pathlib import Path 


class SplitDatasetDefault(Dataset):
    
    """
    A custom Dataset implementation to be used with a kfold split, the '.csv' file with image paths and labels 
    must have the columns 'project_id' and 'target'.
    """

    def __init__(self, 
                 img_dir: str | Path, 
                 splits: list[np.int64],
                 frame: pd.DataFrame,
                 transform: Compose | None = None,
                 file_extension: Literal[".png", ".jpg", ".jpeg"] = ".png") -> None:

        if isinstance(img_dir, str):
            img_dir = Path(img_dir)
        if not img_dir.exists():
            raise FileNotFoundError(img_dir)

        self.frame = frame
        self.img_dir = img_dir
        self.file_extension = file_extension
        self.transform = transform


        self.splits = [int(i) for i in splits]

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.frame.loc[self.splits[index]]

        # Get image path and find extension
        img_path = self.img_dir / (str(item["project_id"]) + self.file_extension)

        # Assing image and label
        image = decode_image(source = img_path)
    
        label = torch.tensor(data = item["target"],
                             dtype = torch.float)

        if self.transform is not None:
            image = self.transform(image)

        return image, label

class SplitDatasetPreload(Dataset):
    
    """
    A custom Dataset implementation to be used with a kfold split, and preloaded images in RAM.
    """

    def __init__(self, 
                 splits: list[np.int64], 
                 frame: pd.DataFrame) -> None:

        self.frame = frame
        self.splits = [int(i) for i in splits]

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:

        # Assing image and label
        image = self.frame["img"][self.splits[index]]
    
        label = torch.tensor(self.frame["target"][self.splits[index]],
                             dtype = torch.float)

        return image, label