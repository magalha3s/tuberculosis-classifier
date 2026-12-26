from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Literal

    from torchvision.transforms import v2

import logging
import time
from pathlib import Path

import pandas as pd
import torch
from torchcodec.decoders._image_decoders import decode_image

logger = logging.getLogger(__name__)


def preload_images(
    csv_path: str | Path,
    img_folder: str | Path,
    transform: v2.Compose | v2.Transform | None = None,
    extension: Literal[".png", ".jpg", "jpeg"] = ".png",
    debug: bool = False,
) -> pd.DataFrame:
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

    frame = pd.read_csv(filepath_or_buffer=csv_path, index_col=0)

    frame = frame[["project_id", "target"]]

    if "project_id" not in frame.columns:
        raise RuntimeError("'project_id' column not found in csv")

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
            img_raw = decode_image(source=img_path, mode="GRAY")

            if transform is not None:
                img_raw = transform(img_raw)

            loaded_image_column.append(img_raw)

        else:
            loaded_image_column_debug.append(project_id)

        loaded_image_column_index.append(index)

    frame["img"] = pd.Series(
        data=loaded_image_column if not debug else loaded_image_column_debug,
        index=loaded_image_column_index,
    )

    loading_end = time.time()

    logger.info(f"preload took: {loading_end - loading_start:.2f}s")

    return frame
