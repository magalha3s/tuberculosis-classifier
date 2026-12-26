import mlflow
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from engine.datasets.kfold import SplitDatasetPreload
from parameters import get_param
from utils import helper_functions, memory
from utils.transforms.densenet121 import gray_224

BATCH_SIZE = get_param("batch_size")
EPOCHS = get_param("epochs")
LR = get_param("lr")
DEVICE = get_param("device")

# load '.env' and get paths
load_dotenv()
splits_path, csv_path, images_dir = helper_functions.get_env("shenzen")

# frame
frame = memory.image_preload(
    csv_path=csv_path, img_folder=images_dir, transform=gray_224
)

# model
model_gen = helper_functions.get_model()

# mlflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tc_train")

for (i, j), split in helper_functions.sample_splits(splits_path, size=9):
    with mlflow.start_run(run_name=f"Fold {i}{j}") as run:
        train_dataset = SplitDatasetPreload(frame=frame, splits=split[0])

        validation_dataset = SplitDatasetPreload(frame=frame, splits=split[1])

        test_dataset = SplitDatasetPreload(frame=frame, splits=split[2])

        train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )

        validation_dataloader = DataLoader(
            dataset=validation_dataset,
            batch_size=BATCH_SIZE,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )

        test_dataloader = DataLoader(
            dataset=test_dataset,
            batch_size=BATCH_SIZE,
            num_workers=True,
            pin_memory=True,
        )
