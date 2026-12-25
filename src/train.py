# external libs
import torch
import mlflow
from torch.utils.data import DataLoader
from dotenv import load_dotenv

# native libs
import os

# local imports
from utils import helper_functions
from utils.helper_functions import preload_images
from utils.transforms.densenet121 import gray_224
from engine.epoch import epoch_step
from engine.datasets.kfold import SplitDatasetPreload

# parameters
LR = 0.001
BATCH_SIZE = 64
PATIENCE = 5
DELTA = 0.001

# performance
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_TRAIN = True
AMP_OTHERS = False

# load '.env' and get paths
load_dotenv()
splits_path, csv_path, images_dir = helper_functions.get_env("shenzen")

# frame
frame = preload_images(csv_path = csv_path,
                       img_folder = images_dir,
                       transform = gray_224)

# model
model_gen = helper_functions.get_model()


# mlflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tc_train")

for (i,j), split in helper_functions.get_splits(splits_path):

    with mlflow.start_run(run_name = f"Fold {i}{j}") as run:
    
        # datasets
        train_dataset = SplitDatasetPreload(frame= frame,
                                            splits = split[0])

        validation_dataset = SplitDatasetPreload(frame = frame,
                                                 splits = split[1])

        test_dataset = SplitDatasetPreload(frame = frame,
                                           splits = split[2])

        # dataloaders
        train_dataloader = DataLoader(dataset = train_dataset,
                                      batch_size = BATCH_SIZE,
                                      shuffle = True,
                                      num_workers = 4,
                                      persistent_workers = True,
                                      pin_memory = True)

        validation_dataloader = DataLoader(dataset = validation_dataset,
                                           batch_size = BATCH_SIZE,
                                           num_workers = 4,
                                           persistent_workers = True,
                                           pin_memory = True)

        test_dataloader = DataLoader(dataset = test_dataset,
                                     batch_size = BATCH_SIZE,
                                     num_workers = True,
                                     pin_memory = True)
