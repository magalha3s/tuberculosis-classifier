"""
This experiment is intended to evaluate the performance of multiple loss functions, in fine-tuning a medical 
binary classifier model.
"""

import mlflow
import torch
from dotenv import load_dotenv
from hasloss import HLinearLoss, HLogLoss, HQuadraticLoss
from torch.utils.data import DataLoader

from engine.datasets.kfold import SplitDatasetPreload
from engine.epoch import epoch_step
from engine.metrics import MedicalMetric
from engine.test import test_eval
from utils import helper_functions, memory
from utils.transforms.densenet121 import gray_224

from pathlib import Path
torch.set_float32_matmul_precision("high")

params = {
    "batch_size": 32,
    "epochs": 30,
    "lr": 0.001,
    "device": "cuda",
    "samples": 9,
}

load_dotenv("/home/miguel.magalhaes/Documents/tuberculosis-classifier/paths.env")
splits_path, csv_path, images_dir = helper_functions.get_env("shenzen")

frame = memory.image_preload(
    csv_path=csv_path, img_folder=images_dir, transform=gray_224
)

loss_list = [
    torch.nn.BCEWithLogitsLoss,
    torch.nn.L1Loss,
    torch.nn.SmoothL1Loss,
    torch.nn.MSELoss,
    HLogLoss,
    HLinearLoss,
    HQuadraticLoss
]

measure = MedicalMetric(threshold=0.5, device=params["device"])

ROOT = Path(__file__).resolve().parents[1]   # .../tuberculosis-classifier
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")

#mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Loss Function")
mlflow.enable_system_metrics_logging()

for criterion_cls in loss_list:

    model_gen = helper_functions.get_model()

    with mlflow.start_run(run_name=f"{criterion_cls.__name__}-AdamW") as run:
        metrics_epoch = helper_functions.get_metrics(epochs=params["epochs"])
        metrics_test = helper_functions.get_test_metrics()

        mlflow.log_params(params=params)

        for (i, j), split in helper_functions.sample_splits(
            splits_path, size=params["samples"]
        ):

            model = next(model_gen).to(params["device"])

            optimizer = torch.optim.AdamW(
                params=model.classifier.parameters(), lr=params["lr"]
            )

            criterion = criterion_cls()

            train_dataset = SplitDatasetPreload(frame=frame, splits=split[0])

            validation_dataset = SplitDatasetPreload(frame=frame, splits=split[1])

            test_dataset = SplitDatasetPreload(frame=frame, splits=split[2])

            train_dataloader = DataLoader(
                dataset=train_dataset,
                batch_size=params["batch_size"],
                shuffle=True,
                num_workers=4,
                pin_memory=True,
            )

            validation_dataloader = DataLoader(
                dataset=validation_dataset,
                batch_size=params["batch_size"],
                num_workers=4,
                pin_memory=True,
            )

            test_dataloader = DataLoader(
                dataset=test_dataset,
                batch_size=params["batch_size"],
                num_workers=4,
                pin_memory=True,
            )

            epoch = 0

            train_size = len(train_dataset)

            val_size = len(validation_dataset)

            test_size = len(test_dataset)

            while epoch < params["epochs"]:         
                loss_sum_train, loss_sum_val, y_pred_val, y_target_val = epoch_step(
                    model=model,
                    optimizer=optimizer,
                    criterion=criterion,
                    train_dataloader=train_dataloader,
                    validation_dataloader=validation_dataloader,
                    batch_norm_freeze=True,
                    device=params["device"],
                    train_precision="bf16",
                )

                measure.reset()
                measure.update(y_pred=y_pred_val, y_target=y_target_val)

                loss_train = loss_sum_train / train_size

                loss_val = loss_sum_val  / val_size

                sensitivity_val, specificity_val, sum_product_val = measure.compute()

                metrics_epoch[epoch]["loss_train"] += loss_train.item()

                metrics_epoch[epoch]["loss_val"] += loss_val.item()

                metrics_epoch[epoch]["sensitivity_val"] += sensitivity_val.item()

                metrics_epoch[epoch]["specificity_val"] += specificity_val.item()

                metrics_epoch[epoch]["sum_product_val"] += sum_product_val.item()


                epoch += 1

            loss_sum_test, y_pred_test, y_target_test = test_eval(
                model=model,
                criterion=criterion,
                test_dataloader=test_dataloader,
                device=params["device"],
            )

            measure.reset()
            measure.update(y_pred=y_pred_test, y_target=y_target_test)

            loss_test = loss_sum_test / test_size

            sensitivity_test, specificity_test, sum_product_test = measure.compute()

            metrics_test["loss_test"] += loss_test.item()

            metrics_test["sensitivity_test"] += sensitivity_test.item()

            metrics_test["specificity_test"] += specificity_test.item()

            metrics_test["sum_product_test"] += sum_product_test.item()



        for epoch, metric in metrics_epoch.items():
            helper_functions.avg_metrics(metric, size=params["samples"])

            mlflow.log_metrics(metric, step=epoch)

        helper_functions.avg_metrics(metrics_test, size=params["samples"])

        mlflow.log_metrics(metrics_test)
