import os

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader

from src.framework.validator import Validator
from src.ref.decoder import MyDecoder
from src.ref.summarizer import SegSummarizer

torch.multiprocessing.set_sharing_strategy("file_system")

import sys

sys.path.append("../../")

from src.framework.manager import Manager
from src.framework.trainer import Trainer
from src.ref.dataset import pond_data
from src.ref.loss import SegLoss
from src.scripts import input_size, model


class PCTrainer(Trainer):
    def init_optimizer(self):
        return AdamW(params=self.params(), lr=1e-3)

    def init_lr_scheduler(self):
        return ExponentialLR(optimizer=self.optimizer, gamma=1 - 1e-2)

    def init_dataset(self):
        return pond_data(
            label_paths=[f"../../resource/data/labels/{i}.pkl" for i in (1, 2)],
            size=input_size,
        )

    def init_data_loader(self):
        return DataLoader(
            dataset=self.dataset,
            batch_size=16,
            num_workers=4,
            pin_memory=True,
            shuffle=True,
        )


class MyValidator(Validator):
    def init_summarizer(self):
        return SegSummarizer()

    def init_decoder(self):
        return MyDecoder(conf_thresh=0.4)

    def init_dataset(self):
        return pond_data(
            label_paths=[f"../../resource/data/labels/{i}.pkl" for i in (3,)],
            size=input_size,
        )

    def init_data_loader(self) -> DataLoader:
        return DataLoader(
            dataset=self.dataset,
            batch_size=2,
            num_workers=0,
            pin_memory=True,
            shuffle=False,
        )


class PCManager(Manager):
    def __init__(self, epochs, save_name_prefix, validate_interval=1, sd_name=None):
        relative_load_path = (
            None if sd_name is None else os.path.join("state_dicts", sd_name + ".pth")
        )
        super().__init__(
            resource_dir="../../resource",
            epochs=epochs,
            validate_interval=validate_interval,
            relative_load_path=relative_load_path,
            gpu_id=0,
            save_name_prefix=save_name_prefix,
            save_limit=10,
            enable_amp=True,
        )

    def init_model(self):
        return model

    def init_validator(self):
        # 若不需要评估，则返回None
        return MyValidator()

    def init_trainer(self):
        # 若不需要训练，则返回None
        return PCTrainer(load_optimizer=False, load_scheduler=False)

    def init_loss(self):
        return SegLoss()


if __name__ == "__main__":
    PCManager(epochs=100, sd_name=None, save_name_prefix="unet").run()
