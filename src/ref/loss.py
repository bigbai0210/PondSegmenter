from typing import Iterable

import torch
from torch import nn

from src.framework.loss import Loss


class SegLoss(Loss):
    """
    兼容多任务模型需求的损失函数基类
    """

    def __init__(self):
        super().__init__(sub_loss_names=["seg"])
        self.bce = nn.BCEWithLogitsLoss()

    def calculate_loss(self, outputs, targets, inputs=None) -> Iterable[torch.Tensor]:
        # 推理产生loss，将结果封装成字典，并运用子损失权重进行加权从而产生总损失
        return [
            self.bce(outputs.squeeze(1), targets),
        ]
