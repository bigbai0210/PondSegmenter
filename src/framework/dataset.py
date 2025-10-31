import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from typing import Tuple, Any


def stack(x):
    if isinstance(x[0], np.ndarray):
        return torch.from_numpy(np.stack(x))
    return torch.stack(x)


def collate_fn(batch_data):
    """
    对批数据进行转置，从而使其转化成定长（与单个元素长度相同）输出,
    在此过程中，同类的数据将被聚集(collect)到一起.
    """

    """
    对批数据进行转置，从而使其转化成定长（与单个元素长度相同）输出,
    在此过程中，同类的数据将被聚集(collect)到一起.
    """
    batch = list(zip(*batch_data))
    to_collect, labels = batch[-2:]
    if isinstance(to_collect[0], (np.ndarray, Tensor)):
        collection = stack(to_collect)
    elif isinstance(to_collect[0], (tuple, list)):
        collection = [stack(target) for target in zip(*to_collect)]
    elif isinstance(to_collect[0], dict):
        collection = {
            sub_targets[0][0]: stack([sub_target for _, sub_target in sub_targets])
            for sub_targets in zip(*[target.items() for target in to_collect])
        }
    else:
        raise NotImplementedError
    if len(batch) == 3:
        return torch.from_numpy(np.stack(batch[0])), collection, labels
    return collection, labels


class NNDataset(Dataset):
    def __getitem__(self, index):
        image_org, label_org = self.restore_data(index)
        image_aug, label_aug = self.augment(image_org, label_org)
        return (
            self.build_input(image_aug),
            self.build_target(label_aug),
            label_aug,
        )

    @staticmethod
    def build_input(image_aug):
        return image_aug.astype(np.float32).transpose([2, 0, 1])

    def __len__(self) -> int:
        """
        :return:
            数据集中所含的样本数量
        """
        raise NotImplementedError

    def restore_data(self, index) -> Tuple[np.ndarray, Any]:
        """
        从系统中读取样本数据并返回
        """
        raise NotImplementedError

    def augment(self, image, label) -> Tuple[np.ndarray, Any]:
        """数据增强，若不需要增强，则仅做数据透传即可

        :param image:
            原始图片
        :param label:
            原始标签
        :return:
            经数据增强后的图片和标签
        """
        raise NotImplementedError

    def build_target(self, label):
        """
        构建预测目标，即”编码“。
        该过程将原始标签加工为同质化的数据，后者随后对接损失函数，从而为模型提供直接的监督。
        """
        raise NotImplementedError

    @staticmethod
    def collate_fn(batch_data):
        """
        对批数据进行转置，从而使其转化成定长（与单个元素长度相同）输出,
        在此过程中，同类的数据将被聚集(collect)到一起.
        """
        return collate_fn(batch_data)
