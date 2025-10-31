import pickle
import random

import cv2
import numpy as np
from torch.utils.data import ConcatDataset

from src.framework.dataset import NNDataset, collate_fn
from src.ref import simplify_polygon


def calc_iou(bbox1, bbox2):
    x11, y11, x12, y12 = bbox1.transpose()
    x21, y21, x22, y22 = bbox2
    w = np.minimum(x12, x22) - np.maximum(x11, x21)
    h = np.minimum(y12, y22) - np.maximum(y11, y21)
    si = w.clip(min=0) * h.clip(min=0)
    su = (x12 - x11) * (y12 - y11) + (x22 - x21) * (y22 - y21) - si
    return si / (su + 1e-7)


class Subset(NNDataset):
    CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    JITTER_RANGE = 0.15

    def __init__(self, label_path, size):
        with open(label_path, "rb") as f:
            label = pickle.load(f)
        self.img = cv2.imread(
            label_path.replace("labels", "images").replace(".pkl", ".jpg")
        )
        self.h, self.w = self.img.shape[:2]
        self.n_patches = int(self.h * self.w / size ** 2)
        self.polygons = label["polygons"]
        self.bboxes = label["bboxes"]
        self.size = size
        self.unit_square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        self.dst_template = np.array(
            [[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32
        )

    def __len__(self) -> int:
        return self.n_patches

    def __getitem__(self, index):
        ipt, tgt, _ = super(Subset, self).__getitem__(index)
        return ipt, tgt, tgt.astype(bool)  # 出于精度评估的特殊需要，返回像素级真值

    def restore_data(self, index):
        vt_src = self.gen_src_vertex()
        vt_dst = self.gen_dst_vertex()
        return (
            self.get_dst_img(vt_src, vt_dst),
            self.get_polygons(vt_src, vt_dst),
        )

    def augment(self, image, label):
        return self.color_aug(image), label

    def build_target(self, label):
        msk = np.zeros((self.size, self.size), dtype=np.float32)
        for poly in label:
            if len(poly) > 0:
                cv2.fillPoly(msk, [np.round(poly).astype(np.int32)], 1)
        return msk

    def gen_src_vertex(self):
        """生成源区域顶点（在原图中的随机四边形区域）"""
        # 1. 创建基础正方形并添加随机扰动，并缩放至目标尺寸
        jitter = np.random.uniform(-self.JITTER_RANGE, self.JITTER_RANGE, (4, 2))
        square = (self.unit_square + jitter) * self.size
        # 2. 随机旋转，构建旋转矩阵
        rot_mat = cv2.getRotationMatrix2D(
            (self.size / 2, self.size / 2), random.uniform(0, 360), 1.0
        )
        square = cv2.transform(square.reshape(1, -1, 2), rot_mat).reshape(-1, 2)
        # 3. 在原图中找到合理位置安放此四边形
        x, y = square.transpose()
        dx_max = self.w - x.max() + x.min()
        dy_max = self.h - y.max() + y.min()
        square += np.array([random.uniform(0, dx_max), random.uniform(0, dy_max)])
        return square.astype(np.int32)

    def gen_dst_vertex(self):
        """生成目标区域顶点（正矩形，可能翻转）"""
        # 创建目标正方形（正立）
        dst_square = self.dst_template.copy()
        # 随机翻转
        if random.random() > 0.5:  # 水平翻转
            dst_square[:, 0] = self.size - dst_square[:, 0]
        if random.random() > 0.5:  # 垂直翻转
            dst_square[:, 1] = self.size - dst_square[:, 1]
        return dst_square.astype(np.int32)

    def get_dst_img(self, vt_src, vt_dst):
        """获取目标图像"""
        # 1. 获取源区域的外接矩形ROI
        x, y = vt_src.transpose()
        x1, y1 = x.min(), y.min()
        x2, y2 = x.max(), y.max()

        # 添加检查：确保矩形区域有效
        if x2 <= x1 or y2 <= y1:
            # 返回一个默认图像（例如全黑或全白）
            default_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            # 或者使用白色背景：default_img = np.ones((self.size, self.size, 3), dtype=np.uint8) * 255
            return default_img

        # 2. 截取子图
        patch = self.img[y1:y2, x1:x2]

        # 再次检查截取的子图是否有效
        if patch.size == 0:
            default_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            return default_img

        # 3. 更新源顶点坐标（相对于子图）
        vt_src_rel = (vt_src - np.array([x1, y1])).astype(np.float32)

        # 4. 计算透视变换矩阵
        pt_mat = cv2.getPerspectiveTransform(vt_src_rel, vt_dst.astype(np.float32))

        # 5. 应用透视变换
        try:
            result = cv2.warpPerspective(patch, pt_mat, (self.size, self.size))
            return result
        except cv2.error as e:
            # 如果变换失败，返回默认图像
            print(f"透视变换失败: {e}")
            default_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            return default_img

    def get_polygons(self, vt_src, vt_dst):
        """生成多边形掩码"""
        x, y = vt_src.transpose()
        x1, y1, x2, y2 = x.min(), y.min(), x.max(), y.max()
        iou = calc_iou(self.bboxes, np.array([x1, y1, x2, y2]))
        if not np.any(iou):
            return []
        pt_mat = cv2.getPerspectiveTransform(
            vt_src.astype(np.float32), vt_dst.astype(np.float32)
        )
        return [
            simplify_polygon(
                cv2.perspectiveTransform(poly.reshape(-1, 1, 2), pt_mat)
                .reshape(-1, 2)
                .clip(min=0, max=self.size)
            )
            for poly in self.polygons[iou > 0]
        ]

    @classmethod
    def color_aug(cls, image):
        """颜色增强"""
        if random.random() > 0.5:
            image = cv2.GaussianBlur(image, (3, 3), 0)
        if random.random() > 0.5:
            image = cv2.merge([cls.CLAHE.apply(_) for _ in cv2.split(image)])
        if random.random() > 0.5:
            image_gamma = np.uint8(np.power((image / 255.0), 2) * 255.0)
            cv2.normalize(image_gamma, image_gamma, 0, 255, cv2.NORM_MINMAX)
            cv2.convertScaleAbs(image_gamma, image_gamma)
            image = image_gamma
        return image


def pond_data(label_paths, size):  # 定义合并数据集方法
    dataset = ConcatDataset([Subset(_, size) for _ in label_paths])
    dataset.collate_fn = collate_fn
    return dataset


if __name__ == "__main__":
    ds = pond_data(
        label_paths=["../../resource/data/labels/1.pkl"],
        size=416,
    )
    while 1:
        img, msk, lbl = ds[0]
        cv2.imshow("image", img.astype(np.uint8).transpose(1, 2, 0))
        cv2.imshow("mask", msk)
        cv2.waitKey(0)
