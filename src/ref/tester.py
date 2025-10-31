from typing import Dict, Iterable

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

from src.framework.decoder import Decoder
from src.framework.mutator import Mutator
from src.framework.tester import Tester
from src.ref.decoder import MyDecoder


class MyTester(Tester):
    def __init__(
        self,
        onnx_file_path,
        wait_key,
        tif_path,
        input_size,
        overlap,
        conf_thresh,
        division,
    ):
        self.tif_path = tif_path
        self.input_size = input_size
        self.overlap = overlap
        self.conf_thresh = conf_thresh
        self.division = division
        super().__init__(onnx_file_path, wait_key)

    def get_input_stream(self) -> Iterable[np.ndarray]:
        with rasterio.open(self.tif_path) as src:
            h, w = src.height, src.width
            stride = self.input_size - self.overlap  # 计算实际步长
            for row in range((h - self.overlap + stride - 1) // stride):
                for col in range((w - self.overlap + stride - 1) // stride):
                    col_off = col * stride
                    row_off = row * stride
                    # 计算实际需要读取的图像区域（可能小于窗口大小）
                    window = Window(
                        col_off=col_off,
                        row_off=row_off,
                        width=min(self.input_size, w - col_off),
                        height=min(self.input_size, h - row_off),
                    )
                    patch = src.read(window=window)  # 读取实际存在的图像数据
                    if patch.max() < 50:
                        continue
                    if not window.width == window.height == self.input_size:
                        full_patch = np.zeros(
                            (src.count, self.input_size, self.input_size),
                            dtype=src.dtypes[0],
                        )
                        full_patch[:, : window.height, : window.width] = patch
                        patch = full_patch / self.division
                    patch = np.ascontiguousarray(patch.transpose([1, 2, 0]))
                    yield patch  # , window, src.transform

    def render(self, frame, result) -> Dict[str, np.ndarray]:
        image = frame.copy()
        for poly in result:
            cv2.polylines(
                image,
                [np.array(poly, dtype=np.int32)],
                isClosed=True,
                color=(0, 255, 255),
                thickness=2,
            )
        return {"result": image}

    def init_decoder(self) -> Decoder:
        return MyDecoder(conf_thresh=self.conf_thresh)

    def init_mutator(self) -> Mutator:
        return Mutator(target_size=(self.input_size, self.input_size))
