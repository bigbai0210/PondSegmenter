import cv2
import numpy as np

from src.framework.decoder import Decoder


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class MyDecoder(Decoder):
    def __init__(self, conf_thresh):
        self.conf_thresh = conf_thresh
        self.conf_thresh_logit = -np.log(1 / conf_thresh - 1)

    def decode_for_test(self, output):
        # 0. 应用阈值区分前背景形成掩码
        mask = sigmoid(output[0][0, 0]) >= self.conf_thresh
        # 1. 腐蚀掩码图以减少噪声和小连通域
        kernel = np.ones((3, 3), np.uint8)
        eroded_binary_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        # 2. 通过轮廓查找连通域
        contours, _ = cv2.findContours(
            eroded_binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # 3. 将每个连通域转换为多边形表示
        polygons = []
        for contour in contours:
            # 使用多边形近似简化轮廓
            epsilon = 0.005 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            # 提取坐标点 [x, y]
            if len(approx) >= 3:  # 至少需要3个点才能形成多边形
                polygons.append(approx.reshape(-1, 2))
        return polygons

    def decode_for_val(self, outputs):
        return (outputs.squeeze() > self.conf_thresh_logit).detach().cpu().numpy()

    def post_process(self, result_decoded):
        return result_decoded
