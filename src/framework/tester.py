from typing import Iterable, Dict

import cv2
import onnxruntime
import numpy as np

from .decoder import Decoder
from .mutator import Mutator


class Tester:
    """
    加载onnx，完成推理、解码、后处理和展示
    此类得目的一来是看模型运行效果，二来是给设备端部署提供解码和后处理代码样例
    """

    def __init__(self, onnx_file_path: str, wait_key=1):
        self.decoder = self.init_decoder()
        self.mutator = self.init_mutator()
        self.wk = self.init_wk = wait_key
        self.session = onnxruntime.InferenceSession(
            onnx_file_path, providers=["CPUExecutionProvider"]
        )
        inputs_meta = self.session.get_inputs()[0]
        self.h, self.w = inputs_meta.shape[-2:]
        try:
            self.input_name = inputs_meta.npy_name
            self.output_names = [_.npy_name for _ in self.session.get_outputs()]
        except AttributeError:
            self.input_name = inputs_meta.name
            self.output_names = [_.name for _ in self.session.get_outputs()]

    def test(self):
        """
        对每帧图片进行感知、渲染和展示，展示过程中：按q退出，按空格暂停，暂停时按任意键跳下一帧
        """
        for image in self.get_input_stream():
            result_dict = self.process_single_frame(image)
            for name, rendered_image in result_dict.items():
                cv2.imshow(name, rendered_image)
            v = cv2.waitKey(self.wk)
            if v & 0xFF == ord("q"):  # 按q退出
                break
            elif v & 0xFF == ord(" "):  # 按空格暂停
                self.wk = self.init_wk - self.wk
            # 暂停时按任意键跳下一帧

    def post_process(self, result_decoded):
        result = self.decoder.post_process(result_decoded)
        return self.mutator.trans_location(result)

    def process_single_frame(self, image):
        input_arr = self.mutator.mutate_image(image, for_test=True)
        output = self.do_inference(input_arr)
        result_decoded = self.decoder.decode_for_test(output)
        result = self.post_process(result_decoded)
        result_dict = self.render(image, result)
        return result_dict

    def do_inference(self, input_data):
        if input_data is None:
            return None
        return self.session.run(self.output_names, {self.input_name: input_data})

    def init_decoder(self) -> Decoder:
        """初始化解码器，需要继承Decoder基类，并返回此类下的对象实例

        Example:
            >>> class MyDecoder(Decoder):
            >>>     pass
            >>> return MyDecoder()
        """
        raise NotImplementedError

    def init_mutator(self) -> Mutator:
        """初始化位置变换器，作用见Mutator的docstring

        Example:
            >>> # 1.预测结果与位置相关时（如目标检测器），变换器应为双向的
            >>> return Mutator(target_size, crop_area, True)

            >>> # 2.预测结果与位置无关时（如图片分类器），变换器单向即可
            >>> return Mutator(target_size, crop_area, False)
        """
        raise NotImplementedError

    def get_input_stream(self) -> Iterable[np.ndarray]:
        """
        获取视频流，可以是视频，也可以是图片序列

        Example:
            >>> for path in image_paths:
            >>>     yield cv2.imread(path)
        """
        raise NotImplementedError

    def render(self, frame, result) -> Dict[str, np.ndarray]:
        """将感知结果渲染到图片上

        :param frame:
            原始图片（并非缩放后供模型推理的图片）
        :param result:
            推理结果
        :return:
            结果字典，key为结果名称，value为结果图片
        """
        raise NotImplementedError
