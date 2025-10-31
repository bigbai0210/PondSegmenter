from abc import ABC

import torch

from .decoder import Decoder
from .summarizer import Summarizer
from .worker import Worker


class Validator(Worker, ABC):
    JOB_NAME = "validate"

    def __init__(self):
        Worker.__init__(self)
        self.decoder = self.init_decoder()
        self.summarizer = self.init_summarizer()

    @torch.no_grad()
    def process_batch(self, batch_data):
        inputs, targets, labels = batch_data
        outputs, loss_dict = self.runner.forward(inputs, targets)
        results = [
            self.decoder.post_process(result_decoded)
            for result_decoded in self.decoder.decode_for_val(outputs)
        ]
        self.summarizer.update(loss_dict, results, labels)
        return outputs, results

    def before_work_hook(self):
        # 评估状态下，不做参数优化，因此不需要梯度，也没必要做误差的梯度反传
        if self.runner.ema is not None:
            self.runner.ema.apply_shadow()
        self.runner.model.eval()

    def after_work_hook(self):
        # 记录评估指标
        loss_summary, metrics_summary = self.summarizer.summarize()
        for sl in self.runner.sub_loggers:
            sl.log_val(loss_summary, metrics_summary, self.runner.current_epoch)
        if self.runner.ema is not None:
            self.runner.ema.restore()

    def init_summarizer(self) -> Summarizer:
        """
        初始化总结器，总结器要继承Summarizer基类，并实现相应接口

        Example:
            >>> class MySummarizer(Summarizer):  # 总结器要继承Summarizer基类
            >>>     pass  # 此处仅为示意，实际上还要实现相应接口
            >>> return MySummarizer()
        """
        raise NotImplementedError

    def init_decoder(self) -> Decoder:
        """
        初始化Decoder，其作用是做解码与后处理。解码与后处理的区别是：是否存在唯一确定的计算方法。
        详情可参看Decoder类的decode_for_test和post_process方法的docstring
        """
        raise NotImplementedError
