import torch
import numpy as np
from torch.nn import Module
from torch.cuda import amp

from .sub_loggers import *
from .ema import EMA


def to_device(obj, device):
    if isinstance(obj, (tuple, list)):
        obj = [to_device(x, device) for x in obj]
    elif isinstance(obj, dict):
        new_obj = dict()
        for k, v in obj.items():
            new_obj[k] = to_device(v, device)
        obj = new_obj
    elif torch.is_tensor(obj):
        obj = obj.to(device)
    return obj


class Manager:
    LOG_DIR = "logs/"
    BATCH_KEY = "batch"
    EPOCH_KEY = "epoch"
    STATE_DICT_DIR = "state_dicts/"
    MODEL_KEY = "model"

    def __init__(
        self,
        resource_dir: str,
        epochs: int = 0,
        validate_interval: int = 1,
        relative_load_path: str = None,
        gpu_id: int = None,
        save_name_prefix: str = None,
        save_limit=None,
        enable_amp=False,
        ema_gamma=1,
    ):
        """
        :param resource_dir: 资源文件根目录
        :param epochs: 本次训练要迭代的总轮次
        :param validate_interval: 每训练几轮评估一次（首轮训练结束即开始评估）
        :param relative_load_path: 待加载模型参数文件对于resource_dir的相对路径
        :param gpu_id: gpu序号，使用前，应确认指定序号下的gpu显存充足，以排除OOM风险
        :param save_name_prefix: 保存的模型文件的名称前缀
        :param save_limit: 最多保存的模型文件数量，超过此数量时，删除早先的文件
        :param enable_amp: 是否运用自动混合精度，默认为不使用
        :param ema_gamma: 滑动参数平均系数，取值范围为0~1，默认为1，即不对参数应用滑动平均
        """
        # dist init
        self.resource_dir = resource_dir
        self.model = self.init_model()
        # load state dict
        self.loaded_sd = None
        if relative_load_path:
            self.load_state_dict(relative_load_path)
        # transform context
        use_gpu = torch.cuda.is_available() and gpu_id is not None
        self.device = torch.device("cuda:" + str(gpu_id) if use_gpu else "cpu")

        self.model = self.model.to(self.device)

        # validator & logger(master only)
        self.validator = self.init_validator()
        if self.validator is not None:  # 用互锁的方式提供资源
            self.validator.init_runner(self)

        # sub_loggers被trainer和validator共用，是一组接口相同，行为不同的日志记录器
        self.log_dir = self.gen_log_dir()
        os.makedirs(self.log_dir, exist_ok=True)
        self.sub_loggers = self.init_sub_loggers()

        # state dict
        if self.loaded_sd is not None:
            self.current_epoch = self.loaded_sd[self.EPOCH_KEY] + 1
            self.current_batch = self.loaded_sd[self.BATCH_KEY] + 1
        else:
            self.current_epoch = 0
            self.current_batch = 0
        self.epochs_left = epochs

        # ema
        assert 0 <= ema_gamma <= 1
        self.ema = EMA(self.model, ema_gamma) if ema_gamma < 1 else None

        # trainer
        self.enable_amp = enable_amp
        self.trainer = self.init_trainer()
        if self.trainer is not None:  # 用互锁的方式提供资源
            self.trainer.init_runner(self)

        # loss
        self.loss = self.init_loss()

        # other
        self.tpv = validate_interval
        self.state_dict_dir = os.path.join(self.resource_dir, self.STATE_DICT_DIR)
        self.save_name_template = save_name_prefix + "{epoch_idx}.pth"
        self.save_limit = save_limit

    def load_state_dict(self, relative_load_path):
        """
        加载预训练模型：
            可以是先前训练中保存的pth
            也可以是先前导出过程中产生的
            抑或是从发版页面下载的pth（也是导出产生的）
            也可以是第三方的pth，此时要保证需要加载的参数名称严格对应
        可以通过重载实现一些自定义功能
        """
        sd_path = os.path.join(self.resource_dir, relative_load_path)
        self.loaded_sd = torch.load(sd_path, map_location="cpu")
        if self.MODEL_KEY not in self.loaded_sd:
            self.loaded_sd = {self.MODEL_KEY: self.loaded_sd}
        try:
            load_res = self.model.load_state_dict(
                self.loaded_sd[self.MODEL_KEY], strict=False
            )
            print("load state_dict result:", load_res)
        except Exception as e:
            print(e)

    def gen_log_dir(self):
        return os.path.join(
            self.resource_dir, self.LOG_DIR, time.strftime("%y%m%d_%H%M/")
        )

    def init_sub_loggers(self):
        """初始化日志记录器，默认初始化tensorboard和text两个记录器

        :return 日志记录器列表，列表中元素需为SubLogger的子类对象
        """
        return [TBLogger(self.log_dir), TXTLogger(self.log_dir)]

    def run(self):
        if self.trainer is not None:
            for _ in range(self.epochs_left):
                self.trainer.work()
                self.save()
                self.clear()
                if self.validator and self.current_epoch % self.tpv == 0:
                    self.validator.work()
                self.current_epoch += 1
        elif self.validator is not None:
            self.current_epoch -= 1
            self.validator.work()
        else:
            raise Exception("trainer和validator中应至少有一个非空")

    def save(self):
        """保存存储参数文件，文件中包含如下信息：
        1.模型(model)参数字典
        2.当前累计训练代数(epoch)
        3.当前累计训练批数(batch)
        4.优化器(optimizer)参数字典
        5.学习率规划器(scheduler)参数字典
        """
        if self.ema is not None:
            self.ema.apply_shadow()
        os.makedirs(self.state_dict_dir, exist_ok=True)
        state_dict = {
            self.MODEL_KEY: self.model.state_dict(),
            self.EPOCH_KEY: self.current_epoch,
            self.BATCH_KEY: self.current_batch,
        }
        self.trainer.add_info(state_dict)
        path = os.path.join(
            self.state_dict_dir,
            self.save_name_template.format(epoch_idx=self.current_epoch),
        )
        torch.save(state_dict, path)

        if self.ema is not None:
            self.ema.restore()

    def clear(self):
        # 滚动删除超出self.save_limit数量限制的早先参数文件
        if self.save_limit is None:
            return
        names = os.listdir(self.state_dict_dir)
        if len(names) <= self.save_limit:
            return
        paths, create_times = [], []
        for name in names:
            path = os.path.join(self.state_dict_dir, name)
            paths.append(path)
            create_times.append(os.stat(path).st_ctime)
        del_indexes = np.argsort(create_times)[: -self.save_limit]
        for path in np.array(paths)[del_indexes].tolist():
            os.remove(path)

    def forward(self, inputs, targets):
        targets = to_device(targets, self.device)
        with amp.autocast(enabled=self.enable_amp):
            outputs = self.model(to_device(inputs, self.device))
            loss = self.loss(outputs, targets, to_device(inputs, self.device))
        return outputs, loss

    def init_model(self) -> Module:
        raise NotImplementedError

    def init_trainer(self):
        raise NotImplementedError

    def init_validator(self):
        raise NotImplementedError

    def init_loss(self):
        raise NotImplementedError
