from torch.utils.data import DataLoader
from tqdm import tqdm

from src.framework.dataset import NNDataset


class Worker:
    """
    批处理器的封装类，持有主程序类Runner的引用，因此也享有Runner拥有的全部资源。
    Runner与Worker是一对多的关系，Runner可以串联不同Worker的推理逻辑，并在后者工作时提供必要的资源。
    Runner与Worker的关系，类似于团队管理者与团队成员的关系。
    """

    JOB_NAME = None
    DESC_TEMPLATE = "{job_name} for epoch:{step}"

    def __init__(self):
        self.runner = None
        self.dataset = self.init_dataset()
        self.data_loader = self.init_data_loader()
        self.data_loader.collate_fn = self.dataset.collate_fn

    def init_runner(self, runner):
        # 互锁机制，Worker的功能可供Runner调度，Runner也要为Worker提供手头的必要资源
        # Runner为Worker提供资源的的途径便是将资源公有化，并令Worker持有Runner的引用
        self.runner = runner

    def work(self):
        self.before_work_hook()
        for batch_data in self.get_warped_data_loader():
            self.process_batch(batch_data)
        self.after_work_hook()

    def get_warped_data_loader(self):
        return tqdm(self.data_loader, desc=self.get_desc())

    def before_work_hook(self):
        """
        前置工作，如设置模型状态，初始化推理数据集，等等
        """
        raise NotImplementedError

    def get_desc(self):
        return self.DESC_TEMPLATE.format(
            job_name=self.JOB_NAME, step=self.runner.current_epoch
        )

    def process_batch(self, batch_data):
        """
        批处理逻辑
        """
        raise NotImplementedError

    def after_work_hook(self):
        """
        后置工作，用途参见子类实现
        """
        raise NotImplementedError

    def init_dataset(self) -> NNDataset:
        """
        初始化数据集，注意，数据集需要继承NNDataset并实现相关接口
        """
        raise NotImplementedError

    def init_data_loader(self) -> DataLoader:
        """
        初始化数据加载器

        Example:
            >>> return DataLoader(self.dataset, batch_size=512, num_workers=4, shuffle=True)
        """
        raise NotImplementedError
