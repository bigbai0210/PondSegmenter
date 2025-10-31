from abc import ABC
from typing import Optional

from torch.cuda.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .worker import Worker


class Trainer(Worker, ABC):
    JOB_NAME = "train"
    OPTIMIZER_KEY = "optimizer"
    SCHEDULER_KEY = "scheduler"

    def __init__(
        self,
        accumulation_steps: int = 1,
        load_optimizer: bool = False,
        load_scheduler: bool = False,
    ):
        Worker.__init__(self)
        self.accumulation_steps = accumulation_steps
        self.load_optimizer = load_optimizer
        self.load_scheduler = load_scheduler
        self.optimizer_dir = None
        self.optimizer: Optional[Optimizer] = None
        self.lr_scheduler: Optional[_LRScheduler] = None
        self.scaler = None

    def init_runner(self, manager):
        # 此方法在构造函数之后调用，由于此函数被调用之前，self.runner为空，
        # 故引用self.runner的方法应在此处，而非构造函数中被调用。
        Worker.init_runner(self, manager)
        # optimizer and scheduler
        self.optimizer = self.init_optimizer()
        self.lr_scheduler = self.init_lr_scheduler()
        if manager.loaded_sd is not None:
            self.load_info(manager.loaded_sd)
        # scaler
        self.scaler = GradScaler(enabled=manager.enable_amp)

    def process_batch(self, batch_data):
        inputs, targets, labels = batch_data
        outputs, loss_dict = self.runner.forward(inputs, targets)
        loss = loss_dict["total_loss"] / self.accumulation_steps
        self.scaler.scale(loss).backward()
        if self.runner.current_batch % self.accumulation_steps == 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.runner.ema is not None:
                self.runner.ema.update()
        for sl in self.runner.sub_loggers:
            sl.log_train(loss_dict, self.runner.current_batch)
        self.runner.current_batch += 1
        return outputs

    def before_work_hook(self):
        self.runner.model.train()
        for sl in self.runner.sub_loggers:
            sl.log_info(
                dict(learning_rate=self.optimizer.param_groups[0]["lr"]),
                self.runner.current_epoch,
            )

    def after_work_hook(self):
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

    def params(self):
        return self.runner.model.parameters()

    def load_info(self, state_dict):
        if self.load_optimizer:
            try:
                self.optimizer.load_state_dict(state_dict[self.OPTIMIZER_KEY])
            except Exception as e:
                print(e)
                print(
                    "注意：由于retrain时模型结构变化，优化器中的参数状态无法对应，"
                    "故此时无法加载pretrain时的optimizer参数！！！！"
                )
        if self.load_scheduler and self.SCHEDULER_KEY in state_dict:
            self.lr_scheduler.load_state_dict(state_dict[self.SCHEDULER_KEY])

    def add_info(self, state_dict):
        state_dict[self.OPTIMIZER_KEY] = self.optimizer.state_dict()
        if self.lr_scheduler:
            state_dict[self.SCHEDULER_KEY] = self.lr_scheduler.state_dict()

    def init_optimizer(self) -> Optimizer:
        """
        Example:
            >>> from torch.optim import Optimizer, SGD
            >>> return SGD(params=self.params(), lr=1e-3)
        """
        raise NotImplementedError

    def init_lr_scheduler(self) -> _LRScheduler:
        """
        Example:
            >>> from torch.optim.lr_scheduler import ExponentialLR
            >>> return ExponentialLR(optimizer=self.optimizer, T_max=self.runner.epochs_left)
        """
        raise NotImplementedError
