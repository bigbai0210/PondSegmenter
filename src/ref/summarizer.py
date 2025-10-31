from src.framework.summarizer import Summarizer


class SegSummarizer(Summarizer):
    def _init_metric_cache(self):
        self.tp = self.fp = self.fn = 0

    def update_metric_cache(self, result, label):
        self.tp += (result == label).sum()
        self.fp += (result * ~label).sum()
        self.fn += (~result * label).sum()

    def calculate_metrics(self):
        p = self.tp / (self.tp + self.fp)
        r = self.tp / (self.tp + self.fn)
        return dict(
            miou=self.tp / (self.tp + self.fp + self.fn),
            precision=p,
            recall=r,
            f_value=2 * p * r / (p + r),
        )
