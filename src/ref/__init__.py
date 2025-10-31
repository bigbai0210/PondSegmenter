import numpy as np


def simplify_polygon(old_poly):
    # 简化polygon表示，去除重复的相邻点，按顺序返回剩余的点
    tail = old_poly[1:]
    msk = np.where(np.abs(tail - old_poly[:-1]).sum(1) != 0)
    return np.concatenate([old_poly[:1], tail[msk]])
