"""按物理量映射到颜色的调色板，供各演示脚本复用。

单独成模块的原因：``render_preview.py`` 与 ``run_blank_sim.py`` 都要按速度着色，
若后者从前者 import，就变成"脚本依赖脚本"，单独运行任一脚本都会把另一个的
argparse 定义也拉进来；抽到 render 包内即可各自独立 import。
"""
from __future__ import division

import numpy as np

# 蓝 -> 青 -> 黄 -> 红。低速冷色、高速暖色，配合球体着色器的明暗能读出速度梯度。
_SPEED_STOPS = np.array([[0.25, 0.45, 0.95], [0.20, 0.85, 0.85],
                         [0.95, 0.85, 0.25], [0.95, 0.35, 0.25]], dtype=np.float32)


def speed_colors(vel, quantile=95.0):
    """把速度模长映射到 RGB。

    参数：
        vel      : (n,3) 速度（单位 m/s），numpy 或 torch tensor 均可。
        quantile : 归一化用的分位数（0~100）。用分位数而不是最大值，是为了避免
                   个别飞出画面的快球把整帧颜色压到冷色端。
    返回：
        (n,3) float32 数组，各分量位于 [0,1]。
    """
    vel = np.asarray(vel, dtype=np.float32)
    speed = np.linalg.norm(vel, axis=1)
    scale = float(np.percentile(speed, quantile)) + 1e-6
    t = np.clip(speed / scale, 0.0, 1.0)
    idx = t * (len(_SPEED_STOPS) - 1)
    lo = np.floor(idx).astype(np.int32)
    hi = np.minimum(lo + 1, len(_SPEED_STOPS) - 1)
    frac = (idx - lo)[:, None]
    return _SPEED_STOPS[lo] * (1.0 - frac) + _SPEED_STOPS[hi] * frac
