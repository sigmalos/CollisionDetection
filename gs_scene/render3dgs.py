"""3DGS 静态场景渲染（复用 ~/gaussian-splatting 的 rasterizer，不修改该仓库）。

设计要点（见 docs/algorithm_design.md §7）：
* 相机直接取自数据集自带的 ``cameras.json``，避免自己推导 3DGS/COLMAP 的
  ``(right, down, forward)`` 相机约定时出错；
* rasterizer 的 ``depth`` 通道其实是 **累积的期望逆视深**（实测 1/depth ≈ 1.01·z，
  在 alpha≈1 的不透明像素上等价于 1/z），所以这里统一换算成米制的视深
  ``z = 1/depth`` 再返回，直接喂给 :class:`render.offscreen.Renderer`
  的深度初始化通道，即可让 OpenGL 小球与高斯场景互相遮挡；
* 场景在仿真中保持静止，所以 3DGS 的 RGB/深度只需渲染一次并缓存。
"""
from __future__ import division

import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.expanduser("~/gaussian-splatting")


def add_repo_path():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


class MinimalCamera(object):
    """只实现 ``gaussian_renderer.render`` 需要的最小相机接口。"""

    def __init__(self, R, T, fovx, fovy, width, height, znear=0.01, zfar=100.0):
        add_repo_path()
        from utils.graphics_utils import getWorld2View2, getProjectionMatrix
        self.R = np.asarray(R, dtype=np.float64)          # world -> camera 旋转
        self.T = np.asarray(T, dtype=np.float64)          # -R^T @ C
        self.FoVx = float(fovx)
        self.FoVy = float(fovy)
        self.image_width = int(width)
        self.image_height = int(height)
        self.znear, self.zfar = float(znear), float(zfar)
        self.world_view_transform = torch.tensor(
            getWorld2View2(self.R, self.T)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(
            znear=self.znear, zfar=self.zfar, fovX=self.FoVx,
            fovY=self.FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    # -- 便捷量 ---------------------------------------------------------
    @property
    def position(self):
        return self.camera_center.detach().cpu().numpy().astype(np.float64)

    @property
    def axes(self):
        """相机在世界系下的 (right, down, forward)，单位向量。

        注意``R`` 的**列**才是相机坐标轴在世界系下的表示（``R`` 是 C2W 的旋转），
        相机沿 +z 看出去，所以 forward = ``R[:, 2]``；用行会得到完全错误的朝向。
        """
        return self.R[:, 0].copy(), self.R[:, 1].copy(), self.R[:, 2].copy()


def camera_from_entry(entry, out_width=None, out_height=None):
    """由 ``cameras.json`` 的一条记录构造相机；等比缩放输出分辨率。"""
    w0, h0 = float(entry["width"]), float(entry["height"])
    if out_width is None:
        out_width = 1280
    if out_height is None:
        out_height = int(round(out_width * h0 / w0))
    s = float(out_width) / w0
    fx, fy = float(entry["fx"]) * s, float(entry["fy"]) * s
    fovx = 2.0 * math.atan(0.5 * out_width / fx)
    fovy = 2.0 * math.atan(0.5 * out_height / fy)
    R = np.asarray(entry["rotation"], dtype=np.float64)
    C = np.asarray(entry["position"], dtype=np.float64)
    T = -R.T.dot(C)
    cam = MinimalCamera(R, T, fovx, fovy, out_width, out_height)
    cam.name = entry.get("img_name", "")
    cam.fx, cam.fy = fx, fy
    return cam


def load_cameras(scene_dir):
    path = os.path.join(scene_dir, "cameras.json")
    with open(path, "r") as f:
        return json.load(f)


class Scene3DGS(object):
    """加载一次 ``point_cloud.ply``，提供静态背景渲染。"""

    def __init__(self, ply_path, sh_degree=3, white_background=False):
        add_repo_path()
        from scene.gaussian_model import GaussianModel
        from utils.general_utils import build_rotation  # noqa: F401  (确保包可导入)
        self.ply_path = ply_path
        self.pc = GaussianModel(sh_degree)
        self.pc.load_ply(ply_path)
        self.pc.active_sh_degree = sh_degree
        self.white_background = bool(white_background)
        bg = torch.tensor([1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0],
                          dtype=torch.float32, device="cuda")
        from argparse import Namespace
        self.pipe = Namespace(debug=False, antialiasing=False,
                             compute_cov3D_python=False, convert_SHs_python=False)
        self.bg = bg

    def render(self, camera):
        """返回 (rgb uint8 HxWx3, z float32 HxW)。

        ``z`` 是相机坐标系下的视深（米，正值）；``z<=0`` 表示该像素没有高斯覆盖。
        """
        from gaussian_renderer import render as gs_render
        with torch.no_grad():
            out = gs_render(camera, self.pc, self.pipe, self.bg)
        rgb = out["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
        inv = out["depth"]
        if inv.dim() == 3:
            inv = inv[0]
        inv = inv.detach().cpu().numpy().astype(np.float32)
        # 1/x 对 0 安全：无效像素保持 0（Renderer 会当作无穷远）
        z = np.zeros_like(inv, dtype=np.float32)
        pos = inv > 0.0
        z[pos] = 1.0 / inv[pos]
        return np.ascontiguousarray(rgb), np.ascontiguousarray(z)
