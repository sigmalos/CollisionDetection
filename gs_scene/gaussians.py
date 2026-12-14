"""把 3D Gaussian Splatting 场景视作大量静态椭球，并对其做球-椭球碰撞检测。

* 每个 Gaussian 的三轴缩放 ``exp(scale_*)`` 乘上 ``kappa``（默认 3，即 3σ 椭球）得到碰撞椭球；
  ``opacity < opacity_min`` 的质点视为噪声、不参与碰撞。
* 场景静态，故只在球所在**局部区域**建一次稠密网格（格宽 ≈ 球半径量级），
  每个椭球的 3σ AABB 会写入它覆盖的所有格；查询时球只需扫自己 AABB 覆盖的格。
  局部化避免了"整个 1e8 格大场景"的显存开销，也天然限制了候选数量。
* 窄相用点到椭球最短距离的一元求根（见 ``docs/algorithm_design.md`` §4.2），方向由梯度给出。

用法：
    scene = GaussianEllipsoidScene(ply_path, region_min, region_max, cell)
    scene.collide(pos, vel, radius, restitution, friction)
"""
from __future__ import division

import os

import numpy as np
import torch

from collision import gpu


def load_ply_gaussians(path, kappa=3.0, opacity_min=0.05, max_gaussians=None,
                       device="cuda"):
    """读取 3DGS 训练输出的 ``point_cloud.ply``，返回椭球参数。

    返回 ``dict``：``centers`` (M,3)、``quat`` (M,4, wxyz)、``scale`` (M,3, 已乘 kappa)、
    ``opacity`` (M,)。
    """
    from plyfile import PlyData
    ply = PlyData.read(path)["vertex"]
    centers = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]],
                             axis=1).astype(np.float32))
    quat = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]],
                    axis=1).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(ply["opacity"], dtype=np.float32)))

    keep = opacity > opacity_min
    keep &= np.all(np.isfinite(centers), axis=1) & np.all(np.isfinite(scales), axis=1)
    idx = np.nonzero(keep)[0]
    if max_gaussians is not None and idx.size > max_gaussians:
        rng = np.random.RandomState(0)
        idx = rng.choice(idx, max_gaussians, replace=False)
    scales = scales[idx] * float(kappa)
    # 夹紧极小尺度，避免二分求根时 (s^2+lam) 下溢
    scales = np.maximum(scales, 1e-6)
    return dict(centers=torch.from_numpy(np.ascontiguousarray(centers[idx])).to(device),
                quat=torch.from_numpy(np.ascontiguousarray(quat[idx])).to(device),
                scale=torch.from_numpy(np.ascontiguousarray(scales)).to(device),
                opacity=torch.from_numpy(np.ascontiguousarray(opacity[idx])).to(device))


class GaussianEllipsoidScene(object):
    def __init__(self, ply_path=None, region_min=None, region_max=None, cell=None,
                 kappa=3.0, opacity_min=0.05, max_gaussians=None, cell_cap=4096,
                 n_iter=24, max_cells_per_axis=8, device="cuda", verbose=True):
        self.device = device
        self.kappa = float(kappa)
        self.n_iter = int(n_iter)
        self.cell_cap = int(cell_cap)
        self.cell = float(cell)
        self.region_min = np.asarray(region_min, dtype=np.float64)
        self.region_max = np.asarray(region_max, dtype=np.float64)
        self.e = gpu.ext()

        if ply_path is not None:
            data = load_ply_gaussians(ply_path, kappa=kappa, opacity_min=opacity_min,
                                      max_gaussians=max_gaussians, device=device)
            self.centers = data["centers"]
            self.scale = data["scale"]
            self.rot = torch.zeros(self.centers.shape[0], 9, dtype=torch.float32,
                                   device=device)
            self.e.quat_to_matrix(data["quat"], self.rot)
            self.opacity = data["opacity"]
            self._build_grid(max_cells_per_axis, verbose)
        else:
            self.centers = None

    # -- 静态网格 ----------------------------------------------------------
    def _build_grid(self, max_cells_per_axis, verbose):
        """把每个椭球的 AABB 写入局部区域的稠密网格（一次性）。"""
        c, m = self.centers, self.scale.shape[0]
        # 3σ AABB 半宽：沿世界轴 a 的投影 = kappa * sqrt(sum_k (s_k R[a][k])^2)
        r = self.rot.view(m, 3, 3)
        ext = torch.sqrt(((r ** 2) * (self.scale ** 2).unsqueeze(1)).sum(dim=2))  # (m,3)
        self.radius_max = ext.max(dim=1).values.contiguous()
        aabb_min = c - ext
        aabb_max = c + ext

        # 只保留与局部区域相交的椭球
        rmin = torch.from_numpy(self.region_min).float().to(self.device)
        rmax = torch.from_numpy(self.region_max).float().to(self.device)
        in_region = ((aabb_max >= rmin) & (aabb_min <= rmax)).all(dim=1)
        # 过大的背景椭球（AABB 超过 max_cells_per_axis 格）不参与碰撞，避免巨量复制
        cellv = torch.tensor([self.cell] * 3, dtype=torch.float32, device=self.device)
        too_big = ((aabb_max - aabb_min) > cellv * max_cells_per_axis).any(dim=1)
        keep = in_region & (~too_big)
        idx = torch.nonzero(keep).squeeze(1)
        self.n_collidable = int(idx.numel())
        if verbose:
            print("[gs] 场景椭球 %d，参与碰撞 %d（区域外 %d，过大背景 %d）"
                  % (m, self.n_collidable, int((~in_region).sum().item()),
                     int((in_region & too_big).sum().item())))
        self.centers = self.centers[idx].contiguous()
        self.scale = self.scale[idx].contiguous()
        self.rot = self.rot[idx].contiguous()
        self.radius_max = self.radius_max[idx].contiguous()
        aabb_min = aabb_min[idx].contiguous()
        aabb_max = aabb_max[idx].contiguous()

        dims = [int(np.ceil((self.region_max[a] - self.region_min[a]) / self.cell)) + 1
                for a in range(3)]
        n_cells = dims[0] * dims[1] * dims[2]
        gmin = list(self.region_min)
        counts = torch.zeros(n_cells, dtype=torch.int32, device=self.device)
        self.e.count_aabb_cells(aabb_min, aabb_max, gmin, self.cell, dims, counts)
        starts = gpu.exclusive_cumsum(counts).to(torch.int32)
        cursor = starts[:-1].clone()
        total = int(starts[-1].item())
        items = torch.zeros(total, dtype=torch.int32, device=self.device)
        self.e.emit_aabb_cells(aabb_min, aabb_max, gmin, self.cell, dims, cursor, items)
        self.grid = dict(gmin=gmin, cell=self.cell, dims=dims, starts=starts, items=items)
        self.n_cells = n_cells
        self.n_entries = total
        if verbose:
            print("[gs] 局部网格 %s × %d 格，写入条目 %d（平均 %.1f 个椭球/格）"
                  % (dims, n_cells, total, total / float(n_cells)))

    # -- 每子步的碰撞 ------------------------------------------------------
    def collide(self, pos, vel, radius, restitution, friction=0.1):
        """对当前所有小球做球-椭球碰撞（就地修改 ``pos`` / ``vel``）。"""
        if self.centers is None or self.centers.shape[0] == 0:
            return
        n = int(pos.shape[0])
        best = torch.zeros(n, dtype=torch.int64, device=self.device)
        g = self.grid
        self.e.ell_query(pos, radius, g["starts"], g["gmin"], g["cell"], g["dims"],
                         g["items"], 0, self.centers, self.rot, self.scale,
                         self.radius_max, self.n_iter, self.cell_cap, best)
        self.e.ell_response(pos, vel, radius, restitution, best, self.centers, self.rot,
                            self.scale, self.n_iter, float(friction))
        self.last_collided = int((best != 0).sum().item())
