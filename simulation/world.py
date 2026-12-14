"""小球刚体世界：场景生成、时间推进与基于 GPU 碰撞检测的响应。

流水线与 docs/algorithm_design.md §2 一致：
``积分 -> 宽相 -> 窄相 -> Jacobi 冲量响应 -> Baumgarte 位置修正 -> 边界``，
全部常驻显存；每帧只回读少量标量（各层包围盒、候选对数量）。
"""
from __future__ import division

import math

import torch

from collision import gpu


def _default_extent(n):
    """按球数推导合理的立方体边长（保持体积占比稳定在 ~5%）。"""
    return 12.0 * max(1.0, n) ** (1.0 / 3.0)


class World(object):
    def __init__(self, n, radius_ratio=4.0, seed=0, extent=None, phi=0.05,
                 gravity=(0.0, -9.8, 0.0), restitution=(0.45, 0.85), damping=0.9995,
                 friction=0.02, device="cuda", walls=True, verbose=False):
        self.n = int(n)
        self.device = device
        self.verbose = verbose
        self.gravity = gravity
        self.damping = damping
        self.friction = friction
        self.walls = walls
        self.extent = float(extent) if extent is not None else _default_extent(n)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        v = self.extent ** 3
        rbar = (phi * 3.0 * v / (4.0 * math.pi * self.n)) ** (1.0 / 3.0)
        rmin = 2.0 * rbar / (1.0 + radius_ratio)
        radius = rmin * (1.0 + (radius_ratio - 1.0) * torch.rand(self.n, generator=gen))
        # 均匀撒在立方体内，初速度随机
        pos = (torch.rand(self.n, 3, generator=gen) - 0.5) * self.extent
        # 初速度量级取自由落体终速的一小部分，避免开局即高频碰撞；
        # 零重力（真空漂浮）时没有自由落体参考速度，退化为"穿过场景耗时约几秒"的量级
        g_y = abs(float(self.gravity[1]))
        if g_y > 0.0:
            v_scale = 0.25 * math.sqrt(2.0 * g_y * self.extent)
        else:
            v_scale = 0.25 * self.extent
        vel = (torch.rand(self.n, 3, generator=gen) - 0.5) * 2.0 * v_scale
        self.rest = restitution[0] + (restitution[1] - restitution[0]) * torch.rand(
            self.n, generator=gen)
        # 质量按体积计（同一密度），球体为刚体、无自身形变
        mass = radius ** 3

        # 按半径分层重排，使各层成员在数组中连续（宽相依赖该约定）
        order, _, ptr, n_cls = gpu.class_partition(radius)
        keep = torch.ones(self.n, dtype=torch.bool)
        # 保证排序后的顺序在每次索引时保持一致：直接重排原数组
        self.perm = order
        radius = radius[order]
        pos = pos[order]
        vel = vel[order]
        mass = mass[order]
        self.rest = self.rest[order]
        del keep

        self.radius = radius.to(device).float().contiguous()
        self.pos = pos.to(device).float().contiguous()
        self.vel = vel.to(device).float().contiguous()
        self.mass = mass.to(device).float().contiguous()
        self.inv_mass = (1.0 / self.mass).contiguous()
        self.rest = self.rest.to(device).float().contiguous()
        self.n_cls = n_cls
        self.class_ptr = ptr

        self.bp = gpu.SphereBroadPhase(self.radius.cpu(), ptr, device=device,
                                       verbose=verbose)
        self.dv = torch.zeros(self.n, 3, dtype=torch.float32, device=device)
        self.dp = torch.zeros(self.n, 3, dtype=torch.float32, device=device)
        self.timings = {}
        self.frame = 0

    # -- 单步 --------------------------------------------------------------
    def step_collide_only(self, iters=3, alpha=0.25, slop=1e-4,
                          restitution_threshold=0.25):
        """只求解球-球碰撞（宽相 + 窄相 + Jacobi 冲量 + 位置修正）。

        独立出来是为了让"外部障碍物场景"（例如 3DGS 椭球、地面、墙壁）复用同一套
        球-球求解器：调用方自己负责积分与场景碰撞，这里只做球与球之间的求解。
        """
        e = gpu.ext()
        self.bp.build(self.pos, self.radius)
        self.bp.narrow_phase(self.pos, self.radius)
        num = self.bp.num_contacts
        for _ in range(iters):
            self.dv.zero_()
            e.accumulate_impulse(self.bp.c_i, self.bp.c_j, self.bp.c_n, self.bp.c_depth,
                                 num, self.vel, self.inv_mass, self.rest, self.dv,
                                 restitution_threshold)
            self.vel += self.dv
        self.dp.zero_()
        e.accumulate_positional(self.bp.c_i, self.bp.c_j, self.bp.c_n, self.bp.c_depth,
                                num, self.inv_mass, self.dp, alpha, slop)
        self.pos += self.dp
        return num

    def step(self, dt=1.0 / 240.0, iters=3, alpha=0.25, slop=1e-4,
             restitution_threshold=0.25):
        e = gpu.ext()
        e.integrate(self.pos, self.vel, list(self.gravity), dt, self.damping)
        num = self.step_collide_only(iters=iters, alpha=alpha, slop=slop,
                                     restitution_threshold=restitution_threshold)
        if self.walls:
            e.floor_collide(self.pos, self.vel, self.radius, self.rest,
                            -0.5 * self.extent, 0.5 * self.extent,
                            [-0.5 * self.extent, 0.5 * self.extent],
                            [-0.5 * self.extent, 0.5 * self.extent])
        self.frame += 1
        return num

    def advance(self, substeps=4, dt=None, **kw):
        """推进一个渲染帧（默认 4 个子步）。"""
        if dt is None:
            dt = (1.0 / 60.0) / substeps
        num = None
        for _ in range(substeps):
            num = self.step(dt=dt, **kw)
        return num

    # -- 监控 --------------------------------------------------------------
    def diagnostic(self):
        """返回若干物理量（会同步），用于正确性检查与报告。"""
        speed = self.vel.norm(dim=1)
        overlap = 0.0
        cnt = int(self.bp.num_contacts.item())
        if cnt > 0:
            overlap = float(self.bp.c_depth[:cnt].max().item())
        return dict(frame=self.frame, speed_mean=float(speed.mean().item()),
                    speed_max=float(speed.max().item()), contacts=cnt,
                    max_penetration=overlap)

    def kinetic_energy(self):
        return float((0.5 * self.mass * (self.vel ** 2).sum(dim=1)).sum().item())

    def total_energy(self):
        """动能 + 重力势能（用于检查数值稳定性：应单调不增）。"""
        ke = (0.5 * self.mass * (self.vel ** 2).sum(dim=1)).sum()
        # 势能参考面取盒底，保证总能量非负、可直接观察衰减
        h = self.pos[:, 1] + 0.5 * self.extent
        pe = (self.mass * abs(self.gravity[1]) * h).sum()
        return float((ke + pe).item())

    def positions(self):
        return self.pos.detach().cpu().numpy()

    def radii(self):
        return self.radius.detach().cpu().numpy()


def random_scene(n=2048, **kw):
    return World(n, **kw)
