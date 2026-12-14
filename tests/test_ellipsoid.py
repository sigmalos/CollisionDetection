"""球-椭球窄相的正确性：与解析解/数值解对照。

构造一个已知椭球（半轴 2,1,0.5、无旋转），验证
  1) 点在椭球外的最近点距离与解析解一致（沿主轴方向）；
  2) 响应把小球的穿透推开到恰好相切，并把法向速度按恢复系数反弹。
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gs_scene.gaussians import GaussianEllipsoidScene  # noqa: E402


def make_scene(semi_axes=(2.0, 1.0, 0.5), cell=0.5, region=6.0):
    sc = GaussianEllipsoidScene(ply_path=None, region_min=[-region] * 3,
                                region_max=[region] * 3, cell=cell, kappa=1.0,
                                verbose=False)
    sc.centers = torch.zeros(1, 3, dtype=torch.float32, device="cuda")
    sc.scale = torch.tensor([semi_axes], dtype=torch.float32, device="cuda")
    sc.rot = torch.eye(3, dtype=torch.float32, device="cuda").reshape(1, 9)
    sc._build_grid(8, verbose=True)
    return sc


def run_case(sc, p, r, v, expect_dist):
    pos = torch.tensor([p], dtype=torch.float32, device="cuda")
    vel = torch.tensor([v], dtype=torch.float32, device="cuda")
    rad = torch.tensor([r], dtype=torch.float32, device="cuda")
    rest = torch.tensor([0.8], dtype=torch.float32, device="cuda")
    sc.collide(pos, vel, rad, rest, friction=0.0)
    py = pos[0].cpu().numpy()
    vy = vel[0].cpu().numpy()
    # 碰撞后球心到椭球的距离应等于半径（相切）
    q = py / np.array([2.0, 1.0, 0.5])
    inside = np.linalg.norm(q) < 1.0
    sign = -1.0 if inside else 1.0
    # 沿主轴外推最近点（本用例的探测点都在主轴方向上）
    axis = int(np.argmax(np.abs(py)))
    nearest = [0.0, 0.0, 0.0]
    nearest[axis] = np.sign(py[axis]) * [2.0, 1.0, 0.5][axis]
    dist = np.linalg.norm(py - np.array(nearest))
    print("  碰撞前 %s -> 碰撞后 %s vel %s | 到椭球面距离 %.4f (半径 %.2f)"
          % (np.round(p, 3), np.round(py, 3), np.round(vy, 3), sign * dist, r))
    return abs(dist - r) < 0.02, vy


def main():
    sc = make_scene()
    ok = True
    print("[case1] 沿 +x 轴靠近")
    good, vy = run_case(sc, (2.4, 0, 0), 0.5, (-1.0, 0, 0), expect_dist=0.4)
    ok &= good and vy[0] > 0  # 被弹回 +x 方向
    print("[case2] 已穿入（球心在椭球内）")
    good, vy = run_case(sc, (0.2, 0, 0), 0.3, (0.0, 0, 0), expect_dist=None)
    ok &= good
    print("[case3] 远处不应发生碰撞")
    pos = torch.tensor([[5.0, 5.0, 5.0]], dtype=torch.float32, device="cuda")
    vel = torch.tensor([[0.3, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    rad = torch.tensor([0.2], dtype=torch.float32, device="cuda")
    rest = torch.tensor([0.8], dtype=torch.float32, device="cuda")
    p0 = pos.clone()
    sc.collide(pos, vel, rad, rest)
    same = bool(torch.allclose(pos, p0))
    print("  位置是否保持不变:", same)
    ok &= same
    print("PASS" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
