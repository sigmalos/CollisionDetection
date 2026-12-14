"""冒烟测试：编译扩展并验证宽相/窄相与暴力法的接触集合一致。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collision import gpu  # noqa: E402


def make_scene(n, ratio=1.0, seed=0, extent=32.0, phi=0.05, device="cuda"):
    """在立方体内随机撒球。

    半径服从 ``[rbar*2/(1+ratio), rmax]`` 的均匀分布，``rbar`` 由目标体积占比
    ``phi`` 反解，保证场景既非空也非全重叠。
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = extent ** 3
    rbar = (phi * 3.0 * v / (4.0 * 3.14159265 * n)) ** (1.0 / 3.0)
    rmin = 2.0 * rbar / (1.0 + ratio)
    rm = rmin * ratio
    radius = rmin + (rm - rmin) * torch.rand(n, generator=g)
    pos = torch.rand(n, 3, generator=g) * extent
    return pos.to(device), radius.to(device)


def contact_set(c_i, c_j, count):
    a = c_i[:count].cpu().numpy()
    b = c_j[:count].cpu().numpy()
    return set((int(min(x, y)), int(max(x, y))) for x, y in zip(a, b))


def run(n, ratio, seed=0):
    pos, radius = make_scene(n, ratio, seed)
    order, cls_sorted, ptr, n_cls = gpu.class_partition(radius)
    pos = pos[order].contiguous()
    radius = radius[order].contiguous()

    bp = gpu.SphereBroadPhase(radius.cpu(), ptr, device=pos.device,
                             contact_headroom=64)
    bp.build(pos, radius)
    bp.narrow_phase(pos, radius)
    ov = bp.read_overflow()
    cnt_bp = int(bp.num_contacts.item())
    set_bp = contact_set(bp.c_i, bp.c_j, cnt_bp)

    cnt_bf, (ci, cj, cn, cd) = gpu.brute_force_contacts(pos, radius)
    cnt_bf = int(cnt_bf.item())
    set_bf = contact_set(ci, cj, cnt_bf)

    ok = set_bp == set_bf
    print("n=%-7d ratio=%-5.1f classes=%d pairs=%-9d contacts=%-7d brute=%-7d overflow=%s %s"
          % (n, ratio, n_cls, int(bp.num_pairs.item()), cnt_bp, cnt_bf, ov,
             "OK" if ok else "MISMATCH"))
    if not ok:
        print("  missing:", list(set_bf - set_bp)[:5])
        print("  extra  :", list(set_bp - set_bf)[:5])
    return ok


if __name__ == "__main__":
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    gpu.ext()  # 触发编译
    all_ok = True
    for n, ratio in [(1, 1.0), (50, 1.0), (2000, 1.0), (2000, 8.0), (5000, 32.0),
                     (20000, 1.0), (20000, 16.0)]:
        all_ok &= run(n, ratio)
    print("ALL PASS" if all_ok else "FAILED")
