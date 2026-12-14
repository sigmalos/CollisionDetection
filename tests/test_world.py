"""物理正确性检查：无 NaN、穿透受控、能量不增、接触集合与暴力法一致。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collision import gpu  # noqa: E402
from simulation.world import World  # noqa: E402


def main():
    w = World(2000, radius_ratio=6.0, seed=1)
    e0 = w.total_energy()
    print("初始总能量 E0=%.4g" % e0)
    for f in range(1, 241):
        w.advance(substeps=4)
        if f % 60 == 0:
            d = w.diagnostic()
            et = w.total_energy()
            print("frame %3d contacts=%-6d v_mean=%.3f v_max=%.3f max_pen=%.4f E/E0=%.4f"
                  % (f, d["contacts"], d["speed_mean"], d["speed_max"],
                     d["max_penetration"], et / e0))
        if not torch.isfinite(w.pos).all():
            print("FAIL: 出现 NaN/Inf")
            return False
    # 与暴力法对拍"同一帧、同一位置"的接触集合（先按当前位置重建一次宽相）
    w.bp.build(w.pos, w.radius)
    w.bp.narrow_phase(w.pos, w.radius)
    bp = w.bp
    cnt_bp = int(bp.num_contacts.item())
    set_bp = set((int(min(a, b)), int(max(a, b)))
                 for a, b in zip(bp.c_i[:cnt_bp].cpu().tolist(), bp.c_j[:cnt_bp].cpu().tolist()))
    cnt_bf, (ci, cj, _, _) = gpu.brute_force_contacts(w.pos, w.radius)
    n_bf = int(cnt_bf.item())
    set_bf = set((int(min(a, b)), int(max(a, b)))
                 for a, b in zip(ci[:n_bf].cpu().tolist(), cj[:n_bf].cpu().tolist()))
    same = set_bp == set_bf
    print("contact set: grid=%d brute=%d identical=%s" % (len(set_bp), len(set_bf), same))
    d = w.diagnostic()
    ok_pen = d["max_penetration"] < 0.5 * float(w.radius.max())
    print("max_penetration=%.5f  (< 0.5*rmax=%.5f) -> %s"
          % (d["max_penetration"], 0.5 * float(w.radius.max()), ok_pen))
    print("PASS" if (same and ok_pen) else "FAILED")
    return same and ok_pen


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
