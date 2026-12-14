"""性能基准：多级均匀网格宽相 vs O(n^2) 暴力法。

测量口径
--------
* 全部计时用 ``torch.cuda.Event``（GPU 侧事件），先 warmup 若干次再取中位数，
  避免把 CUDA 扩展首次 JIT 编译、显存分配器的冷启动算进结果。
* 一次"检测"= 宽相建格 + 窄相求交，与 :meth:`simulation.world.World.step_collide_only`
  的前半段完全一致；响应（冲量）不计入，因为它两种实现完全相同。
* 暴力法在 n 很大时物理上不可行（n=1e6 需要 5e11 次求交），因此设置时间预算：
  单次超过 ``--brute-budget`` 秒就不再实测，用 n<=1e4 的实测点做 ``t = a*n^2``
  最小二乘外推，并在 CSV 的 ``brute_measured`` 列标记为 0，图中的外推段用虚线。

输出
----
* ``docs/data/bench_spheres.csv``：n、暴力耗时、加速耗时、加速比、内存等；
* ``docs/figures/bench_time.png`` / ``bench_speedup.png``：log-log 曲线。

用法::

    python scripts/benchmark.py                       # 默认 1e3/1e4/1e5/1e6
    python scripts/benchmark.py --sizes 1000 10000 --repeat 5
    python scripts/benchmark.py --density 0.05 --radius-ratio 4
"""
from __future__ import division

import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collision import gpu  # noqa: E402
from simulation.world import World  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SIZES = (1000, 10000, 100000, 1000000)


def time_gpu(fn, repeat=5, warmup=2, sync=True):
    """跑 ``warmup`` 次热身，再用 cuda Event 计时 ``repeat`` 次，返回中位毫秒数。

    ``sync`` 只在首次计时前调一次：Event 本身已经保证 GPU 侧顺序，不必每次
    同步主机，否则会把驱动调度开销记到被测函数头上。
    """
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def measure_fast(world, repeat, warmup):
    """测一次完整碰撞检测（宽相 + 窄相）。"""
    def run():
        world.bp.build(world.pos, world.radius)
        world.bp.narrow_phase(world.pos, world.radius)
    ms = time_gpu(run, repeat=repeat, warmup=warmup)
    return ms, int(world.bp.num_pairs.item()), int(world.bp.num_contacts.item())


def measure_brute(world, repeat, warmup, budget):
    """测暴力法；超出时间预算则返回 ``None`` 表示放弃实测。

    预算用一次试探性调用的墙钟时间来估计：暴力法是纯 O(n^2) 的核，
    一次就够判断是否值得继续。
    """
    e = gpu.ext()
    n = world.n
    est_cap = max(1024, 8 * n)
    if 0.5 * n * n > 2e12:  # 单次核就要 2e12 次比较以上，直接外推
        return None
    t0 = time.time()
    count, _ = gpu.brute_force_contacts(world.pos, world.radius, cap=est_cap)
    torch.cuda.synchronize()
    probe = time.time() - t0
    if probe > budget:
        return None
    del count
    return time_gpu(lambda: gpu.brute_force_contacts(world.pos, world.radius,
                                                    cap=est_cap),
                    repeat=max(1, min(repeat, 3)), warmup=min(warmup, 1))


def fit_quadratic(points):
    """用最小二乘拟合 ``t = a * n^2``，返回系数 a（秒/个^2）。"""
    num = sum(t / (n * n) for n, t in points)
    return num / max(1, len(points))


def plot(rows, fig_dir):
    """画耗时与加速比曲线；缺 matplotlib 时静默跳过。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - 环境缺库时不影响主流程
        print("[bench] 跳过绘图：%s" % exc)
        return

    if not os.path.isdir(fig_dir):
        os.makedirs(fig_dir)
    ns = [r["n"] for r in rows]
    fast = [r["fast_ms"] for r in rows]
    brute = [r["brute_ms"] for r in rows]
    measured = [bool(r["brute_measured"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.loglog(ns, fast, "o-", label="GPU uniform grid (ours)")
    ax.loglog([n for n, m in zip(ns, measured) if m],
              [b for b, m in zip(brute, measured) if m], "s-", label="O(n^2) brute force")
    ax.loglog([n for n, m in zip(ns, measured) if not m],
              [b for b, m in zip(brute, measured) if not m], "s--",
              label="brute force (extrapolated)")
    ax.set_xlabel("number of spheres n")
    ax.set_ylabel("collision detection time [ms]")
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "bench_time.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.loglog(ns, [r["speedup"] for r in rows], "o-")
    ax.set_xlabel("number of spheres n")
    ax.set_ylabel("speedup vs brute force")
    ax.grid(True, which="both", ls=":", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "bench_speedup.png"), dpi=160)
    plt.close(fig)
    print("[bench] 图已写入 %s" % fig_dir)


def main():
    ap = argparse.ArgumentParser(description="GPU 碰撞检测基准")
    ap.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    ap.add_argument("--radius-ratio", type=float, default=4.0, help="半径最大/最小比")
    ap.add_argument("--density", type=float, default=0.05, help="体积占比 phi")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--brute-budget", type=float, default=60.0,
                    help="暴力法单次实测的墙钟预算（秒），超出则外推")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data"))
    ap.add_argument("--fig-dir", default=os.path.join(ROOT, "docs", "figures"))
    args = ap.parse_args()

    print("torch %s | cuda %s | %s" % (torch.__version__, torch.cuda.is_available(),
                                       torch.cuda.get_device_name(0)))
    gpu.ext()

    rows = []
    quad_fit = []
    for n in args.sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        world = World(n, radius_ratio=args.radius_ratio, phi=args.density,
                      extent=None, walls=True)
        base = torch.cuda.max_memory_allocated() / 2.0 ** 20

        fast_ms, npairs, ncont = measure_fast(world, args.repeat, args.warmup)
        brute_ms = measure_brute(world, args.repeat, args.warmup, args.brute_budget)

        if brute_ms is None:
            if not quad_fit:
                brute_ms = float("nan")
            else:
                brute_ms = 1000.0 * quad_fit[-1] * n * n
            measured = 0
        else:
            measured = 1
            quad_fit.append((n, brute_ms / 1000.0))

        peak = torch.cuda.max_memory_allocated() / 2.0 ** 20
        row = {
            "n": n,
            "fast_ms": fast_ms,
            "brute_ms": brute_ms,
            "speedup": (brute_ms / fast_ms) if fast_ms > 0 else float("nan"),
            "pairs": npairs,
            "contacts": ncont,
            "mem_mb": peak,
            "mem_scene_mb": base,
            "brute_measured": measured,
            "extent": world.extent,
        }
        rows.append(row)
        print("n=%-8d fast=%9.3f ms  brute=%12.3f ms  speedup=%8.1fx  "
              "pairs=%-10d contacts=%-8d mem=%.0f MB%s"
              % (n, fast_ms, brute_ms, row["speedup"], npairs, ncont, peak,
                 "" if measured else "  (外推)"))
        del world
        torch.cuda.empty_cache()

    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    csv_path = os.path.join(args.out, "bench_spheres.csv")
    keys = ["n", "fast_ms", "brute_ms", "speedup", "pairs", "contacts",
            "mem_mb", "mem_scene_mb", "brute_measured", "extent"]
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("%.4f" % r[k]) if isinstance(r[k], float) else r[k]
                         for k in keys})
    print("[bench] CSV 写入 %s" % csv_path)
    plot(rows, args.fig_dir)


if __name__ == "__main__":
    main()
