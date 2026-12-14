"""主程序：完全空白场景下的大规模小球刚体仿真，并离屏渲染成动画（mp4）。

"空白场景"指画面里只有小球本身：不加载任何重建场景（不读 ``point_cloud.ply`` /
``cameras.json``、不做球-椭球碰撞），唯一的"地形"是一个**不可见**的立方体边界
（地面 + 四面墙，保证小球留在视野内）。因此背景纯黑，整帧耗时只落在球-球碰撞与
渲染上，可以和 ``scripts/benchmark.py`` 的测量结论直接对照。

一个渲染帧 = ``--substeps`` 个物理子步：
    半隐式 Euler 积分 -> GPU 宽相（多层均匀网格前缀和）+ 窄相（球-球解析判别）
    -> Jacobi 冲量响应 -> Baumgarte 位置修正 -> 边界反弹

用法：
    CUDA_VISIBLE_DEVICES=0 python scripts/run_blank_sim.py \\
        --n 5000 --frames 240 --fps 30 --substeps 4 --out outputs/blank/n5000

输出：``<out>/anim.mp4``、``<out>/frame_mid.png``、``<out>/frame_last.png``，
以及 ``--csv`` 给出时的 ``<out>/stats.csv``（逐帧耗时与接触对数）。
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from render.colors import speed_colors                                 # noqa: E402
from render.offscreen import Renderer, write_video                     # noqa: E402
from simulation.world import World                                     # noqa: E402


def parse_args(argv=None):
    """解析命令行参数。所有物理/渲染量都从这里来，脚本内不写死场景参数。"""
    ap = argparse.ArgumentParser(description="空白场景大规模小球碰撞仿真 -> 动画")
    # -- 场景规模 --
    ap.add_argument("--n", type=int, default=5000, help="小球数量")
    ap.add_argument("--ratio", type=float, default=4.0,
                    help="最大半径 / 最小半径，用于制造半径差异")
    ap.add_argument("--phi", type=float, default=0.05,
                    help="小球总体积占立方体体积的比例（决定平均半径）")
    ap.add_argument("--extent", type=float, default=0.0,
                    help="可见立方体边长；<=0 时按 12*n^(1/3) 自动推导")
    # -- 物理参数 --
    ap.add_argument("--gravity", type=float, default=-9.8,
                    help="重力加速度的 y 分量；给 0 即为真空漂浮（零重力）")
    ap.add_argument("--restitution", type=float, nargs=2, default=(0.35, 0.85),
                    metavar=("EMIN", "EMAX"), help="恢复系数区间（逐球随机采样）")
    ap.add_argument("--damping", type=float, default=0.9995, help="每子步速度衰减")
    ap.add_argument("--friction", type=float, default=0.02, help="切向摩擦系数")
    ap.add_argument("--substeps", type=int, default=4, help="每渲染帧的物理子步数")
    ap.add_argument("--no-walls", action="store_true",
                    help="去掉四面墙与地面（球会飞出视野，仅用于观察自由运动）")
    # -- 输出与时间轴 --
    ap.add_argument("--frames", type=int, default=240, help="渲染帧数")
    ap.add_argument("--fps", type=int, default=30, help="输出视频帧率，也决定物理步长")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/blank/sim")
    ap.add_argument("--csv", action="store_true", help="额外写出逐帧 stats.csv")
    # -- 相机（都是 extent 的倍数，随场景规模自动缩放）--
    ap.add_argument("--eye", type=float, nargs=3, default=(1.25, 0.55, 1.25),
                    metavar=("X", "Y", "Z"), help="相机位置（extent 的倍数）")
    ap.add_argument("--target", type=float, nargs=3, default=(0.0, -0.1, 0.0),
                    metavar=("X", "Y", "Z"), help="注视点（extent 的倍数）")
    ap.add_argument("--fov", type=float, default=40.0, help="竖直视场角（度）")
    # -- 画面风格 --
    ap.add_argument("--bg", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("R", "G", "B"), help="背景色，默认纯黑（空白场景）")
    ap.add_argument("--grid", type=float, default=0.0,
                    help="地面参考网格的格子边长；0 表示不画地面（纯真空观感）")
    ap.add_argument("--fog", type=float, default=0.25,
                    help="雾密度系数，实际密度 = fog/extent；0 关闭（用于压暗远景）")
    ap.add_argument("--log-every", type=int, default=30, help="每多少帧打一行进度")
    return ap.parse_args(argv)


def build_world(args):
    """按命令行参数构造小球世界（含半径分层重排与宽相对象）。"""
    extent = args.extent if args.extent > 0 else None
    w = World(args.n, radius_ratio=args.ratio, seed=args.seed, extent=extent,
              phi=args.phi, gravity=(0.0, args.gravity, 0.0),
              restitution=(args.restitution[0], args.restitution[1]),
              damping=args.damping, friction=args.friction,
              walls=not args.no_walls)
    return w


def main(argv=None):
    args = parse_args(argv)
    if args.n <= 0 or args.frames <= 0 or args.substeps <= 0:
        sys.stderr.write("[blank] --n / --frames / --substeps 必须为正数\n")
        return 2
    if args.n > 2000000:
        sys.stderr.write("[blank] --n 过大（>2e6），请改用 scripts/benchmark.py\n")
        return 2

    torch.manual_seed(args.seed)
    w = build_world(args)
    ext = w.extent
    floor_y = -0.5 * ext
    dt = (1.0 / float(args.fps)) / float(args.substeps)
    fog = (args.fog / ext) if args.fog > 0 else 0.0

    # 空白场景：没有任何背景纹理 / 深度贴图，只有纯色清屏 + 小球
    r = Renderer(args.width, args.height, background=tuple(args.bg))
    r.set_camera(eye=tuple(c * ext for c in args.eye),
                 target=tuple(c * ext for c in args.target),
                 fov=args.fov, znear=0.05 * ext, zfar=12.0 * ext)

    print("[blank] 空白场景：球数 %d  立方体边长 %.2f  半径 %.4f~%.4f  "
          "重力 g_y=%.2f  恢复系数 %.2f~%.2f"
          % (args.n, ext, float(w.radius.min()), float(w.radius.max()),
             args.gravity, args.restitution[0], args.restitution[1]))
    print("[blank] 场景中无任何椭球/3DGS 模型，仅 球-球 碰撞 + %s"
          % ("不可见立方体边界" if w.walls else "无边界（球会飞出）"))

    # 预热：首次内核调用要做 JIT 装载、EGL/GL 首帧有驱动初始化开销，
    # 计入统计会让第一帧慢一个数量级，故先跑一次纯查询与一帧渲染但不计时。
    w.bp.build(w.pos, w.radius)
    w.bp.narrow_phase(w.pos, w.radius)
    r.render(w.positions(), w.radii(), speed_colors(w.vel.detach().cpu().numpy()),
             floor_y=(floor_y if args.grid > 0 else None), floor_size=1.2 * ext,
             grid=args.grid, fog_density=fog)
    torch.cuda.synchronize()

    frames = []
    rows = []
    t_phys = 0.0
    t_render = 0.0
    t_start = time.perf_counter()
    for f in range(args.frames):
        t0 = time.perf_counter()
        w.advance(substeps=args.substeps, dt=dt)
        torch.cuda.synchronize()          # 物理全在显存上跑，必须同步才能得到真实耗时
        t1 = time.perf_counter()
        i0 = w.diagnostic()
        img = r.render(w.positions(), w.radii(),
                       speed_colors(w.vel.detach().cpu().numpy()),
                       floor_y=(floor_y if args.grid > 0 else None),
                       floor_size=1.2 * ext, grid=args.grid, fog_density=fog)
        t2 = time.perf_counter()
        frames.append(img)
        t_phys += t1 - t0
        t_render += t2 - t1
        rows.append((f, i0["contacts"], 1e3 * (t1 - t0), 1e3 * (t2 - t1),
                     i0["speed_mean"], i0["max_penetration"]))
        if f % max(1, args.log_every) == 0 or f == args.frames - 1:
            done = f + 1
            elapsed = time.perf_counter() - t_start
            eta = elapsed / done * (args.frames - done)
            print("[blank] frame %3d/%d  接触对 %-6d  物理 %.2f ms  渲染 %.2f ms  "
                  "剩余 %.0f s" % (f, args.frames, i0["contacts"],
                                   1e3 * (t1 - t0), 1e3 * (t2 - t1), eta))

    os.makedirs(args.out, exist_ok=True)
    video = os.path.join(args.out, "anim.mp4")
    write_video(video, frames, fps=args.fps)
    import imageio
    imageio.imwrite(os.path.join(args.out, "frame_mid.png"),
                    frames[len(frames) // 2])
    imageio.imwrite(os.path.join(args.out, "frame_last.png"), frames[-1])
    if args.csv:
        path = os.path.join(args.out, "stats.csv")
        with open(path, "w", newline="") as fp:
            wr = csv.writer(fp)
            wr.writerow(["frame", "contacts", "physics_ms", "render_ms",
                         "speed_mean", "max_penetration"])
            for row in rows:
                wr.writerow(["%d" % row[0], "%d" % row[1], "%.3f" % row[2],
                             "%.3f" % row[3], "%.4f" % row[4], "%.5f" % row[5]])
        print("[blank] 写出 %s" % path)

    last = rows[-1]
    per_frame = 1e3 * (t_phys + t_render) / max(1, args.frames)
    print("[blank] 共 %d 帧：物理 %.2f ms/帧 + 渲染 %.2f ms/帧 = %.2f ms/帧（%.1f FPS）"
          % (args.frames, 1e3 * t_phys / args.frames, 1e3 * t_render / args.frames,
             per_frame, 1e3 / max(per_frame, 1e-6)))
    print("[blank] 末帧接触对 %d，速度均值 %.3f m/s，最大穿透 %.5f，峰值显存 %.1f MB"
          % (last[1], last[4], last[5],
             torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)))
    print("[blank] 写出 %s" % video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
