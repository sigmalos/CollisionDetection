"""最小可运行示例：渲染几十帧小球，输出 PNG / mp4，用于冒烟检查与快速看图。

真正的演示主程序是 ``scripts/run_blank_sim.py``（带盒约束、逐帧计时、CSV 统计）；
本脚本刻意保持最短，便于在改动底层内核后 10 秒内确认"还能出图"。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from render.colors import speed_colors  # noqa: E402,F401  （对外保留原名）
from render.offscreen import Renderer, write_video  # noqa: E402
from simulation.world import World  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--out", default="outputs/preview")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    w = World(args.n, radius_ratio=args.ratio, seed=args.seed)
    r = Renderer(args.width, args.height)
    r.set_camera(eye=(1.25 * w.extent, 0.55 * w.extent, 1.25 * w.extent),
                 target=(0.0, -0.1 * w.extent, 0.0), fov=40.0,
                 znear=0.1 * w.extent, zfar=12.0 * w.extent)
    os.makedirs(args.out, exist_ok=True)
    frames = []
    for f in range(args.frames):
        w.advance(substeps=args.substeps)
        col = speed_colors(w.vel.detach().cpu().numpy())
        img = r.render(w.positions(), w.radii(), col, floor_y=-0.5 * w.extent,
                       floor_size=1.2 * w.extent, grid=w.extent / 16.0,
                       fog_density=0.25 / w.extent)
        frames.append(img)
        if f % 20 == 0:
            print("frame %d/%d contacts=%d" % (f, args.frames,
                                               int(w.bp.num_contacts.item())))
    write_video(os.path.join(args.out, "preview.mp4"), frames, fps=30)
    import imageio
    imageio.imwrite(os.path.join(args.out, "frame_last.png"), frames[-1])
    imageio.imwrite(os.path.join(args.out, "frame_mid.png"), frames[len(frames) // 2])
    print("写出 %s/preview.mp4" % args.out)


if __name__ == "__main__":
    main()
