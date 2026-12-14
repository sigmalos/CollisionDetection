# CollisionDetection

清华大学软件学院《计算机动画》大作业：**基于 GPU 的大规模碰撞检测**。

核心是一套三层结构的 GPU 算法：多层级均匀网格宽相 + 解析窄相 + Jacobi 冲量响应，
用 CUDA 内核实现（`torch.utils.cpp_extension` JIT 编译），并在其上实现了一个
小球刚体世界与 EGL 离屏渲染的动画输出。规模覆盖 $10^3$--$10^6$ 个球体，
$n=10^6$ 时单帧检测 7.48 ms，相对 GPU 暴力法 $O(n^2)$ 加速 196 倍。

演示（结题版）运行在**完全空白的场景**里：背景纯黑，场景中没有任何模型，
小球之间互相碰撞并与一个不可见的立方体边界（地板、天花板与四面侧墙）碰撞，
逐帧渲染成 mp4。球与 3DGS 椭球（加分项）的检测能力仍保留在 `gs_scene/`，
由 `tests/test_ellipsoid.py` 定向验证，但不在演示链路上。

## 目录结构

```
collision/           宽相/窄相/响应的 CUDA 内核与 Python 调度层
  cuda/              collision_kernels.cu（全部 GPU 内核，936 行）
  gpu.py             JIT 编译、分层重排、缓冲区管理、kernel 调度
simulation/world.py  球-球刚体世界：场景生成、积分、碰撞与能量诊断
gs_scene/            3DGS 椭球提取与球-椭球碰撞、3DGS 背景渲染（加分项，演示不调用）
render/              EGL 离屏渲染器（impostor 球体 + 精确深度）、速度调色板、写 mp4
scripts/             run_blank_sim.py（演示主程序）、benchmark.py、render_preview.py
tests/               暴力法对拍（golden reference）与球-椭球定向测试
docs/                algorithm_design.md、midterm.pdf、finalterm.pdf、性能图为 CSV
outputs/             生成的动画/关键帧/CSV（已被 .gitignore 忽略）
configs/             预留的参数目录（当前参数全部走 CLI，见各脚本 --help）
```

## 环境

已配置好的 conda 环境（Python 3.7.13、PyTorch 1.12.1+cu116、nvcc 11.6、EGL）：

```bash
source /home/liyanjia/bin/miniconda3/etc/profile.d/conda.sh
conda activate gaussian_splatting
export PATH=$CONDA_PREFIX/bin:$PATH   # 让 ninja / nvcc 可见
export CUDA_VISIBLE_DEVICES=0         # 本机 8 卡，显式只用一张
```

首次运行会 JIT 编译 CUDA 内核（约 60 s），产物缓存在 `~/.cache/torch_extensions`，
之后导入约 0.3 s。渲染走 EGL 离屏上下文，**不需要 X server**，也不依赖
`glfw`/`pygame`/`glut` 等开窗库。

## 快速开始

```bash
# 1) 正确性与性能
python tests/smoke_broadphase.py     # 宽相/窄相 vs CPU 暴力法，7 组配置
python tests/test_world.py           # 整世界 240 帧对拍（接触集合完全一致）
python tests/test_ellipsoid.py       # 球-椭球解析解定向测试
python scripts/benchmark.py --sizes 1000 10000 100000 1000000 --repeat 5 --warmup 2 \
    --out docs/data --fig-dir docs/figures

# 2) 结题演示：空白场景 + 5000 小球，240 帧 1280x720 视频
python scripts/run_blank_sim.py --n 5000 --frames 240 --width 1280 --height 720 \
    --bg 0 0 0 --csv --out outputs/blank/n5000

# 3) 冒烟预览（10 秒内确认内核与 EGL 链路可用）
python scripts/render_preview.py --n 3000 --frames 60 --out outputs/preview
```

`run_blank_sim.py` 的主要参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--n` | 5000 | 小球数量（上限 2e6，更大规模用 `benchmark.py`） |
| `--ratio` | 4.0 | 半径比 $r_{\max}/r_{\min}$，半径在 $[r_{\min}, r_{\max}]$ 上均匀分布 |
| `--phi` | 0.05 | 体积占比，决定立方体边长 $12n^{1/3}$ 与半径量级 |
| `--gravity` | -9.8 | 重力 $g_y$；`0` 表示无重力真空漂浮 |
| `--restitution` | 0.35 0.85 | 每个球的恢复系数采样区间 |
| `--substeps` | 4 | 每个渲染帧的物理子步数（步长 $=1/(\text{fps}\cdot\text{substeps})$） |
| `--no-walls` | 关 | 关掉盒边界（六个面），球自由飞出 |
| `--bg` | 0 0 0 | 背景色（默认纯黑） |
| `--grid` | 0 | 大于 0 时画参考地面网格，否则不画 |
| `--csv` | 关 | 额外写逐帧 `stats.csv` |

## 性能（RTX 3090，单帧检测耗时）

| $n$ | 网格 / ms | 暴力 / ms | 加速比 | 峰值显存 / MB |
| --- | --- | --- | --- | --- |
| $10^3$ | 0.7052 | 0.0543 | 0.08x | 1.6 |
| $10^4$ | 0.8423 | 0.2079 | 0.25x | 14.3 |
| $10^5$ | 0.9323 | 12.5635 | 13.5x | 140.7 |
| $10^6$ | 7.4818 | 1468.27 | 196x | 1390.6 |

演示端到端（1280x720、4 子步/帧、含离屏渲染与回读）：$n=5000$ 时
物理 3.28 ms/帧 + 渲染 8.81 ms/帧 = 12.09 ms/帧（82.7 FPS）。
细节与分析见 `docs/finalterm.pdf`。

## 文档

- `docs/algorithm_design.md`：算法设计（含第 12 节“实现与设计的差异”）
- `docs/midterm.pdf`：中期报告（第 9 周）
- `docs/finalterm.pdf`：结题报告（第 18 周，含全部实测数据与复现步骤）

编译文档：`cd docs && xelatex -interaction=nonstopmode -halt-on-error finalterm.tex`。
