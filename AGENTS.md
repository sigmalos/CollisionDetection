# AGENTS.md

本文件是给 AI 编码代理（以及人类协作者）的项目工作指南。开始任何任务前请先通读本文件；
任务原始要求见 `task.md`，不要在未确认的情况下偏离其验收点。

---

## 1. 项目目标

清华大学软件学院《计算机动画》大作业：**基于 GPU 的大规模碰撞检测算法**，需要交付：

1. 一种 GPU 加速的碰撞检测算法（宽相 broad phase + 窄相 narrow phase）。
2. 算法性能测试与分析（对比 O(n²) 暴力法，给出加速比与 scaling 曲线）。
3. 应用演示：固定场景 + 大量刚体小球（不同半径 / 质量 / 初速度 / 弹性系数），
   用碰撞检测驱动运动仿真并输出一段动画（mp4）。
4. 可选加分项：用 3D Gaussian Splatting 场景（视作若干椭球）与小球做碰撞检测 + 仿真 + 动画。

评分侧重：正确性、性能、代码质量（注释 / 风格统一 / 可移植性）以及两份文档（第 9 周中期、第 18 周结题）。

**因此每个模块都应同时满足：可单独运行、有命令行参数、有注释、可被测试脚本调用。**

---

## 2. 运行环境（已在本机配置好，勿重复安装）

| 项目 | 值 |
| --- | --- |
| conda 环境 | `gaussian_splatting`（`/home/liyanjia/bin/miniconda3/envs/gaussian_splatting`） |
| 激活方式 | `source /home/liyanjia/bin/miniconda3/etc/profile.d/conda.sh && conda activate gaussian_splatting` |
| Python | **3.7.13**（语言特性上限以此为界，见 §6） |
| PyTorch | 1.12.1 + cu116，`torch.cuda.is_available() == True` |
| CUDA toolkit | 11.6（`nvcc` 在环境内 `.../envs/gaussian_splatting/bin/nvcc`，可直接编译扩展） |
| 编译器 / 构建 | gcc 12.3.0，cmake 4.4.4，pip 可联网 |
| GPU | 8 × RTX 3090 24GB（驱动 580.173.02 / CUDA 13 runtime 向下兼容） |
| 显示 | **无 X11（`DISPLAY` 为空）**，必须离屏渲染 |
| 已装关键包 | `diff_gaussian_rasterization`、`simple_knn`、`plyfile`、`opencv-python`、`tqdm`、`PyOpenGL==3.1.6`、`imageio==2.31.2`、`imageio-ffmpeg==0.5.1` |

### 2.1 3D Gaussian Splatting 仓库与数据

- 3DGS 代码仓库：`~/gaussian-splatting`（上游 graphdeco-inria/gaussian-splatting，**只读参考，不要在原地改动**）。
  以只读方式复用其 `scene/`、`gaussian_renderer/`、`utils/` 等模块（需要时通过
  `sys.path.insert(0, os.path.expanduser("~/gaussian-splatting"))` 或复制到本仓库 `third_party/`）。
- 预训练场景（13 个，约 16G）：`~/models/GS_Models/{bicycle,bonsai,counter,drjohnson,flowers,garden,kitchen,playroom,room,stump,train,treehill,truck}/point_cloud/iteration_30000/point_cloud.ply`
  以及同名目录下的 `cameras.json`、`cfg_args`。大文件**不要复制进本仓库，不要 git add**。

### 2.2 扩展依赖（**已安装完成，无需重复安装**）

```bash
conda activate gaussian_splatting
# 已安装：PyOpenGL 3.1.6（3.1.7+ 要求 Python>=3.8，本环境是 3.7）
#         imageio 2.31.2 + imageio-ffmpeg 0.5.1（系统无 ffmpeg，用自带二进制编码视频）
```

环境里**没有** `numba` / `cupy`，不要依赖它们。CUDA/C++ 扩展优先用
`torch.utils.cpp_extension.load()`（JIT，自动找 nvcc）或在项目内写 `setup.py` 后 `pip install -e .`。

### 2.3 离屏渲染（本机已验证可行）

- 采用 **EGL + FBO**：`eglGetDisplay(EGL_DEFAULT_DISPLAY)` 可获得 NVIDIA EGL 1.5 / OpenGL 4.3 Core
  （RTX 3090），无需 X server、无需 `Xvfb`、无需 `glfw` 开窗。
- 走 PyOpenGL 时设置 `PYOPENGL_PLATFORM=egl`，用 `OpenGL.EGL` 建 context、`OpenGL.GL` 建 FBO；
  该链路（EGL context → RGBA8/DEPTH24 RBO → `glReadPixels` → `imageio.mimsave` 写 mp4）
  已在 Python 3.7 + PyOpenGL 3.1.6 下实测通过。
- 渲染流程约定：EGL 初始化 → 建 `EGLContext`（Core 4.3）→ 建 FBO + 颜色/深度 RBO →
  `glReadPixels` 取回 `uint8` 图像 → 本地/`~/models` 之外的临时目录存帧 → `imageio-ffmpeg` 合成 mp4。
- **禁止**在代码路径里依赖 `pygame`/`glfw`/`glut` 开窗口，否则在无显示环境会直接崩溃。
  需要交互预览时做成可选分支（`--display`），默认关闭。

---

## 3. 目录结构（新建文件请遵循此划分）

```
CollisionDetection/
├── AGENTS.md, README.md, task.md
├── collision/            # 核心算法（纯 CUDA/torch 扩展 + Python 包装）
│   ├── broad_phase/      # 空间哈希 / 均匀网格前缀和计数与配对
│   ├── narrow_phase/     # 球-球解析解；球-椭球（3DGS）检测
│   └── cuda/             # .cu/.cpp 源文件与构建脚本
├── simulation/           # 刚体运动积分、碰撞响应（恢复系数、位置修正）
├── gs_scene/             # 3DGS 场景加载、椭球提取/索引、与小球耦合
├── render/               # OpenGL/EGL 离屏渲染器、合成与写视频
├── scripts/              # 可运行入口：simulate.py / benchmark.py / render_animation.py
├── configs/              # yaml/json 参数（球数、时间步、场景、输出路径）
├── tests/                # 正确性测试（暴力法对拍）
├── docs/                 # 中期文档、结题文档与性能图
└── outputs/              # 运行动画与基准数据（生成物，需加入 .gitignore，不要提交）
```

**正确性基准**：任何加速实现都必须能在小规模（n ≤ 2000）下与 CPU/torch 的 O(n²) 暴力法
逐帧对拍（`tests/` 里保留该暴力实现作为 golden reference）。

---

## 4. 算法约定

**已定方案见 `docs/algorithm_design.md`（多层均匀网格宽相 + 解析窄相 + Jacobi 响应 + 静态 LBVH 处理 3DGS 椭球），
实现前先读该文档，偏离方案需在文档中记录原因。**

- **宽相**：GPU 均匀网格/空间哈希。典型三趟：① 原子计数 `cell_count`；② 前缀和求 `cell_start`；
  ③ 原子写入 `cell_items` 后遍历 3×3×3（或 2×2×2 视半径上限）邻居格生成候选对。
  用 `__ldg` 读、合并访问、把 AABB 展宽到半径上界以支持一个大 uniform 网格。
- **窄相**：球-球退化为距离比较（无需 GJK）；球与 3DGS 椭球用单位球空间变换后的解析判别或
  迭代最近点；只有来自宽相的候选对才进入窄相。
- **避免 host-device 同步**：整个仿真步常驻显存，只在写视频时回读帧。
- **计时**：用 `torch.cuda.Event` + `torch.cuda.synchronize()`，预热若干帧后取多次平均；
  基准脚本必须能输出 CSV（n、暴力耗时、加速耗时、加速比、内存）。
- 场景规模目标：≥ 1e5 小球实时（≥ 30 FPS 推进一帧）；benchmark 至少覆盖 1e3 / 1e4 / 1e5 / 1e6。

---

## 5. 常用命令

```bash
# 激活环境（每个新 shell 都要做）
source /home/liyanjia/bin/miniconda3/etc/profile.d/conda.sh && conda activate gaussian_splatting

# 只使用单张卡，避免占满 8 卡（默认 0 号卡，可用参数覆盖）
CUDA_VISIBLE_DEVICES=0 python scripts/simulate.py --config configs/default.yaml

# 3DGS 场景渲染参考（上游用法，可只跑一次生成参考帧/相机轨迹）
cd ~/gaussian-splatting && python render.py -m ~/models/GS_Models/bicycle
```

新增脚本一律支持 `--config` + 关键参数覆盖，输出路径默认落在本仓库 `outputs/`。

---

## 6. 代码风格与可移植性

- **Python 3.7 兼容**：不要用 3.8+ 语法，具体禁止：海象运算符 `:=`、
  `list[int]` / `dict[str, int]` 这类内置泛型运行时注解、`match`、`functools.cache`、
  `str.removeprefix`。用 `typing.List/Dict/Optional`。`from __future__ import annotations` 可用。
- 格式：PEP 8，4 空格缩进，单行 ≤ 100 列；文件和模块用 `snake_case`，类用 `CamelCase`。
- **注释用中文**，写“为什么”而不是复述代码；每个文件头写一句职责，每个公开函数写
  docstring（参数、返回、单位）。CUDA kernel 上方说明线程/块的映射与数据布局。
- **不硬编码**机器路径、GPU 编号、场景名、分辨率：全部走 `configs/` + CLI 参数，默认值可用
  `os.path.expanduser("~/models/GS_Models")`。
- 随机性：`torch.manual_seed` / `numpy` seed 由配置给出，保证基准可复现。
- 错误处理：显存不足、场景缺失、EGL 初始化失败都要给出明确中文报错并退出非 0。
- 每个模块能单独 import、单独跑；不要在 import 期产生副作用（不建 context、不读大文件）。

---

## 7. 协作规则

- 不要 `git commit` / `git push`，除非用户明确要求；不要提交 `outputs/`、`*.ply`、`*.mp4`、
  `data/` 与大权重文件。
- 不修改 `~/gaussian-splatting` 内的任何文件；需要改动就复制进本仓库。
- 长时间 GPU 任务（>1 分钟或显存 > 8GB）先用小规模参数验证，再全量跑；
  多卡机器上用 `CUDA_VISIBLE_DEVICES` 显式限定，避免影响他人。
- 改完代码至少跑 `tests/`（或对应的小规模对拍脚本）再说“完成”；报告结果时贴真实输出，
  失败就贴失败信息。
- 文档与代码同步更新：改了 CLI 参数或目录结构，顺手更新 `README.md` 与 `docs/`。

---

## 8. 参考

- 空间划分数据结构综述：<https://www.cnblogs.com/KillerAery/p/10878367.html>
- GPU Gems 3, Ch.32 Broad-Phase Collision Detection with CUDA：
  <https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-32-broad-phase-collision-detection-cuda>
- 3D Gaussian Splatting：<https://github.com/graphdeco-inria/gaussian-splatting>（本地 `~/gaussian-splatting`）
- 周昆老师 GPU 并行计算课程资料：<http://kunzhou.net/>
