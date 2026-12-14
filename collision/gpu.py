"""GPU 碰撞检测的 Python 侧调度层。

对应 docs/algorithm_design.md 的 §3（宽相）与 §4.1（窄相）：
把 6 个 CUDA kernel 串成一条流水线，前缀和用 ``torch.cumsum`` 在显存内完成，
除每帧少量标量回读（网格包围盒、溢出计数）外不做 host 同步。

约定：送入本模块的 ``pos`` / ``radius`` 必须已按半径分层排序（见
:func:`class_partition`），相邻数组切片即为各层的成员。
"""
from __future__ import division

import math
import os
import sys


def _ensure_cuda_home():
    """让 CUDA_HOME 指向与 torch 版本匹配的工具链（必须在 import torch 之前调用）。

    机器上全局导出了 ``CUDA_HOME=/usr/local/cuda-13.0``，而 torch 1.12 是
    cu116 编译的；``torch.utils.cpp_extension`` 在 import 时就把 ``CUDA_HOME``
    固化进 include 路径，混用 CUDA 13 的 CCCL 头文件会直接编译失败。
    因此优先使用 conda 环境自带的 nvcc（11.6）。
    """
    nvcc = os.path.join(sys.prefix, "bin", "nvcc")
    if os.path.isfile(nvcc):
        os.environ["CUDA_HOME"] = sys.prefix
        os.environ["CUDA_PATH"] = sys.prefix
    # 系统默认 gcc 是 12，nvcc 11.6 只支持到 gcc 11，退回 gcc-9。
    for key, cand in (("CC", "/usr/bin/gcc-9"), ("CXX", "/usr/bin/g++-9")):
        if os.path.isfile(cand):
            os.environ[key] = cand


_ensure_cuda_home()

import torch
from torch.utils.cpp_extension import load

_EXT = None


def ext():
    """按需 JIT 编译并缓存 CUDA 扩展（约 60 s，之后走 ninja 增量缓存）。"""
    global _EXT
    if _EXT is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda",
                           "collision_kernels.cu")
        _EXT = load(name="cd_collision", sources=[src],
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                    extra_cflags=["-O3"], verbose=False)
    return _EXT


def exclusive_cumsum(x):
    """在显存内做 exclusive 前缀和，返回长度 ``x.numel()+1`` 的张量。"""
    out = torch.cumsum(x, 0)
    pad = torch.zeros(1, dtype=out.dtype, device=out.device)
    return torch.cat([pad, out])


def brute_force_contacts(pos, radius, cap=None):
    """O(n^2) 暴力法：作为加速实现的正确性参照与性能基线。

    返回 ``(count, (c_i, c_j, c_n, c_depth))``，``count`` 为 device 标量。
    """
    e = ext()
    n = int(pos.size(0))
    if cap is None:
        cap = max(1024, 8 * n)
    c_i = torch.zeros(cap, dtype=torch.int32, device=pos.device)
    c_j = torch.zeros(cap, dtype=torch.int32, device=pos.device)
    c_n = torch.zeros(cap, 3, dtype=torch.float32, device=pos.device)
    c_depth = torch.zeros(cap, dtype=torch.float32, device=pos.device)
    count = torch.zeros(1, dtype=torch.int32, device=pos.device)
    e.brute_force(pos, radius, c_i, c_j, c_n, c_depth, count)
    return count, (c_i, c_j, c_n, c_depth)


def class_partition(radius, k_max=8):
    """按半径把球分成若干层，每层内部半径比 < 2。

    返回 ``(order, cls_sorted, ptr, n_cls)``：``order`` 为按层号稳定升序的重排索引，
    ``cls_sorted`` 为重排后的层号，``ptr`` 为长度 ``n_cls+1`` 的 cpu 整数列表，
    第 j 层的成员是 ``[ptr[j], ptr[j+1])``，``n_cls`` 为实际层数（$\le$ ``k_max``）。
    调用方据此重排 ``pos``/``radius``，使同一层的球在显存里连续，便于按层起 kernel。
    """
    r = radius.detach().cpu().double()
    rmin = float(r.min())
    rmax = float(r.max())
    ratio = max(rmax / max(rmin, 1e-12), 1.0)
    n_cls = int(math.ceil(math.log(ratio, 2.0))) + 1 if ratio > 1.0 else 1
    n_cls = max(1, min(n_cls, k_max))
    cls = torch.floor(torch.log2(r / rmin)).long().clamp_(0, n_cls - 1)
    order = torch.sort(cls, dim=0, descending=False).indices  # torch 1.12 无 stable 参数
    cls_sorted = cls[order]
    counts = torch.bincount(cls_sorted, minlength=n_cls)
    ptr = [0]
    for c in counts.tolist():
        ptr.append(ptr[-1] + int(c))
    return order, cls_sorted, ptr, n_cls


class SphereBroadPhase(object):
    """多层级均匀网格宽相 + 球-球窄相。

    参数
    ----
    radius : (n,) float32 cpu 张量，已按层排序
    ptr : 层边界（:func:`class_partition` 的返回值）
    pad : 网格包围盒相对每层实际包围盒外扩的比例（吸收本帧位移）
    pair_headroom : 候选对缓冲区相对上一帧的余量倍数
    """

    def __init__(self, radius, ptr, device="cuda", pad=0.05, pair_headroom=1.5,
                 contact_headroom=4, verbose=False):
        self.device = device
        self.ptr = ptr
        self.n_cls = len(ptr) - 1
        self.pad = pad
        self.pair_headroom = pair_headroom
        self.contact_headroom = contact_headroom
        self.verbose = verbose
        self.n = int(radius.numel())

        r = radius.float()
        self.r_max_cls = []
        for k in range(self.n_cls):
            lo, hi = ptr[k], ptr[k + 1]
            self.r_max_cls.append(float(r[lo:hi].max()) if hi > lo else 1.0)

        # 每层的网格描述在 build() 里按本帧实际包围盒刷新
        self.grids = [None] * self.n_cls
        self.stats = {}

        head = max(1024, int(32 * self.n))
        self.pair_cap = head
        self._alloc_pairs(head)
        ccap = max(1024, int(contact_headroom * self.n))
        self._alloc_contacts(ccap)

        # 每帧回读的小张量（包围盒 + 溢出计数）
        self.overflow = torch.zeros(2, dtype=torch.int32, device=device)
        self.num_pairs = torch.zeros(1, dtype=torch.int32, device=device)
        self.num_contacts = torch.zeros(1, dtype=torch.int32, device=device)

    # -- 缓冲区 ------------------------------------------------------------
    def _alloc_pairs(self, cap):
        self.pair_cap = int(cap)
        self.pair_i = torch.zeros(self.pair_cap, dtype=torch.int32, device=self.device)
        self.pair_j = torch.zeros(self.pair_cap, dtype=torch.int32, device=self.device)

    def _alloc_contacts(self, cap):
        self.contact_cap = int(cap)
        self.c_i = torch.zeros(self.contact_cap, dtype=torch.int32, device=self.device)
        self.c_j = torch.zeros(self.contact_cap, dtype=torch.int32, device=self.device)
        self.c_n = torch.zeros(self.contact_cap, 3, dtype=torch.float32, device=self.device)
        self.c_depth = torch.zeros(self.contact_cap, dtype=torch.float32, device=self.device)

    # -- 宽相 --------------------------------------------------------------
    def _class_bounds(self, pos):
        """一次性回读各层的包围盒（每帧唯一一次 device->host 标量拷贝）。"""
        lo_hi = []
        for k in range(self.n_cls):
            lo, hi = self.ptr[k], self.ptr[k + 1]
            if hi - lo <= 0:
                lo_hi.append(([0.0] * 3, [0.0] * 3))
                continue
            p = pos.narrow(0, lo, hi - lo)
            lo_hi.append((p.amin(0).tolist(), p.amax(0).tolist()))
        return lo_hi

    def _prepare_one_class(self, pos, radius, k, bounds, write_base):
        """为第 k 层建网格并统计层内候选对，返回本层候选对数量（device 标量）。"""
        e = ext()
        lo, hi = self.ptr[k], self.ptr[k + 1]
        cnt = hi - lo
        if cnt <= 1:
            self.grids[k] = None
            return torch.zeros(1, dtype=torch.int64, device=self.device)
        p = pos.narrow(0, lo, cnt)
        pmin, pmax = bounds
        cell = 2.0 * self.r_max_cls[k] * 1.001
        # 两侧各外扩半格，减少成员在格边界抖动带来的重建噪声
        gmin = [pmin[a] - 0.5 * cell for a in range(3)]
        dims = [int(math.floor((pmax[a] - pmin[a]) / cell)) + 2 for a in range(3)]
        n_cells = dims[0] * dims[1] * dims[2]
        if n_cells > (1 << 25):
            raise RuntimeError(
                "第 %d 层网格过大（%d 格，dims=%s）；请缩小半径差异或使用更紧凑的场景"
                % (k, n_cells, dims))

        counts = torch.zeros(n_cells, dtype=torch.int32, device=self.device)
        e.count_cells(p, radius.narrow(0, lo, cnt), gmin, cell, dims, counts)
        cell_start = exclusive_cumsum(counts).to(torch.int32)
        cursor = cell_start[:-1].clone()
        items = torch.zeros(cnt, dtype=torch.int32, device=self.device)
        e.scatter_cells(p, gmin, cell, dims, cursor, items, lo)

        pair_counts = torch.zeros(n_cells, dtype=torch.int64, device=self.device)
        e.count_pairs(cell_start, dims, pair_counts)
        offsets = exclusive_cumsum(pair_counts) + write_base
        self.grids[k] = dict(gmin=gmin, cell=cell, dims=dims, cell_start=cell_start,
                             items=items, offsets=offsets)
        return offsets[-1] - write_base

    def build(self, pos, radius):
        """完整宽相：层内配对 + 跨层配对。返回候选对个数（device 标量 int32）。"""
        e = ext()
        self._pos = pos
        bounds = self._class_bounds(pos)

        # 1) 层内：建网格并统计候选对（偏移量之间用 device 张量串接，不落 host）
        base = torch.zeros(1, dtype=torch.int64, device=self.device)
        nums = []
        for k in range(self.n_cls):
            num = self._prepare_one_class(pos, radius, k, bounds[k], base)
            nums.append(num)
            base = base + num
        # 2) 跨层：小球层（a）查大球层（b）的网格，每对只由小球一侧生成
        cross = []
        for a in range(self.n_cls):
            if self.grids[a] is None:
                continue
            la, ha = self.ptr[a], self.ptr[a + 1]
            cnt = ha - la
            p = pos.narrow(0, la, cnt)
            for b in range(a + 1, self.n_cls):
                g = self.grids[b]
                if g is None:
                    continue
                counts = torch.zeros(cnt, dtype=torch.int64, device=self.device)
                e.count_cross(p, 0, cnt, g["gmin"], g["cell"], g["dims"],
                              g["cell_start"], counts)
                offsets = exclusive_cumsum(counts) + base
                num = offsets[-1] - base
                base = base + num
                nums.append(num)
                cross.append((la, cnt, b, offsets))
        total = base.squeeze()

        # 精确容量：一次标量回读，不足则扩容后重跑写出阶段
        self._ensure_pair_capacity(int(total.item()))
        for k in range(self.n_cls):
            g = self.grids[k]
            if g is not None:
                e.emit_pairs(g["cell_start"], g["items"], g["offsets"], g["dims"],
                             self.pair_i, self.pair_j, self.overflow[0:1])
        for la, cnt, b, offsets in cross:
            g = self.grids[b]
            e.emit_cross(pos.narrow(0, la, cnt), 0, cnt, g["gmin"], g["cell"], g["dims"],
                         g["cell_start"], g["items"], offsets, self.pair_i, self.pair_j,
                         self.overflow[0:1], la)
        self.num_pairs.copy_(total.clamp_(max=self.pair_cap).to(torch.int32))
        self.stats["pair_cap"] = self.pair_cap
        return self.num_pairs

    def _ensure_pair_capacity(self, need):
        if need <= self.pair_cap:
            return
        cap = max(int(need * self.pair_headroom), self.pair_cap * 2)
        self._alloc_pairs(cap)
        if self.verbose:
            print("[broadphase] 候选对缓冲区扩容 -> %d" % cap)

    # -- 窄相 --------------------------------------------------------------
    def narrow_phase(self, pos, radius, auto_grow=True):
        """对候选对做精确球-球判定，返回接触数（device 标量）。

        ``auto_grow`` 为真时，若接触缓冲区溢出则扩容后重跑（会回读一次计数器）。
        """
        e = ext()
        self.num_contacts.zero_()
        self.overflow[1:2].zero_()
        e.narrow_phase(self.pair_i, self.pair_j, self.num_pairs, pos, radius,
                       self.c_i, self.c_j, self.c_n, self.c_depth,
                       self.num_contacts, self.overflow[1:2])
        if auto_grow and int(self.overflow[1]) > 0:
            need = int(self.num_contacts) + int(self.overflow[1])
            self._alloc_contacts(int(need * 1.5) + 1024)
            self.num_contacts.zero_()
            self.overflow[1:2].zero_()
            e.narrow_phase(self.pair_i, self.pair_j, self.num_pairs, pos, radius,
                           self.c_i, self.c_j, self.c_n, self.c_depth,
                           self.num_contacts, self.overflow[1:2])
            if self.verbose:
                print("[narrow] 接触缓冲区扩容 -> %d" % self.contact_cap)
        return self.num_contacts

    def read_overflow(self):
        """回读溢出计数（会触发一次 device->host 同步，仅用于监控/自适应扩容）。"""
        return self.overflow.cpu().tolist()

    def contacts_snapshot(self, count=None):
        """取当前接触集合的副本（CPU），仅用于测试与可视化。"""
        if count is None:
            count = int(self.num_contacts.item())
        return (self.c_i[:count].cpu(), self.c_j[:count].cpu(),
                self.c_n[:count].cpu(), self.c_depth[:count].cpu())
