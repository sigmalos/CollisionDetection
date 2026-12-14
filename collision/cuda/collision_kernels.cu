// =============================================================================
// 基于 GPU 的大规模碰撞检测 —— CUDA 核心 kernel
//
// 设计见 docs/algorithm_design.md：
//   * 宽相：多层级均匀网格（按半径分层，每层格宽 = 2*层内最大半径）
//           计数 -> 前缀和(在 Python 侧用 torch.cumsum 完成) -> 散列 -> 配对
//   * 窄相：球-球解析判据；球-椭球用拉格朗日乘子一元求根 + 定步长二分
//   * 响应：Jacobi 累加（双缓冲语义由调用方保证）+ Baumgarte 位置修正
//
// 所有 kernel 只通过显存中的缓冲区通信，不在此层做任何 host 同步。
// =============================================================================
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_F32(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")
#define CHECK_I32(x) TORCH_CHECK(x.scalar_type() == torch::kInt32, #x " must be int32")
#define CHECK_I64(x) TORCH_CHECK(x.scalar_type() == torch::kInt64, #x " must be int64")

namespace {

constexpr int kBlock = 256;

// 网格描述（host 侧构造后按值传入，避免 kernel 里做除法以外的分支）
struct GridParams {
    float gx, gy, gz;  // 网格原点（世界下界）
    float cell;        // 格宽
    int nx, ny, nz;    // 各轴格数
};

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// 把世界坐标映射到稠密网格的线性索引（越界钳制到边界格，保持保守）
__device__ __forceinline__ int cell_of_point(const GridParams& g, float x, float y, float z) {
    int ix = clamp_int((int)floorf((x - g.gx) / g.cell), 0, g.nx - 1);
    int iy = clamp_int((int)floorf((y - g.gy) / g.cell), 0, g.ny - 1);
    int iz = clamp_int((int)floorf((z - g.gz) / g.cell), 0, g.nz - 1);
    return ix + iy * g.nx + iz * g.nx * g.ny;
}

// ---------------------------------------------------------------------------
// 宽相 1/4：统计每个格子里的球数
// ---------------------------------------------------------------------------
__global__ void count_cells_kernel(const float* __restrict__ pos,
                                   const float* __restrict__ radius,
                                   int n, GridParams g, int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // 用球心所在的格统计；格宽 >= 2*层内最大半径 => 相交对必然落在 27 邻域内
    int c = cell_of_point(g, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
    atomicAdd(&counts[c], 1);
}

// ---------------------------------------------------------------------------
// 宽相 2/4：把球号写进格子（cell_start 为前缀和，cursor 为其可变副本）
// ---------------------------------------------------------------------------
__global__ void scatter_cells_kernel(const float* __restrict__ pos,
                                     int n, int item_base, GridParams g,
                                     int* __restrict__ cursor,
                                     int* __restrict__ items) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = cell_of_point(g, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
    int slot = atomicAdd(&cursor[c], 1);
    items[slot] = i + item_base;  // 写入全局球号，供跨层阶段直接使用
}

// ---------------------------------------------------------------------------
// 宽相 3/4：统计每个格子要生成多少候选对（格内对 + 13 个字典序为正的邻格对）
// 13 = (27-1)/2，配合线性索引的字典序，保证每对恰好生成一次
// ---------------------------------------------------------------------------
__device__ const int kOffsets[13][3] = {
    {1, 0, 0}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1},
    {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1},
    {0, 1, 0}, {0, 1, 1}, {0, 1, -1}, {0, 0, 1}};

__device__ __forceinline__ int64_t pairs_in_cell(int c, const int* __restrict__ cell_start,
                                                 GridParams g) {
    int begin = cell_start[c];
    int n = cell_start[c + 1] - begin;
    if (n <= 0) return 0;
    int64_t cnt = (int64_t)n * (n - 1) / 2;
    int ix = c % g.nx;
    int iy = (c / g.nx) % g.ny;
    int iz = c / (g.nx * g.ny);
    for (int k = 0; k < 13; ++k) {
        int jx = ix + kOffsets[k][0];
        int jy = iy + kOffsets[k][1];
        int jz = iz + kOffsets[k][2];
        if (jx < 0 || jx >= g.nx || jy < 0 || jy >= g.ny || jz < 0 || jz >= g.nz) continue;
        int nc = jx + jy * g.nx + jz * g.nx * g.ny;
        int m = cell_start[nc + 1] - cell_start[nc];
        cnt += (int64_t)n * m;
    }
    return cnt;
}

__global__ void count_pairs_kernel(const int* __restrict__ cell_start, GridParams g,
                                   int n_cells, int64_t* __restrict__ pair_counts) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n_cells; c += gridDim.x * blockDim.x) {
        pair_counts[c] = pairs_in_cell(c, cell_start, g);
    }
}

// ---------------------------------------------------------------------------
// 宽相 4/4：写出候选对。cell_offset 是 pair_counts 的 exclusive 前缀和
// ---------------------------------------------------------------------------
__global__ void emit_pairs_kernel(const int* __restrict__ cell_start,
                                  const int* __restrict__ items,
                                  const int64_t* __restrict__ cell_offset,
                                  GridParams g, int n_cells,
                                  int* __restrict__ pair_i, int* __restrict__ pair_j,
                                  int64_t pair_capacity, int* __restrict__ overflow) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n_cells; c += gridDim.x * blockDim.x) {
        int64_t out = cell_offset[c];
        int begin = cell_start[c];
        int n = cell_start[c + 1] - begin;
        if (n <= 0) continue;
        // 格内对
        for (int a = 0; a < n; ++a) {
            for (int b = a + 1; b < n; ++b) {
                if (out < pair_capacity) {
                    pair_i[out] = items[begin + a];
                    pair_j[out] = items[begin + b];
                } else {
                    atomicAdd(overflow, 1);
                }
                ++out;
            }
        }
        // 跨格对：本格所有球 vs 13 个邻格所有球
        int ix = c % g.nx;
        int iy = (c / g.nx) % g.ny;
        int iz = c / (g.nx * g.ny);
        for (int k = 0; k < 13; ++k) {
            int jx = ix + kOffsets[k][0];
            int jy = iy + kOffsets[k][1];
            int jz = iz + kOffsets[k][2];
            if (jx < 0 || jx >= g.nx || jy < 0 || jy >= g.ny || jz < 0 || jz >= g.nz) continue;
            int nc = jx + jy * g.nx + jz * g.nx * g.ny;
            int nbegin = cell_start[nc];
            int m = cell_start[nc + 1] - nbegin;
            for (int a = 0; a < n; ++a) {
                for (int b = 0; b < m; ++b) {
                    if (out < pair_capacity) {
                        pair_i[out] = items[begin + a];
                        pair_j[out] = items[nbegin + b];
                    } else {
                        atomicAdd(overflow, 1);
                    }
                    ++out;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 跨层配对（多层网格，类 A 的球 vs 类 B 的网格）。
// 因为 cell_B = 2*max_rB 且类 A 半径 <= 类 B 半径，r_A + r_B <= cell_B，
// 所以只需扫 3*3*3 个邻格即可完备。
// ---------------------------------------------------------------------------
__global__ void count_cross_kernel(const float* __restrict__ pos, int begin, int end,
                                   GridParams gB, const int* __restrict__ cell_startB,
                                   int64_t* __restrict__ out_counts) {
    for (int i = begin + blockIdx.x * blockDim.x + threadIdx.x; i < end;
         i += gridDim.x * blockDim.x) {
        int c = cell_of_point(gB, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
        int ix = c % gB.nx;
        int iy = (c / gB.nx) % gB.ny;
        int iz = c / (gB.nx * gB.ny);
        int64_t cnt = 0;
        for (int dz = -1; dz <= 1; ++dz) {
            int jz = iz + dz;
            if (jz < 0 || jz >= gB.nz) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int jy = iy + dy;
                if (jy < 0 || jy >= gB.ny) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int jx = ix + dx;
                    if (jx < 0 || jx >= gB.nx) continue;
                    int nc = jx + jy * gB.nx + jz * gB.nx * gB.ny;
                    cnt += cell_startB[nc + 1] - cell_startB[nc];
                }
            }
        }
        out_counts[i - begin] = cnt;
    }
}

__global__ void emit_cross_kernel(const float* __restrict__ pos, int begin, int end,
                                 GridParams gB, const int* __restrict__ cell_startB,
                                 const int* __restrict__ itemsB,
                                 const int64_t* __restrict__ offsets, int item_base,
                                 int* __restrict__ pair_i, int* __restrict__ pair_j,
                                 int64_t pair_capacity, int* __restrict__ overflow) {
    for (int i = begin + blockIdx.x * blockDim.x + threadIdx.x; i < end;
         i += gridDim.x * blockDim.x) {
        int64_t out = offsets[i - begin];
        int c = cell_of_point(gB, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
        int ix = c % gB.nx;
        int iy = (c / gB.nx) % gB.ny;
        int iz = c / (gB.nx * gB.ny);
        for (int dz = -1; dz <= 1; ++dz) {
            int jz = iz + dz;
            if (jz < 0 || jz >= gB.nz) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int jy = iy + dy;
                if (jy < 0 || jy >= gB.ny) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int jx = ix + dx;
                    if (jx < 0 || jx >= gB.nx) continue;
                    int nc = jx + jy * gB.nx + jz * gB.nx * gB.ny;
                    int nbegin = cell_startB[nc];
                    int m = cell_startB[nc + 1] - nbegin;
                    for (int b = 0; b < m; ++b) {
                        if (out < pair_capacity) {
                            pair_i[out] = i + item_base;
                            pair_j[out] = itemsB[nbegin + b];
                        } else {
                            atomicAdd(overflow, 1);
                        }
                        ++out;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 窄相：球-球精确判据，通过者写入紧凑接触数组
// ---------------------------------------------------------------------------
__global__ void narrow_phase_kernel(const int* __restrict__ pair_i,
                                    const int* __restrict__ pair_j,
                                    const int* __restrict__ num_pairs,
                                    const float* __restrict__ pos,
                                    const float* __restrict__ radius,
                                    int* __restrict__ c_i, int* __restrict__ c_j,
                                    float* __restrict__ c_n, float* __restrict__ c_depth,
                                    int* __restrict__ contact_count, int max_contacts,
                                    int* __restrict__ overflow) {
    int total = *num_pairs;  // 设备端读取，避免 host 同步
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < total; p += gridDim.x * blockDim.x) {
        int i = pair_i[p];
        int j = pair_j[p];
        float dx = pos[3 * j] - pos[3 * i];
        float dy = pos[3 * j + 1] - pos[3 * i + 1];
        float dz = pos[3 * j + 2] - pos[3 * i + 2];
        float d2 = dx * dx + dy * dy + dz * dz;
        float rs = radius[i] + radius[j];
        if (d2 >= rs * rs) continue;
        float d = sqrtf(d2);
        float inv = d > 1e-12f ? 1.0f / d : 0.0f;
        float nx = d > 1e-12f ? dx * inv : 1.0f;
        float ny = d > 1e-12f ? dy * inv : 0.0f;
        float nz = d > 1e-12f ? dz * inv : 0.0f;
        int k = atomicAdd(contact_count, 1);
        if (k < max_contacts) {
            c_i[k] = i;
            c_j[k] = j;
            c_n[3 * k] = nx;
            c_n[3 * k + 1] = ny;
            c_n[3 * k + 2] = nz;
            c_depth[k] = rs - d;
        } else {
            atomicAdd(overflow, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// O(n^2) 暴力法（作为性能基线与正确性参照，走同一接触输出格式）
// ---------------------------------------------------------------------------
__global__ void brute_force_kernel(const float* __restrict__ pos,
                                   const float* __restrict__ radius, int n,
                                   int* __restrict__ c_i, int* __restrict__ c_j,
                                   float* __restrict__ c_n, float* __restrict__ c_depth,
                                   int* __restrict__ contact_count, int max_contacts) {
    for (int i = blockIdx.y * blockDim.y + threadIdx.y; i < n;
         i += gridDim.y * blockDim.y) {
    float xi = pos[3 * i], yi = pos[3 * i + 1], zi = pos[3 * i + 2], ri = radius[i];
    for (int j = i + 1 + blockIdx.x * blockDim.x + threadIdx.x; j < n;
         j += gridDim.x * blockDim.x) {
        float dx = pos[3 * j] - xi;
        float dy = pos[3 * j + 1] - yi;
        float dz = pos[3 * j + 2] - zi;
        float d2 = dx * dx + dy * dy + dz * dz;
        float rs = ri + radius[j];
        if (d2 >= rs * rs) continue;
        float d = sqrtf(d2);
        float inv = d > 1e-12f ? 1.0f / d : 0.0f;
        int k = atomicAdd(contact_count, 1);
        if (k < max_contacts) {
            c_i[k] = i;
            c_j[k] = j;
            c_n[3 * k] = d > 1e-12f ? dx * inv : 1.0f;
            c_n[3 * k + 1] = d > 1e-12f ? dy * inv : 0.0f;
            c_n[3 * k + 2] = d > 1e-12f ? dz * inv : 0.0f;
            c_depth[k] = rs - d;
        }
    }
    }
}

// ---------------------------------------------------------------------------
// 时间推进：半隐式欧拉（重力在速度层，随后位置层）
// ---------------------------------------------------------------------------
__global__ void integrate_kernel(float* __restrict__ pos, float* __restrict__ vel,
                                 int n, float ax, float ay, float az, float dt,
                                 float damping) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float vx = (vel[3 * i] + ax * dt) * damping;
    float vy = (vel[3 * i + 1] + ay * dt) * damping;
    float vz = (vel[3 * i + 2] + az * dt) * damping;
    vel[3 * i] = vx;
    vel[3 * i + 1] = vy;
    vel[3 * i + 2] = vz;
    pos[3 * i] += vx * dt;
    pos[3 * i + 1] += vy * dt;
    pos[3 * i + 2] += vz * dt;
}

// 地面 / 六面墙：位置钳制 + 法向速度反射（每个球独立，无竞争）
__global__ void floor_kernel(float* __restrict__ pos, float* __restrict__ vel,
                             const float* __restrict__ radius,
                             const float* __restrict__ restitution, int n,
                             float y_floor, float y_ceil,
                             float x_min, float x_max, float z_min, float z_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = radius[i];
    float e = restitution[i];
    float px = pos[3 * i], py = pos[3 * i + 1], pz = pos[3 * i + 2];
    float vx = vel[3 * i], vy = vel[3 * i + 1], vz = vel[3 * i + 2];
    if (py - r < y_floor) {
        py = y_floor + r;
        if (vy < 0) vy = -vy * e;
    }
    if (y_ceil > y_floor && py + r > y_ceil) {
        py = y_ceil - r;
        if (vy > 0) vy = -vy * e;
    }
    if (px - r < x_min) {
        px = x_min + r;
        if (vx < 0) vx = -vx * e;
    }
    if (px + r > x_max) {
        px = x_max - r;
        if (vx > 0) vx = -vx * e;
    }
    if (pz - r < z_min) {
        pz = z_min + r;
        if (vz < 0) vz = -vz * e;
    }
    if (pz + r > z_max) {
        pz = z_max - r;
        if (vz > 0) vz = -vz * e;
    }
    pos[3 * i] = px;
    pos[3 * i + 1] = py;
    pos[3 * i + 2] = pz;
    vel[3 * i] = vx;
    vel[3 * i + 1] = vy;
    vel[3 * i + 2] = vz;
}

// ---------------------------------------------------------------------------
// 碰撞响应 1/2：Jacobi 累加速度增量（读 vel，写 dv，可多轮迭代）
// ---------------------------------------------------------------------------
__global__ void accumulate_impulse_kernel(const int* __restrict__ c_i,
                                          const int* __restrict__ c_j,
                                          const float* __restrict__ c_n,
                                          const float* __restrict__ c_depth,
                                          const int* __restrict__ num_contacts,
                                          const float* __restrict__ vel,
                                          const float* __restrict__ inv_mass,
                                          const float* __restrict__ restitution,
                                          float* __restrict__ dv,
                                          float restitution_threshold) {
    int total = *num_contacts;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < total; k += gridDim.x * blockDim.x) {
        int i = c_i[k], j = c_j[k];
        float nx = c_n[3 * k], ny = c_n[3 * k + 1], nz = c_n[3 * k + 2];
        float rvx = vel[3 * i] - vel[3 * j];
        float rvy = vel[3 * i + 1] - vel[3 * j + 1];
        float rvz = vel[3 * i + 2] - vel[3 * j + 2];
        // 法向 n 由 i 指向 j：vrel > 0 表示 i 正在靠近 j
        float vrel = rvx * nx + rvy * ny + rvz * nz;
        if (vrel <= 0.0f) continue;  // 正在分离，不再施加冲量
        float imi = inv_mass[i], imj = inv_mass[j];
        float im_sum = imi + imj;
        if (im_sum <= 0.0f) continue;
        // 低速接触把恢复系数置 0，避免堆叠永久抖动
        float e = fminf(restitution[i], restitution[j]);
        if (vrel < restitution_threshold) e = 0.0f;
        // 把两者推开：i 沿 -n、j 沿 +n
        float jimp = (1.0f + e) * vrel / im_sum;
        float si = -jimp * imi, sj = jimp * imj;
        atomicAdd(&dv[3 * i], si * nx);
        atomicAdd(&dv[3 * i + 1], si * ny);
        atomicAdd(&dv[3 * i + 2], si * nz);
        atomicAdd(&dv[3 * j], sj * nx);
        atomicAdd(&dv[3 * j + 1], sj * ny);
        atomicAdd(&dv[3 * j + 2], sj * nz);
    }
}

// ---------------------------------------------------------------------------
// 碰撞响应 2/2：Baumgarte 位置修正（沿法向按质量加权分离，带 slop 与松弛系数）
// ---------------------------------------------------------------------------
__global__ void accumulate_positional_kernel(const int* __restrict__ c_i,
                                             const int* __restrict__ c_j,
                                             const float* __restrict__ c_n,
                                             const float* __restrict__ c_depth,
                                             const int* __restrict__ num_contacts,
                                             const float* __restrict__ inv_mass,
                                             float* __restrict__ dp,
                                             float alpha, float slop) {
    int total = *num_contacts;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < total; k += gridDim.x * blockDim.x) {
        int i = c_i[k], j = c_j[k];
        float depth = c_depth[k];
        if (depth <= slop) continue;
        float imi = inv_mass[i], imj = inv_mass[j];
        float im_sum = imi + imj;
        if (im_sum <= 0.0f) continue;
        float corr = alpha * (depth - slop) / im_sum;
        float nx = c_n[3 * k], ny = c_n[3 * k + 1], nz = c_n[3 * k + 2];
        // 沿 -n 推开 i，沿 +n 推开 j
        atomicAdd(&dp[3 * i], -corr * imi * nx);
        atomicAdd(&dp[3 * i + 1], -corr * imi * ny);
        atomicAdd(&dp[3 * i + 2], -corr * imi * nz);
        atomicAdd(&dp[3 * j], corr * imj * nx);
        atomicAdd(&dp[3 * j + 1], corr * imj * ny);
        atomicAdd(&dp[3 * j + 2], corr * imj * nz);
    }
}

// ===========================================================================
// 3DGS：静态椭球场景
// ===========================================================================

// 把 AABB 覆盖的所有格子计入 cell_counts（每个 AABB 至多覆盖 2*2*2 个格，
// 因为每层的格宽 = 2*层内最大椭球直径 => AABB 尺寸 <= 格宽）
__global__ void count_aabb_cells_kernel(const float* __restrict__ aabb_min,
                                        const float* __restrict__ aabb_max,
                                        int m, GridParams g, int* __restrict__ counts) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        float origin = (a == 0 ? g.gx : (a == 1 ? g.gy : g.gz));
        int n = (a == 0 ? g.nx : (a == 1 ? g.ny : g.nz));
        lo[a] = clamp_int((int)floorf((aabb_min[3 * e + a] - origin) / g.cell), 0, n - 1);
        hi[a] = clamp_int((int)floorf((aabb_max[3 * e + a] - origin) / g.cell), 0, n - 1);
    }
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x)
                atomicAdd(&counts[x + y * g.nx + z * g.nx * g.ny], 1);
}

__global__ void emit_aabb_cells_kernel(const float* __restrict__ aabb_min,
                                       const float* __restrict__ aabb_max,
                                       int m, GridParams g,
                                       int* __restrict__ cursor,
                                       int* __restrict__ items) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        float origin = (a == 0 ? g.gx : (a == 1 ? g.gy : g.gz));
        int n = (a == 0 ? g.nx : (a == 1 ? g.ny : g.nz));
        lo[a] = clamp_int((int)floorf((aabb_min[3 * e + a] - origin) / g.cell), 0, n - 1);
        hi[a] = clamp_int((int)floorf((aabb_max[3 * e + a] - origin) / g.cell), 0, n - 1);
    }
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x) {
                int c = x + y * g.nx + z * g.nx * g.ny;
                int slot = atomicAdd(&cursor[c], 1);
                items[slot] = e;
            }
}

// 球心 p（半径 r）与椭球（中心 mu、旋转 R 行主序、半轴 s）的接触信息。
// 返回值 = 穿透深度（<=0 表示未接触）；nrm 写出单位推离方向（由椭球面指向球外）。
// 外部点：Lagrange 乘子 lam 满足 f(lam) = sum (s_k q_k / (s_k^2+lam))^2 - 1 = 0，
//   f 在 (0, +inf) 上严格单调递减，二分求根；最近点 x*_k = s_k^2 q_k / (s_k^2+lam)。
// 内部点：lam 的有效区间跨越奇点，改用隐函数梯度方向解析求交（二次方程），稳健。
__device__ __forceinline__ float sphere_ellipsoid_contact(
    float px, float py, float pz, float r, const float* __restrict__ mu,
    const float* __restrict__ R, const float* __restrict__ s, int iters,
    float* __restrict__ nrm) {
    nrm[0] = nrm[1] = nrm[2] = 0.0f;
    float dx = px - mu[0], dy = py - mu[1], dz = pz - mu[2];
    // q = R^T * d （R 按行主序存 9 个元素）
    float q0 = R[0] * dx + R[3] * dy + R[6] * dz;
    float q1 = R[1] * dx + R[4] * dy + R[7] * dz;
    float q2 = R[2] * dx + R[5] * dy + R[8] * dz;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    float g0 = q0 / s0, g1 = q1 / s1, g2 = q2 / s2;
    float gnorm2 = g0 * g0 + g1 * g1 + g2 * g2;

    if (gnorm2 >= 1.0f) {
        // ---- 球心在椭球外：二分求 lam ----
        float a0 = s0 * q0, a1 = s1 * q1, a2 = s2 * q2;
        float lo = 0.0f;
        float hi = sqrtf(a0 * a0 + a1 * a1 + a2 * a2) + 1e-12f;
        for (int it = 0; it < 64; ++it) {  // 保护性倍增，正常第一轮即满足
            float t0 = a0 / (s0 * s0 + hi);
            float t1 = a1 / (s1 * s1 + hi);
            float t2 = a2 / (s2 * s2 + hi);
            if (t0 * t0 + t1 * t1 + t2 * t2 - 1.0f < 0.0f) break;
            hi *= 4.0f;
        }
        for (int it = 0; it < iters; ++it) {
            float mid = 0.5f * (lo + hi);
            float t0 = a0 / (s0 * s0 + mid);
            float t1 = a1 / (s1 * s1 + mid);
            float t2 = a2 / (s2 * s2 + mid);
            if (t0 * t0 + t1 * t1 + t2 * t2 - 1.0f > 0.0f)
                lo = mid;  // f 单调递减
            else
                hi = mid;
        }
        float lam = 0.5f * (lo + hi);
        // 最近点（主轴系）x*_k = s_k^2 q_k / (s_k^2 + lam)
        float u0 = s0 * s0 * q0 / (s0 * s0 + lam);
        float u1 = s1 * s1 * q1 / (s1 * s1 + lam);
        float u2 = s2 * s2 * q2 / (s2 * s2 + lam);
        // 世界系下 球心 -> 最近点 的向量 = R * (q - u)
        float wx = q0 - u0, wy = q1 - u1, wz = q2 - u2;
        float ox = R[0] * wx + R[1] * wy + R[2] * wz;
        float oy = R[3] * wx + R[4] * wy + R[5] * wz;
        float oz = R[6] * wx + R[7] * wy + R[8] * wz;
        float dlen = sqrtf(ox * ox + oy * oy + oz * oz);
        float depth = r - dlen;
        if (depth <= 0.0f) return depth;
        float inv = 1.0f / fmaxf(dlen, 1e-12f);
        nrm[0] = ox * inv;
        nrm[1] = oy * inv;
        nrm[2] = oz * inv;
        return depth;
    }

    // ---- 球心在椭球内：沿梯度方向解析求出口 ----
    float a0 = q0 / (s0 * s0), a1 = q1 / (s1 * s1), a2 = q2 / (s2 * s2);
    float A = (a0 / s0) * (a0 / s0) + (a1 / s1) * (a1 / s1) + (a2 / s2) * (a2 / s2);
    float B = 2.0f * (q0 * a0 / (s0 * s0) + q1 * a1 / (s1 * s1) + q2 * a2 / (s2 * s2));
    float C = gnorm2 - 1.0f;  // < 0
    float disc = fmaxf(B * B - 4.0f * A * C, 0.0f);
    float t = (-B + sqrtf(disc)) / (2.0f * A);  // 两根异号，取正根
    // 世界系梯度方向
    float gx = R[0] * a0 + R[1] * a1 + R[2] * a2;
    float gy = R[3] * a0 + R[4] * a1 + R[5] * a2;
    float gz = R[6] * a0 + R[7] * a1 + R[8] * a2;
    float glen = sqrtf(gx * gx + gy * gy + gz * gz);
    if (glen < 1e-12f) return -1.0f;
    float inv = 1.0f / glen;
    nrm[0] = gx * inv;
    nrm[1] = gy * inv;
    nrm[2] = gz * inv;
    return r + t * glen;  // 球心到出口的距离 + 半径
}

// 球 vs 椭球：每个 (球, 层) 一个线程，把最深穿透记录到 64 位 key 中
// key = (穿透深度对应有序 uint32) << 32 | 椭球编号 => atomicMax 即取最深
__global__ void ell_query_kernel(const float* __restrict__ pos,
                                 const float* __restrict__ radius, int n,
                                 GridParams g, const int* __restrict__ cell_start,
                                 const int* __restrict__ items, int cell_offset,
                                 const float* __restrict__ centers,
                                 const float* __restrict__ rot,
                                 const float* __restrict__ scales,
                                 const float* __restrict__ radius_max,
                                 int n_iter, int cell_cap,
                                 uint64_t* __restrict__ best_key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px = pos[3 * i], py = pos[3 * i + 1], pz = pos[3 * i + 2];
    float r = radius[i];
    int lo[3], hi[3];
    int64_t cells = 1;
    for (int a = 0; a < 3; ++a) {
        float cc = (a == 0 ? px : (a == 1 ? py : pz));
        float origin = (a == 0 ? g.gx : (a == 1 ? g.gy : g.gz));
        int dim = (a == 0 ? g.nx : (a == 1 ? g.ny : g.nz));
        lo[a] = clamp_int((int)floorf((cc - r - origin) / g.cell), 0, dim - 1);
        hi[a] = clamp_int((int)floorf((cc + r - origin) / g.cell), 0, dim - 1);
        cells *= (int64_t)(hi[a] - lo[a] + 1);
    }
    if (cells > cell_cap) return;  // LOD：球远大于该层椭球尺度时跳过该层

    float nrm[3];
    uint64_t best = 0;
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x) {
                int c = x + y * g.nx + z * g.nx * g.ny;
                int begin = cell_start[cell_offset + c];
                int end = cell_start[cell_offset + c + 1];
                for (int t = begin; t < end; ++t) {
                    int e = items[t];
                    // 包围球预筛：连包围球都够不着就不必做二分/求根
                    float ex = px - centers[3 * e];
                    float ey = py - centers[3 * e + 1];
                    float ez = pz - centers[3 * e + 2];
                    float rr = r + radius_max[e];
                    if (ex * ex + ey * ey + ez * ez > rr * rr) continue;
                    float depth = sphere_ellipsoid_contact(
                        px, py, pz, r, centers + 3 * e, rot + 9 * e, scales + 3 * e,
                        n_iter, nrm);
                    if (depth <= 0.0f) continue;
                    uint64_t key = ((uint64_t)__float_as_uint(depth)) << 32 | (uint32_t)e;
                    if (key > best) best = key;
                }
            }
    if (best != 0 && best > best_key[i])
        atomicMax((unsigned long long*)&best_key[i], (unsigned long long)best);
}

// 根据最深穿透的椭球施加响应：位置推出 + 法向速度反射（椭球视为无穷大质量）
__global__ void ell_response_kernel(float* __restrict__ pos, float* __restrict__ vel,
                                    const float* __restrict__ radius,
                                    const float* __restrict__ restitution, int n,
                                    const uint64_t* __restrict__ best_key,
                                    const float* __restrict__ centers,
                                    const float* __restrict__ rot,
                                    const float* __restrict__ scales,
                                    int n_iter, float friction) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t key = best_key[i];
    if (key == 0) return;
    int e = (int)(key & 0xFFFFFFFFu);
    float px = pos[3 * i], py = pos[3 * i + 1], pz = pos[3 * i + 2];
    float r = radius[i];
    float nrm[3];
    float depth = sphere_ellipsoid_contact(px, py, pz, r, centers + 3 * e, rot + 9 * e,
                                           scales + 3 * e, n_iter, nrm);
    if (depth <= 0.0f) return;
    float nx = nrm[0], ny = nrm[1], nz = nrm[2];
    // 位置推出
    pos[3 * i] += nx * depth;
    pos[3 * i + 1] += ny * depth;
    pos[3 * i + 2] += nz * depth;
    // 速度反射 + 切向摩擦
    float vx = vel[3 * i], vy = vel[3 * i + 1], vz = vel[3 * i + 2];
    float vn = vx * nx + vy * ny + vz * nz;
    float e_rest = restitution[i];
    float vtx = vx - vn * nx, vty = vy - vn * ny, vtz = vz - vn * nz;
    if (vn < 0.0f)
        vn = -vn * e_rest;
    else
        vn = 0.0f;
    vtx *= (1.0f - friction);
    vty *= (1.0f - friction);
    vtz *= (1.0f - friction);
    vel[3 * i] = vn * nx + vtx;
    vel[3 * i + 1] = vn * ny + vty;
    vel[3 * i + 2] = vn * nz + vtz;
}

// 四元数 (w,x,y,z) -> 行主序旋转矩阵
__global__ void quat_to_matrix_kernel(const float* __restrict__ quat, int m,
                                      float* __restrict__ rot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float w = quat[4 * i], x = quat[4 * i + 1], y = quat[4 * i + 2], z = quat[4 * i + 3];
    float n = sqrtf(w * w + x * x + y * y + z * z);
    if (n < 1e-12f) {
        n = 1.0f;
        w = 1.0f;
        x = y = z = 0.0f;
    }
    float inv = 1.0f / n;
    w *= inv;
    x *= inv;
    y *= inv;
    z *= inv;
    rot[9 * i + 0] = 1 - 2 * (y * y + z * z);
    rot[9 * i + 1] = 2 * (x * y - w * z);
    rot[9 * i + 2] = 2 * (x * z + w * y);
    rot[9 * i + 3] = 2 * (x * y + w * z);
    rot[9 * i + 4] = 1 - 2 * (x * x + z * z);
    rot[9 * i + 5] = 2 * (y * z - w * x);
    rot[9 * i + 6] = 2 * (x * z - w * y);
    rot[9 * i + 7] = 2 * (y * z + w * x);
    rot[9 * i + 8] = 1 - 2 * (x * x + y * y);
}

}  // namespace

// ===========================================================================
// host 侧封装
// ===========================================================================

static GridParams make_grid(std::vector<double> gmin, double cell,
                            std::vector<int64_t> dims) {
    TORCH_CHECK(gmin.size() == 3 && dims.size() == 3, "grid params must be 3D");
    GridParams g;
    g.gx = (float)gmin[0];
    g.gy = (float)gmin[1];
    g.gz = (float)gmin[2];
    g.cell = (float)cell;
    g.nx = (int)dims[0];
    g.ny = (int)dims[1];
    g.nz = (int)dims[2];
    return g;
}

void count_cells(torch::Tensor pos, torch::Tensor radius,
                 std::vector<double> gmin, double cell, std::vector<int64_t> dims,
                 torch::Tensor counts) {
    CHECK_CUDA(pos);
    CHECK_F32(pos);
    int n = (int)pos.size(0);
    GridParams g = make_grid(gmin, cell, dims);
    int blocks = (n + kBlock - 1) / kBlock;
    count_cells_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), radius.data_ptr<float>(), n, g, counts.data_ptr<int>());
}

void scatter_cells(torch::Tensor pos, std::vector<double> gmin, double cell,
                   std::vector<int64_t> dims, torch::Tensor cursor, torch::Tensor items,
                   int64_t item_base) {
    CHECK_CUDA(pos);
    int n = (int)pos.size(0);
    GridParams g = make_grid(gmin, cell, dims);
    int blocks = (n + kBlock - 1) / kBlock;
    scatter_cells_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), n, (int)item_base, g, cursor.data_ptr<int>(),
        items.data_ptr<int>());
}

void count_pairs(torch::Tensor cell_start, std::vector<int64_t> dims,
                 torch::Tensor pair_counts) {
    GridParams g = make_grid({0, 0, 0}, 1.0, dims);
    int n_cells = g.nx * g.ny * g.nz;
    int blocks = std::min(4096, (n_cells + kBlock - 1) / kBlock);
    count_pairs_kernel<<<blocks, kBlock>>>(cell_start.data_ptr<int>(), g, n_cells,
                                           pair_counts.data_ptr<int64_t>());
}

void emit_pairs(torch::Tensor cell_start, torch::Tensor items, torch::Tensor cell_offset,
                std::vector<int64_t> dims, torch::Tensor pair_i, torch::Tensor pair_j,
                torch::Tensor overflow) {
    GridParams g = make_grid({0, 0, 0}, 1.0, dims);
    int n_cells = g.nx * g.ny * g.nz;
    int blocks = std::min(4096, (n_cells + kBlock - 1) / kBlock);
    int64_t cap = pair_i.numel();
    emit_pairs_kernel<<<blocks, kBlock>>>(
        cell_start.data_ptr<int>(), items.data_ptr<int>(), cell_offset.data_ptr<int64_t>(), g,
        n_cells, pair_i.data_ptr<int>(), pair_j.data_ptr<int>(), cap, overflow.data_ptr<int>());
}

void count_cross(torch::Tensor pos, int64_t begin, int64_t end,
                 std::vector<double> gmin_b, double cell_b, std::vector<int64_t> dims_b,
                 torch::Tensor cell_start_b, torch::Tensor out_counts) {
    int n = (int)(end - begin);
    GridParams g = make_grid(gmin_b, cell_b, dims_b);
    int blocks = std::min(4096, (n + kBlock - 1) / kBlock);
    count_cross_kernel<<<blocks, kBlock>>>(pos.data_ptr<float>(), (int)begin, (int)end, g,
                                           cell_start_b.data_ptr<int>(),
                                           out_counts.data_ptr<int64_t>());
}

void emit_cross(torch::Tensor pos, int64_t begin, int64_t end,
                std::vector<double> gmin_b, double cell_b, std::vector<int64_t> dims_b,
                torch::Tensor cell_start_b, torch::Tensor items_b, torch::Tensor offsets,
                torch::Tensor pair_i, torch::Tensor pair_j, torch::Tensor overflow,
                int64_t item_base) {
    int n = (int)(end - begin);
    GridParams g = make_grid(gmin_b, cell_b, dims_b);
    int blocks = std::min(4096, (n + kBlock - 1) / kBlock);
    emit_cross_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), (int)begin, (int)end, g, cell_start_b.data_ptr<int>(),
        items_b.data_ptr<int>(), offsets.data_ptr<int64_t>(), (int)item_base,
        pair_i.data_ptr<int>(), pair_j.data_ptr<int>(), pair_i.numel(),
        overflow.data_ptr<int>());
}

void narrow_phase(torch::Tensor pair_i, torch::Tensor pair_j, torch::Tensor num_pairs,
                  torch::Tensor pos, torch::Tensor radius, torch::Tensor c_i,
                  torch::Tensor c_j, torch::Tensor c_n, torch::Tensor c_depth,
                  torch::Tensor contact_count, torch::Tensor overflow) {
    int total = (int)pair_i.numel();
    int blocks = std::min(8192, (total + kBlock - 1) / kBlock);
    narrow_phase_kernel<<<blocks, kBlock>>>(
        pair_i.data_ptr<int>(), pair_j.data_ptr<int>(), num_pairs.data_ptr<int>(),
        pos.data_ptr<float>(), radius.data_ptr<float>(), c_i.data_ptr<int>(),
        c_j.data_ptr<int>(), c_n.data_ptr<float>(), c_depth.data_ptr<float>(),
        contact_count.data_ptr<int>(), (int)c_i.numel(), overflow.data_ptr<int>());
}

void brute_force(torch::Tensor pos, torch::Tensor radius, torch::Tensor c_i,
                 torch::Tensor c_j, torch::Tensor c_n, torch::Tensor c_depth,
                 torch::Tensor contact_count) {
    int n = (int)pos.size(0);
    dim3 block(32, 8);
    int gy = (n + block.y - 1) / block.y;
    dim3 grid(64, std::max(1, std::min(gy, 65535)));
    brute_force_kernel<<<grid, block>>>(
        pos.data_ptr<float>(), radius.data_ptr<float>(), n, c_i.data_ptr<int>(),
        c_j.data_ptr<int>(), c_n.data_ptr<float>(), c_depth.data_ptr<float>(),
        contact_count.data_ptr<int>(), (int)c_i.numel());
}

void integrate(torch::Tensor pos, torch::Tensor vel,
               std::vector<double> accel, double dt, double damping) {
    int n = (int)pos.size(0);
    int blocks = (n + kBlock - 1) / kBlock;
    integrate_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), vel.data_ptr<float>(), n, (float)accel[0], (float)accel[1],
        (float)accel[2], (float)dt, (float)damping);
}

void floor_collide(torch::Tensor pos, torch::Tensor vel, torch::Tensor radius,
                   torch::Tensor restitution, double y_floor, double y_ceil,
                   std::vector<double> xrange, std::vector<double> zrange) {
    int n = (int)pos.size(0);
    int blocks = (n + kBlock - 1) / kBlock;
    floor_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), vel.data_ptr<float>(), radius.data_ptr<float>(),
        restitution.data_ptr<float>(), n, (float)y_floor, (float)y_ceil, (float)xrange[0],
        (float)xrange[1], (float)zrange[0], (float)zrange[1]);
}

void accumulate_impulse(torch::Tensor c_i, torch::Tensor c_j, torch::Tensor c_n,
                        torch::Tensor c_depth, torch::Tensor num_contacts,
                        torch::Tensor vel, torch::Tensor inv_mass,
                        torch::Tensor restitution, torch::Tensor dv,
                        double restitution_threshold) {
    int cap = (int)c_i.numel();
    int blocks = std::min(8192, (cap + kBlock - 1) / kBlock);
    accumulate_impulse_kernel<<<blocks, kBlock>>>(
        c_i.data_ptr<int>(), c_j.data_ptr<int>(), c_n.data_ptr<float>(),
        c_depth.data_ptr<float>(), num_contacts.data_ptr<int>(), vel.data_ptr<float>(),
        inv_mass.data_ptr<float>(), restitution.data_ptr<float>(), dv.data_ptr<float>(),
        (float)restitution_threshold);
}

void accumulate_positional(torch::Tensor c_i, torch::Tensor c_j, torch::Tensor c_n,
                           torch::Tensor c_depth, torch::Tensor num_contacts,
                           torch::Tensor inv_mass, torch::Tensor dp, double alpha,
                           double slop) {
    int cap = (int)c_i.numel();
    int blocks = std::min(8192, (cap + kBlock - 1) / kBlock);
    accumulate_positional_kernel<<<blocks, kBlock>>>(
        c_i.data_ptr<int>(), c_j.data_ptr<int>(), c_n.data_ptr<float>(),
        c_depth.data_ptr<float>(), num_contacts.data_ptr<int>(), inv_mass.data_ptr<float>(),
        dp.data_ptr<float>(), (float)alpha, (float)slop);
}

void count_aabb_cells(torch::Tensor aabb_min, torch::Tensor aabb_max,
                      std::vector<double> gmin, double cell, std::vector<int64_t> dims,
                      torch::Tensor counts) {
    int m = (int)aabb_min.size(0);
    GridParams g = make_grid(gmin, cell, dims);
    int blocks = (m + kBlock - 1) / kBlock;
    count_aabb_cells_kernel<<<blocks, kBlock>>>(aabb_min.data_ptr<float>(),
                                                aabb_max.data_ptr<float>(), m, g,
                                                counts.data_ptr<int>());
}

void emit_aabb_cells(torch::Tensor aabb_min, torch::Tensor aabb_max,
                     std::vector<double> gmin, double cell, std::vector<int64_t> dims,
                     torch::Tensor cursor, torch::Tensor items) {
    int m = (int)aabb_min.size(0);
    GridParams g = make_grid(gmin, cell, dims);
    int blocks = (m + kBlock - 1) / kBlock;
    emit_aabb_cells_kernel<<<blocks, kBlock>>>(aabb_min.data_ptr<float>(),
                                               aabb_max.data_ptr<float>(), m, g,
                                               cursor.data_ptr<int>(), items.data_ptr<int>());
}

void quat_to_matrix(torch::Tensor quat, torch::Tensor rot) {
    int m = (int)quat.size(0);
    int blocks = (m + kBlock - 1) / kBlock;
    quat_to_matrix_kernel<<<blocks, kBlock>>>(quat.data_ptr<float>(), m, rot.data_ptr<float>());
}

void ell_query(torch::Tensor pos, torch::Tensor radius, torch::Tensor cell_start,
               std::vector<double> gmin, double cell, std::vector<int64_t> dims,
               torch::Tensor items, int64_t cell_offset, torch::Tensor centers,
               torch::Tensor rot, torch::Tensor scales, torch::Tensor radius_max,
               int64_t n_iter, int64_t cell_cap, torch::Tensor best_key) {
    int n = (int)pos.size(0);
    GridParams g = make_grid(gmin, cell, dims);
    int blocks = (n + kBlock - 1) / kBlock;
    ell_query_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), radius.data_ptr<float>(), n, g, cell_start.data_ptr<int>(),
        items.data_ptr<int>(), (int)cell_offset, centers.data_ptr<float>(),
        rot.data_ptr<float>(), scales.data_ptr<float>(), radius_max.data_ptr<float>(),
        (int)n_iter, (int)cell_cap, (uint64_t*)best_key.data_ptr<int64_t>());
}

void ell_response(torch::Tensor pos, torch::Tensor vel, torch::Tensor radius,
                  torch::Tensor restitution, torch::Tensor best_key,
                  torch::Tensor centers, torch::Tensor rot, torch::Tensor scales,
                  int64_t n_iter, double friction) {
    int n = (int)pos.size(0);
    int blocks = (n + kBlock - 1) / kBlock;
    ell_response_kernel<<<blocks, kBlock>>>(
        pos.data_ptr<float>(), vel.data_ptr<float>(), radius.data_ptr<float>(),
        restitution.data_ptr<float>(), n, (const uint64_t*)best_key.data_ptr<int64_t>(),
        centers.data_ptr<float>(), rot.data_ptr<float>(), scales.data_ptr<float>(),
        (int)n_iter, (float)friction);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_cells", &count_cells, "统计每格球数");
    m.def("scatter_cells", &scatter_cells, "把球号散列到格子");
    m.def("count_pairs", &count_pairs, "统计每格候选对数");
    m.def("emit_pairs", &emit_pairs, "写出候选对");
    m.def("count_cross", &count_cross, "跨层候选计数");
    m.def("emit_cross", &emit_cross, "跨层候选写出");
    m.def("narrow_phase", &narrow_phase, "球-球精确判定");
    m.def("brute_force", &brute_force, "O(n^2) 暴力法基线");
    m.def("integrate", &integrate, "半隐式欧拉推进");
    m.def("floor_collide", &floor_collide, "地面/墙壁碰撞");
    m.def("accumulate_impulse", &accumulate_impulse, "Jacobi 冲量累加");
    m.def("accumulate_positional", &accumulate_positional, "Baumgarte 位置修正累加");
    m.def("count_aabb_cells", &count_aabb_cells, "AABB 覆盖格子计数");
    m.def("emit_aabb_cells", &emit_aabb_cells, "AABB 覆盖格子写出");
    m.def("quat_to_matrix", &quat_to_matrix, "四元数转旋转矩阵");
    m.def("ell_query", &ell_query, "球-椭球候选与穿透查询");
    m.def("ell_response", &ell_response, "球-椭球碰撞响应");
}
