// GPU db-A* (docs/Architecture_Current.md ④) 與輸出前驗證 (⑥).
//
// 預設 (--loop device) 整個搜尋在一個常駐 kernel k_search 裡跑完, 中間不回 CPU (見下方「全 GPU 搜尋」);
// 每個階段的工作寫成 __device__ 函式, 舊版 (--loop host, CPU 控制迴圈) 的 kernel 也呼叫同一段, 所以結果相同.
// 每一輪:
//   k_keys + CUB 排序   open list 依 (f 小, g 大, 編號小) 排序
//   k_pop               取前 batch 個節點, 檢查是否到終點
//   k_filter            每個取出的節點一個 block: 每個 thread 篩一條基元 (接點距離 <= αδ, 可選分桶),
//                       可選「碰撞檢查前截斷」(SDF 決定 K, 依往終點的進展打分)
//   k_eval              每條候選一個 warp (--eval_map g16 / g8: 16 / 8 個 lane): lane = 時間步 (邊界 + 方塊碰撞)
//                       或路徑片段 (Lipschitz SDF), __any_sync 合併; 中途終點檢查; 啟發函數 (roadmap 由這組 lane 分工); g 值
//   k_dedup_old         和舊節點做精確半徑查詢 (空間雜湊格 27 格); 更新提案用 64 位元 atomicMin
//   k_conflicts         同一輪新節點之間的近鄰 (只記錄排在前面的)
//   k_resolve           依固定順序決定哪些新節點插入 (和 CPU 逐條插入的結果相同; 全 GPU 版預設平行決定, 結果一樣)
//   k_apply_old         套用舊節點的更新; k_insert 插入新節點並加入雜湊格
#include "planner.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace gdb {

#define CUDA_CHECK(x)                                                                              \
  do {                                                                                             \
    cudaError_t e_ = (x);                                                                          \
    if (e_ != cudaSuccess) {                                                                       \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
      throw std::runtime_error("cuda error");                                                      \
    }                                                                                              \
  } while (0)

constexpr int kMaxConstObs = 3000;   // 3000 x 16 B = 48 KB 常數記憶體
constexpr int kMaxConf = 32;         // 每個子節點最多記錄幾個同一輪的近鄰
constexpr int kMaxBinNb = 3;         // bin_neighbors 上限
constexpr unsigned kFull = 0xffffffffu;
constexpr unsigned long long kNoKey = ~0ull;

// status 字的位置
enum { S_POPPED = 0, S_GOAL, S_NEW, S_PROPS, S_PROP_OVF, S_CONF_OVF, S_FREE, S_UPD_NEW, S_UPD_OLD,
       S_POOL_OVF, S_STOP, S_FALLBACK, S_DEFER, S_COUNT };   // S_STOP: 只有 --loop device 用 (停止原因 + 1)

__constant__ float4 c_obs[kMaxConstObs];

struct DevParams {
  float dt, vmax_abs, w_max, half_len, half_wid, wd0, wd1, wd2, wd3;
  int se2;
  float r_expand, r_novel, goal_tol, cost_delta_factor, weight_heuristic;
  float w_jerk, w_rev, w_gear, w_turn;
  int jj;   // 接頭 jerk
  int heuristic;
  float connect_radius_h;
  int heu_zero_vel;
  int bins, bin_neighbors, bin_iv0, bin_niv, bin_iw0, bin_niw;
  float bin_dv, bin_dw;
  int k_narrow, k_open;
  int topk_fb;   // 有退路的截斷
  float d_narrow, d_open, w_progress, clearance_cap;
  int collision;
  float circ_off, circ_r;
  float lo0, lo1, hi0, hi1;
  float goal[5];
  int n_obs, obs_const;
  int obs_grid, ogx, ogy;   // 障礙方塊均勻格 (--obs_grid)
  int topk_select, conf_hash, resolve_block;
  float og;
  cudaTextureObject_t sdf_tex;
  float sdf_res;
  float cell_xy;
  int ncx, ncy, nct;
  int N, L, n_heu;
};
__constant__ DevParams c_p;

struct DevLib {
  const int *len;
  const uint8_t *enabled;
  const float *sx, *sy, *sth, *sv, *sw, *jerk, *rev, *turn;
  const float *ua, *ub;   // 進入狀態 t 的動作 (接頭 jerk)
  const uint8_t *rot;     // 1 = 套用時旋轉到節點朝向
  const int *gint, *fs_idx, *fs_sign;
  const float *start_th, *start_v, *start_w;
  const int *doff;
  const float *dx, *dy, *dth, *arc0, *arc1;
  const int *bin_start, *bin_count, *bin_items;
  const int *rank;                  // --eval_map thread: 第 p 條在轉置陣列裡的名次 (分桶順序)
  const float *tsx, *tsy, *tsth;    // --eval_map thread: 時間優先的狀態, 第 t 步在 t * N + rank[p]
  const float4 *obs;
  const int *og_start, *og_items;   // 均勻格: 第 c 格的方塊 = og_items[og_start[c] .. og_start[c + 1])
  const float *hx, *hy, *hth, *hv, *hw, *hd;
};

struct DevNodes {
  float *x, *y, *th, *v, *w, *g, *h;
  int *parent, *prim, *inter, *open, *next, *head;
  int *full;   // 有退路的截斷: 0 = 照常截斷, 1 = 展開時不截斷, 2 = 延後 (排在所有一般 open 節點之後, 展開時不截斷)
  unsigned long long *best;
};

struct DevRound {
  int *pop, *cand, *keep, *cand_cnt, *cand_pre, *eval_off;
  float *score;
  int *r_valid, *r_prim, *r_parent, *r_inter, *r_hasold, *r_accept, *r_newid;
  float *r_x, *r_y, *r_th, *r_v, *r_w, *r_g, *r_h;
  int *conf_cnt, *conf;
  int *rhead, *rnext, *rcell;   // --conf_hash: 同一輪新節點的雜湊格 (rhead 大小 = 節點格數, 每輪用完把用過的格重設)
  int *prop_node, *prop_e;
  float *prop_g;
  int *status;
  // 平行決定插入 (--resolve parallel, 只有 --loop device): 每個新節點收到的最便宜更新 (g 的位元 + 來源編號)、
  // 每回合還沒決定的數量 (三份輪流用)、每個 block 接受的數量
  unsigned long long *r_best;
  int *res_cnt, *res_bcnt;
};

// ---------------------------------------------------------------- 裝置端小工具
__device__ __forceinline__ int vld(const int *p) { return *reinterpret_cast<const volatile int *>(p); }
__device__ __forceinline__ float wrapf(float a) {
  a = fmodf(a + kPi, kTwoPi);
  if (a < 0.f) a += kTwoPi;
  return a - kPi;
}
__device__ __forceinline__ float so2d(float a, float b) {   // dynobench::so2_distance
  float d = fabsf(a - b);
  return d > kPi ? kTwoPi - d : d;
}
__device__ __forceinline__ float jdist(float ax, float ay, float ath, float av, float aw, float bx,
                                       float by, float bth, float bv, float bw) {
  return c_p.wd0 * hypotf(ax - bx, ay - by) + c_p.wd1 * so2d(ath, bth) + c_p.wd2 * fabsf(av - bv) +
         c_p.wd3 * fabsf(aw - bw);
}
__device__ __forceinline__ float lbt(float ax, float ay, float ath, float bx, float by, float bth) {
  return fmaxf(hypotf(ax - bx, ay - by) / c_p.vmax_abs, so2d(ath, bth) / c_p.w_max);
}
__device__ __forceinline__ float sdf_at(float x, float y) {
  return tex2D<float>(c_p.sdf_tex, (x - c_p.lo0) / c_p.sdf_res + 0.5f,
                      (y - c_p.lo1) / c_p.sdf_res + 0.5f);
}
// 基元的標準形式狀態 -> 世界座標 (SE(2): 旋轉 + 平移; 平移模式: 只平移). 航向不 wrap.
__device__ __forceinline__ void to_world(float nx, float ny, float nth, float c, float s, bool rot, float px,
                                         float py, float pth, float &wx, float &wy, float &wth) {
  if (rot) {
    wx = nx + c * px - s * py;
    wy = ny + s * px + c * py;
    wth = nth + pth;
  } else {
    wx = nx + px;
    wy = ny + py;
    wth = pth;
  }
}
__device__ __forceinline__ unsigned ordf(float f) {   // float -> 可以用無號整數比大小的位元
  unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// 車體長方形 (中心 x, y, 朝向 c/s) 和軸對齊方塊 o = (cx, cy, hx, hy) 是否相交 (分離軸定理)
__device__ __forceinline__ bool rect_hits_box(float x, float y, float c, float s, float4 o, float hl,
                                              float hw) {
  const float dx = o.x - x, dy = o.y - y, ac = fabsf(c), as = fabsf(s);
  if (fabsf(dx) > o.z + ac * hl + as * hw) return false;
  if (fabsf(dy) > o.w + as * hl + ac * hw) return false;
  if (fabsf(dx * c + dy * s) > hl + o.z * ac + o.w * as) return false;
  if (fabsf(-dx * s + dy * c) > hw + o.z * as + o.w * ac) return false;
  return true;
}
template <bool CONST_OBS>
__device__ bool rect_hits(float x, float y, float th, const float4 *gobs, int n, float hl, float hw) {
  float s, c;
  sincosf(th, &s, &c);
  for (int j = 0; j < n; ++j) {
    const float4 o = CONST_OBS ? c_obs[j] : __ldg(gobs + j);
    if (rect_hits_box(x, y, c, s, o, hl, hw)) return true;
  }
  return false;
}
// 粗篩版 (同 cpu_planner.cpp 的 rect_hits): 車體外框蓋到的均勻格裡的方塊才做 SAT, 判斷式和上面相同, 結果不變
__device__ __forceinline__ int og_cell(float x, float lo, int n) {
  return min(max(int(floorf((x - lo) / c_p.og)), 0), n - 1);
}
__device__ bool rect_hits_grid(float x, float y, float th, const float4 *gobs, const int *gs, const int *gi,
                               float hl, float hw) {
  float s, c;
  sincosf(th, &s, &c);
  const float ac = fabsf(c), as = fabsf(s);
  const float ex = ac * hl + as * hw, ey = as * hl + ac * hw;
  const int i0 = og_cell(x - ex, c_p.lo0, c_p.ogx), i1 = og_cell(x + ex, c_p.lo0, c_p.ogx);
  const int j0 = og_cell(y - ey, c_p.lo1, c_p.ogy), j1 = og_cell(y + ey, c_p.lo1, c_p.ogy);
  for (int i = i0; i <= i1; ++i)
    for (int j = j0; j <= j1; ++j) {
      const int cc = i * c_p.ogy + j, k1 = __ldg(gs + cc + 1);
      for (int k = __ldg(gs + cc); k < k1; ++k)
        if (rect_hits_box(x, y, c, s, __ldg(gobs + __ldg(gi + k)), hl, hw)) return true;
    }
  return false;
}
// 搜尋中的方塊碰撞 (驗證 kernel 仍用全部方塊的版本)
template <bool CONST_OBS>
__device__ __forceinline__ bool obs_hit(float x, float y, float th, const DevLib &lb) {
  return c_p.obs_grid ? rect_hits_grid(x, y, th, lb.obs, lb.og_start, lb.og_items, c_p.half_len, c_p.half_wid)
                      : rect_hits<CONST_OBS>(x, y, th, lb.obs, c_p.n_obs, c_p.half_len, c_p.half_wid);
}
__device__ __forceinline__ void cell_of(float x, float y, float th, int &ix, int &iy, int &ik) {
  ix = min(max(int(floorf((x - c_p.lo0) / c_p.cell_xy)), 0), c_p.ncx - 1);
  iy = min(max(int(floorf((y - c_p.lo1) / c_p.cell_xy)), 0), c_p.ncy - 1);
  ik = min(max(int(floorf((wrapf(th) + kPi) / kTwoPi * c_p.nct)), 0), c_p.nct - 1);
}
__device__ __forceinline__ int cell_id(int ix, int iy, int ik) {
  return (ix * c_p.ncy + iy) * c_p.nct + ik;
}
// 單一 thread 版的啟發函數 (只用在起點)
__device__ float heur_serial(float x, float y, float th, float v, float w, const DevLib &lb) {
  float h = lbt(x, y, th, c_p.goal[0], c_p.goal[1], c_p.goal[2]);
  if (c_p.heuristic == 1) {
    float best = 1e8f;
    for (int k = 0; k < c_p.n_heu; ++k) {
      const float d = c_p.wd0 * hypotf(x - lb.hx[k], y - lb.hy[k]) + c_p.wd1 * so2d(th, lb.hth[k]) +
                      c_p.wd2 * fabsf(v - lb.hv[k]) + c_p.wd3 * fabsf(w - lb.hw[k]);
      if (d <= c_p.connect_radius_h) best = fminf(best, lb.hd[k] + lbt(lb.hx[k], lb.hy[k], lb.hth[k], x, y, th));
    }
    h = fmaxf(h, best);
  }
  return h * c_p.weight_heuristic;
}

// ---------------------------------------------------------------- 距離場
__global__ void k_build_sdf(int nx, int ny, float lo0, float lo1, float res, const float4 *obs,
                            int n_obs, float *out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= nx || j >= ny) return;
  const float x = lo0 + i * res, y = lo1 + j * res;
  float d = 10.f;
  for (int k = 0; k < n_obs; ++k) {
    const float4 o = __ldg(obs + k);
    d = fminf(d, hypotf(fmaxf(fabsf(x - o.x) - o.z, 0.f), fmaxf(fabsf(y - o.y) - o.w, 0.f)));
  }
  out[j * nx + i] = d;
}

// ---------------------------------------------------------------- 搜尋 kernel
__global__ void k_insert_start(DevLib lb, DevNodes nd, float x, float y, float th, float v, float w) {
  nd.x[0] = x; nd.y[0] = y; nd.th[0] = th; nd.v[0] = v; nd.w[0] = w;
  nd.g[0] = 0.f;
  nd.h[0] = heur_serial(x, y, th, c_p.heu_zero_vel ? 0.f : v, c_p.heu_zero_vel ? 0.f : w, lb);
  nd.parent[0] = -1; nd.prim[0] = -1; nd.inter[0] = -1; nd.open[0] = 1;
  if (nd.full) nd.full[0] = 0;
  int ix, iy, ik;
  cell_of(x, y, th, ix, iy, ik);
  nd.next[0] = atomicExch(&nd.head[cell_id(ix, iy, ik)], 0);
}

__global__ void k_keys(int n, DevNodes nd, unsigned long long *keys, int *vals) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned long long k = kNoKey;
  if (nd.open[i]) {
    const float g = nd.g[i];
    k = (static_cast<unsigned long long>(ordf(g + nd.h[i])) << 32) | ordf(-g);
  }
  keys[i] = k;
  vals[i] = i;
}

__global__ void k_pop(int n_nodes, int batch, const unsigned long long *keys, const int *vals,
                      DevNodes nd, DevRound rd) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch) return;
  int id = -1;
  if (i < n_nodes && keys[i] != kNoKey) {
    id = vals[i];
    nd.open[id] = 0;
    atomicAdd(&rd.status[S_POPPED], 1);
    const float d = jdist(nd.x[id], nd.y[id], nd.th[id], nd.v[id], nd.w[id], c_p.goal[0], c_p.goal[1],
                          c_p.goal[2], c_p.goal[3], c_p.goal[4]);
    if (d < c_p.goal_tol) atomicMin(&rd.status[S_GOAL], i);
  }
  rd.pop[i] = id;
}

// 篩第 b 個取出節點的候選; 整個 block (kFilterThreads 個 thread) 一起呼叫
constexpr int kFilterThreads = 256;
__device__ __forceinline__ void filter_node(int b, DevLib lb, DevNodes nd, DevRound rd) {
  typedef cub::BlockScan<int, kFilterThreads> BlockScan;
  __shared__ typename BlockScan::TempStorage scan_tmp;
  __shared__ int s_bstart[(2 * kMaxBinNb + 1) * (2 * kMaxBinNb + 1)];
  __shared__ int s_bpre[(2 * kMaxBinNb + 1) * (2 * kMaxBinNb + 1) + 1];
  __shared__ int s_nb;

  const int tid = threadIdx.x, id = rd.pop[b];
  const float x = nd.x[id], y = nd.y[id], th = nd.th[id], v = nd.v[id], w = nd.w[id];
  int *out = rd.cand + static_cast<size_t>(b) * c_p.N;

  int total = c_p.N;
  if (c_p.bins) {
    if (tid == 0) {
      const int iv0 = __float2int_rn(v / c_p.bin_dv), iw0 = __float2int_rn(w / c_p.bin_dw);
      int nb = 0;
      s_bpre[0] = 0;
      for (int a = -c_p.bin_neighbors; a <= c_p.bin_neighbors; ++a)
        for (int c = -c_p.bin_neighbors; c <= c_p.bin_neighbors; ++c) {
          const int iv = iv0 + a - c_p.bin_iv0, iw = iw0 + c - c_p.bin_iw0;
          if (iv < 0 || iv >= c_p.bin_niv || iw < 0 || iw >= c_p.bin_niw) continue;
          const int bi = iv * c_p.bin_niw + iw;
          s_bstart[nb] = lb.bin_start[bi];
          s_bpre[nb + 1] = s_bpre[nb] + lb.bin_count[bi];
          ++nb;
        }
      s_nb = nb;
    }
    __syncthreads();
    total = s_bpre[s_nb];
  }

  // 每個 thread 篩一條基元, 依順序壓緊 (stream compaction)
  int base = 0;
  for (int t0 = 0; t0 < total; t0 += kFilterThreads) {
    const int k = t0 + tid;
    int flag = 0, p = -1;
    if (k < total) {
      if (c_p.bins) {
        int q = 0;
        while (s_bpre[q + 1] <= k) ++q;
        p = lb.bin_items[s_bstart[q] + (k - s_bpre[q])];
      } else {
        p = k;
      }
      if (lb.enabled[p]) {
        float d = c_p.wd2 * fabsf(v - lb.start_v[p]) + c_p.wd3 * fabsf(w - lb.start_w[p]);
        if (!lb.rot[p]) d += c_p.wd1 * so2d(th, lb.start_th[p]);
        flag = d <= c_p.r_expand;
      }
    }
    int off, agg;
    BlockScan(scan_tmp).ExclusiveSum(flag, off, agg);
    if (flag) out[base + off] = p;
    __syncthreads();
    base += agg;
  }
  int cnt = base;
  if (tid == 0) rd.cand_pre[b] = cnt;

  // 碰撞檢查前截斷: K 由節點的 SDF 決定, 依「終點的 clearance + 往終點前進的距離」取前 K 條
  if (c_p.k_narrow > 0 && cnt > 0 && !(c_p.topk_fb && nd.full[id])) {
    const float d0 = sdf_at(x, y);
    const float tt = fminf(fmaxf((d0 - c_p.d_narrow) / (c_p.d_open - c_p.d_narrow), 0.f), 1.f);
    const int K = int(lroundf((1.f - tt) * c_p.k_narrow + tt * c_p.k_open));
    if (K < cnt) {
      float *sc = rd.score + static_cast<size_t>(b) * c_p.N;
      int *keep = rd.keep + static_cast<size_t>(b) * c_p.N;
      const float gx = c_p.goal[0], gy = c_p.goal[1], dg0 = hypotf(x - gx, y - gy);
      float s, c;
      sincosf(th, &s, &c);
      for (int k = tid; k < cnt; k += kFilterThreads) {
        const int p = out[k], e = p * c_p.L + lb.len[p] - 1;
        const bool rr = lb.rot[p];
        float ex, ey, eth;
        to_world(x, y, th, c, s, rr, lb.sx[e], lb.sy[e], lb.sth[e], ex, ey, eth);
        const float clear = fminf(sdf_at(ex, ey), c_p.clearance_cap);
        sc[k] = clear + c_p.w_progress * (dg0 - hypotf(ex - gx, ey - gy));
      }
      __syncthreads();
      if (!c_p.topk_select) {   // 舊版: 每條和全部比, 名次 = 分數比自己高 (同分則編號比自己小) 的條數
        for (int k = tid; k < cnt; k += kFilterThreads) {
          const float sk = sc[k];
          int r = 0;
          for (int j = 0; j < cnt; ++j) {
            const float sj = sc[j];
            r += (sj > sk) || (sj == sk && j < k);
          }
          keep[k] = r < K;
        }
        __syncthreads();
        base = 0;
        for (int t0 = 0; t0 < cnt; t0 += kFilterThreads) {
          const int k = t0 + tid;
          const int flag = k < cnt ? keep[k] : 0;
          const int p = k < cnt ? out[k] : -1;
          int off, agg;
          BlockScan(scan_tmp).ExclusiveSum(flag, off, agg);
          if (flag) out[base + off] = p;
          __syncthreads();
          base += agg;
        }
        cnt = base;
      } else {
        // radix select (每次 4 位元, 8 次): 找第 K 大的分數 T 與要留幾條等於 T 的 (need);
        // 留下 分數 > T 的全部 + 等於 T 的裡面編號最小的 need 條 = 舊版名次 < K 的同一組, 順序不變
        __shared__ int s_hist[16];
        __shared__ unsigned s_prefix;
        __shared__ int s_need;
        auto key = [&](int k) { float v = sc[k]; if (v == 0.f) v = 0.f; return ordf(v); };   // -0 當成 +0 (同 float 比較)
        unsigned prefix = 0, mask = 0;
        if (tid == 0) s_need = K;
        for (int shift = 28; shift >= 0; shift -= 4) {
          if (tid < 16) s_hist[tid] = 0;
          __syncthreads();
          for (int k = tid; k < cnt; k += kFilterThreads) {
            const unsigned u = key(k);
            if ((u & mask) == prefix) atomicAdd(&s_hist[(u >> shift) & 15u], 1);
          }
          __syncthreads();
          if (tid == 0) {
            int need = s_need, d = 15;
            for (; d > 0 && s_hist[d] < need; --d) need -= s_hist[d];
            s_need = need;
            s_prefix = prefix | (unsigned(d) << shift);
          }
          __syncthreads();
          prefix = s_prefix;
          mask |= 15u << shift;
        }
        const unsigned T = prefix;
        const int need = s_need;
        base = 0;
        int tbase = 0;
        for (int t0 = 0; t0 < cnt; t0 += kFilterThreads) {
          const int k = t0 + tid;
          const unsigned u = k < cnt ? key(k) : 0u;
          const int eq = k < cnt && u == T;
          int toff, tagg;
          BlockScan(scan_tmp).ExclusiveSum(eq, toff, tagg);
          __syncthreads();
          const int flag = k < cnt && (u > T || (eq && tbase + toff < need));
          const int p = k < cnt ? out[k] : -1;
          int off, agg;
          BlockScan(scan_tmp).ExclusiveSum(flag, off, agg);
          __syncthreads();
          if (flag) out[base + off] = p;
          __syncthreads();
          base += agg;
          tbase += tagg;
        }
        cnt = base;
      }
    }
  }
  if (tid == 0) rd.cand_cnt[b] = cnt;
}
__global__ void __launch_bounds__(kFilterThreads) k_filter(DevLib lb, DevNodes nd, DevRound rd) {
  filter_node(blockIdx.x, lb, nd, rd);
}

// G = 每條候選用幾個 lane (32 = 一個 warp; 16 / 8 = 一個 warp 放 2 / 4 條, 給「基元多半比 32 步短」的情況).
// 同一條候選的 G 個 lane 是一組, 所有 warp 同步指令只用這組的 mask; SDF 照 32 段切 (每個 lane 走 32 / G 段), 結果和 G = 32 相同.
// 檢查第 e 條候選; 同一組的 G 個 lane 一起呼叫. eoff = 每個取出節點的候選起點 (前綴和)
// 接頭 jerk (--jerk_junction 1): 父節點進來的那條基元在用到的最後狀態 pte 的動作 u[pte-1], 和候選 p 的第一個動作 u[0]
__device__ __forceinline__ float junction_jerk(const DevLib &lb, const DevNodes &nd, int pid, int base, int len) {
  const int pp = nd.prim[pid];
  if (pp < 0 || len < 2) return 0.f;
  const int pte = nd.inter[pid] >= 0 ? nd.inter[pid] : lb.len[pp] - 1;
  if (pte < 1) return 0.f;
  const int a = pp * c_p.L + pte, b = base + 1;
  const float da = lb.ua[b] - lb.ua[a], db = lb.ub[b] - lb.ub[a];
  return (da * da + db * db) / c_p.dt;
}

template <bool CONST_OBS, int G>
__device__ __forceinline__ void eval_cand(int e, int n_popped, const int *eoff, DevLib lb, DevNodes nd,
                                          DevRound rd) {
  const int lane = threadIdx.x & (G - 1);
  const unsigned gm = G == 32 ? kFull : ((1u << G) - 1u) << (threadIdx.x & 31 & ~(G - 1));
  int lo = 0, hi = n_popped - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (eoff[mid] <= e) lo = mid; else hi = mid - 1;
  }
  const int b = lo, p = rd.cand[static_cast<size_t>(b) * c_p.N + (e - eoff[b])];
  const int pid = rd.pop[b];
  const float px = nd.x[pid], py = nd.y[pid], pth = nd.th[pid], pv = nd.v[pid];
  float s = 0.f, c = 1.f;
  const bool rr = lb.rot[p];
  if (rr) sincosf(pth, &s, &c);
  const int len = lb.len[p], base = p * c_p.L;

  // 邊界 (車體中心在地圖內) 與方塊碰撞: lane = 時間步
  bool bad = false;
  for (int t = lane; t < len; t += G) {
    float wx, wy, wth;
    to_world(px, py, pth, c, s, rr, lb.sx[base + t], lb.sy[base + t], lb.sth[base + t], wx, wy, wth);
    if (wx < c_p.lo0 || wx > c_p.hi0 || wy < c_p.lo1 || wy > c_p.hi1) bad = true;
    else if (c_p.collision == kCollisionBox &&
             obs_hit<CONST_OBS>(wx, wy, wth, lb))
      bad = true;
  }
  // Lipschitz SDF: 兩個圓各 16 段, 每段一段路徑, 量到距離 d 就跳過 d - 半徑 的路徑長
  if (c_p.collision != kCollisionBox && !__any_sync(gm, bad)) {
    const int d0 = lb.doff[p], D = lb.doff[p + 1] - d0, chunk = (D + 15) >> 4;
    for (int seg = lane; seg < 32 && !bad; seg += G) {
      const int circle = seg >> 4, sub = seg & 15;
      const float off = circle ? c_p.circ_off : -c_p.circ_off;
      const float *arc = circle ? lb.arc1 : lb.arc0;
      int i = sub * chunk;
      const int iend = min(D, i + chunk);
      while (i < iend) {
        float wx, wy, wth, cs, sn;
        to_world(px, py, pth, c, s, rr, lb.dx[d0 + i], lb.dy[d0 + i], lb.dth[d0 + i], wx, wy, wth);
        sincosf(wth, &sn, &cs);
        const float d = sdf_at(wx + off * cs, wy + off * sn);
        if (d < c_p.circ_r) { bad = true; break; }
        const float lim = arc[d0 + i] + (d - c_p.circ_r);
        ++i;
        while (i < iend && arc[d0 + i] <= lim) ++i;
      }
    }
    // hybrid: 圓的檢查沒過 (可能只是貼牆), 改用車體長方形逐狀態精確判斷
    if (c_p.collision == kCollisionHybrid && __any_sync(gm, bad)) {
      bad = false;
      for (int t = lane; t < len; t += G) {
        float wx, wy, wth;
        to_world(px, py, pth, c, s, rr, lb.sx[base + t], lb.sy[base + t], lb.sth[base + t], wx, wy, wth);
        if (obs_hit<CONST_OBS>(wx, wy, wth, lb)) bad = true;
      }
    }
  }
  if (__any_sync(gm, bad)) {
    if (lane == 0) rd.r_valid[e] = 0;
    return;
  }

  // 中途終點: 檢查 1/5 .. 4/5 處的狀態, 取第一個夠接近的
  int idx = -1;
  bool hit = false;
  if (lane < 4) {
    idx = int(float(lane + 1) / 5.f * float(len));
    if (idx < len) {
      const int q = base + idx;
      float wx, wy, wth;
      to_world(px, py, pth, c, s, rr, lb.sx[q], lb.sy[q], lb.sth[q], wx, wy, wth);
      hit = jdist(wx, wy, wrapf(wth), lb.sv[q], lb.sw[q], c_p.goal[0], c_p.goal[1], c_p.goal[2],
                  c_p.goal[3], c_p.goal[4]) <= c_p.goal_tol;
    }
  }
  const unsigned m = __ballot_sync(gm, hit) & gm;
  int chosen = -1;
  if (m) chosen = __shfl_sync(gm, idx, (__ffs(m) - 1) & (G - 1), G);
  const int te = chosen >= 0 ? chosen : len - 1, q = base + te;
  float cx, cy, cth;
  to_world(px, py, pth, c, s, rr, lb.sx[q], lb.sy[q], lb.sth[q], cx, cy, cth);
  cth = wrapf(cth);

  // 啟發函數
  float h = lbt(cx, cy, cth, c_p.goal[0], c_p.goal[1], c_p.goal[2]);
  if (c_p.heuristic == 1) {
    const float qv = c_p.heu_zero_vel ? 0.f : lb.sv[q], qw = c_p.heu_zero_vel ? 0.f : lb.sw[q];
    float best = 1e8f;
    for (int k = lane; k < c_p.n_heu; k += G) {
      const float d = c_p.wd0 * hypotf(cx - lb.hx[k], cy - lb.hy[k]) + c_p.wd1 * so2d(cth, lb.hth[k]) +
                      c_p.wd2 * fabsf(qv - lb.hv[k]) + c_p.wd3 * fabsf(qw - lb.hw[k]);
      if (d <= c_p.connect_radius_h)
        best = fminf(best, lb.hd[k] + lbt(lb.hx[k], lb.hy[k], lb.hth[k], cx, cy, cth));
    }
    for (int o = G / 2; o; o >>= 1) best = fminf(best, __shfl_xor_sync(gm, best, o, G));
    h = fmaxf(h, best);
  }

  if (lane == 0) {
    float cm = te * c_p.dt;
    if (c_p.w_jerk > 0.f) cm += c_p.w_jerk * (lb.jerk[q] + (c_p.jj ? junction_jerk(lb, nd, pid, base, len) : 0.f));
    if (c_p.w_rev > 0.f) cm += c_p.w_rev * lb.rev[q];
    if (c_p.w_turn > 0.f) cm += c_p.w_turn * lb.turn[q];
    if (c_p.w_gear > 0.f) {
      const int psign = fabsf(pv) > 0.05f ? (pv > 0.f ? 1 : -1) : 0, fi = lb.fs_idx[p];
      int gears = lb.gint[q];
      if (psign != 0 && fi >= 0 && fi <= te && lb.fs_sign[p] != psign) ++gears;
      cm += c_p.w_gear * gears;
    }
    float sx0, sy0, sth0;
    to_world(px, py, pth, c, s, rr, lb.sx[base], lb.sy[base], lb.sth[base], sx0, sy0, sth0);
    const float gap = lbt(px, py, pth, sx0, sy0, wrapf(sth0));
    rd.r_valid[e] = 1;
    rd.r_x[e] = cx; rd.r_y[e] = cy; rd.r_th[e] = cth;
    rd.r_v[e] = lb.sv[q]; rd.r_w[e] = lb.sw[q];
    rd.r_g[e] = nd.g[pid] + cm + c_p.cost_delta_factor * gap;
    rd.r_h[e] = h * c_p.weight_heuristic;
    rd.r_prim[e] = p; rd.r_parent[e] = pid; rd.r_inter[e] = chosen;
    atomicAdd(&rd.status[S_FREE], 1);
  }
}
template <bool CONST_OBS, int G>
__global__ void k_eval(int E, int n_popped, DevLib lb, DevNodes nd, DevRound rd) {
  const int e = (blockIdx.x * blockDim.x + threadIdx.x) / G;
  if (e < E) eval_cand<CONST_OBS, G>(e, n_popped, rd.eval_off, lb, nd, rd);
}

// 對照組 (--eval_map thread): 每條候選一個 thread, 一個 warp 同時檢查 32 條 (「每桶 32、一個 lane 一條基元」).
// 檢查內容和 k_eval 相同 (SDF 也照 k_eval 的 32 段切法逐段走), 所以搜尋結果一樣, 只差速度.
// 逐狀態的檢查讀時間優先的轉置陣列: 同一桶裡相鄰的候選讀相鄰的位址.
template <bool CONST_OBS>
__device__ __forceinline__ void eval_cand_thread(int e, int n_popped, const int *eoff, DevLib lb, DevNodes nd,
                                                 DevRound rd) {
  int lo = 0, hi = n_popped - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (eoff[mid] <= e) lo = mid; else hi = mid - 1;
  }
  const int b = lo, p = rd.cand[static_cast<size_t>(b) * c_p.N + (e - eoff[b])];
  const int pid = rd.pop[b];
  const float px = nd.x[pid], py = nd.y[pid], pth = nd.th[pid], pv = nd.v[pid];
  float s = 0.f, c = 1.f;
  const bool rr = lb.rot[p];
  if (rr) sincosf(pth, &s, &c);
  const int len = lb.len[p], base = p * c_p.L, r = lb.rank[p];

  bool bad = false;
  for (int t = 0; t < len && !bad; ++t) {
    const int k = t * c_p.N + r;
    float wx, wy, wth;
    to_world(px, py, pth, c, s, rr, lb.tsx[k], lb.tsy[k], lb.tsth[k], wx, wy, wth);
    if (wx < c_p.lo0 || wx > c_p.hi0 || wy < c_p.lo1 || wy > c_p.hi1) bad = true;
    else if (c_p.collision == kCollisionBox &&
             obs_hit<CONST_OBS>(wx, wy, wth, lb))
      bad = true;
  }
  if (!bad && c_p.collision != kCollisionBox) {
    const int d0 = lb.doff[p], D = lb.doff[p + 1] - d0, chunk = (D + 15) >> 4;
    for (int seg = 0; seg < 32 && !bad; ++seg) {
      const int circle = seg >> 4, sub = seg & 15;
      const float off = circle ? c_p.circ_off : -c_p.circ_off;
      const float *arc = circle ? lb.arc1 : lb.arc0;
      int i = sub * chunk;
      const int iend = min(D, i + chunk);
      while (i < iend) {
        float wx, wy, wth, cs, sn;
        to_world(px, py, pth, c, s, rr, lb.dx[d0 + i], lb.dy[d0 + i], lb.dth[d0 + i], wx, wy, wth);
        sincosf(wth, &sn, &cs);
        const float d = sdf_at(wx + off * cs, wy + off * sn);
        if (d < c_p.circ_r) { bad = true; break; }
        const float lim = arc[d0 + i] + (d - c_p.circ_r);
        ++i;
        while (i < iend && arc[d0 + i] <= lim) ++i;
      }
    }
    if (c_p.collision == kCollisionHybrid && bad) {
      bad = false;
      for (int t = 0; t < len && !bad; ++t) {
        const int k = t * c_p.N + r;
        float wx, wy, wth;
        to_world(px, py, pth, c, s, rr, lb.tsx[k], lb.tsy[k], lb.tsth[k], wx, wy, wth);
        if (obs_hit<CONST_OBS>(wx, wy, wth, lb)) bad = true;
      }
    }
  }
  if (bad) {
    rd.r_valid[e] = 0;
    return;
  }

  int chosen = -1;
  for (int j = 0; j < 4 && chosen < 0; ++j) {
    const int idx = int(float(j + 1) / 5.f * float(len));
    if (idx >= len) continue;
    const int q = base + idx;
    float wx, wy, wth;
    to_world(px, py, pth, c, s, rr, lb.sx[q], lb.sy[q], lb.sth[q], wx, wy, wth);
    if (jdist(wx, wy, wrapf(wth), lb.sv[q], lb.sw[q], c_p.goal[0], c_p.goal[1], c_p.goal[2], c_p.goal[3],
              c_p.goal[4]) <= c_p.goal_tol)
      chosen = idx;
  }
  const int te = chosen >= 0 ? chosen : len - 1, q = base + te;
  float cx, cy, cth;
  to_world(px, py, pth, c, s, rr, lb.sx[q], lb.sy[q], lb.sth[q], cx, cy, cth);
  cth = wrapf(cth);

  float h = lbt(cx, cy, cth, c_p.goal[0], c_p.goal[1], c_p.goal[2]);
  if (c_p.heuristic == 1) {
    const float qv = c_p.heu_zero_vel ? 0.f : lb.sv[q], qw = c_p.heu_zero_vel ? 0.f : lb.sw[q];
    float best = 1e8f;
    for (int k = 0; k < c_p.n_heu; ++k) {
      const float d = c_p.wd0 * hypotf(cx - lb.hx[k], cy - lb.hy[k]) + c_p.wd1 * so2d(cth, lb.hth[k]) +
                      c_p.wd2 * fabsf(qv - lb.hv[k]) + c_p.wd3 * fabsf(qw - lb.hw[k]);
      if (d <= c_p.connect_radius_h)
        best = fminf(best, lb.hd[k] + lbt(lb.hx[k], lb.hy[k], lb.hth[k], cx, cy, cth));
    }
    h = fmaxf(h, best);
  }

  float cm = te * c_p.dt;
  if (c_p.w_jerk > 0.f) cm += c_p.w_jerk * (lb.jerk[q] + (c_p.jj ? junction_jerk(lb, nd, pid, base, len) : 0.f));
  if (c_p.w_rev > 0.f) cm += c_p.w_rev * lb.rev[q];
  if (c_p.w_turn > 0.f) cm += c_p.w_turn * lb.turn[q];
  if (c_p.w_gear > 0.f) {
    const int psign = fabsf(pv) > 0.05f ? (pv > 0.f ? 1 : -1) : 0, fi = lb.fs_idx[p];
    int gears = lb.gint[q];
    if (psign != 0 && fi >= 0 && fi <= te && lb.fs_sign[p] != psign) ++gears;
    cm += c_p.w_gear * gears;
  }
  float sx0, sy0, sth0;
  to_world(px, py, pth, c, s, rr, lb.sx[base], lb.sy[base], lb.sth[base], sx0, sy0, sth0);
  const float gap = lbt(px, py, pth, sx0, sy0, wrapf(sth0));
  rd.r_valid[e] = 1;
  rd.r_x[e] = cx; rd.r_y[e] = cy; rd.r_th[e] = cth;
  rd.r_v[e] = lb.sv[q]; rd.r_w[e] = lb.sw[q];
  rd.r_g[e] = nd.g[pid] + cm + c_p.cost_delta_factor * gap;
  rd.r_h[e] = h * c_p.weight_heuristic;
  rd.r_prim[e] = p; rd.r_parent[e] = pid; rd.r_inter[e] = chosen;
  atomicAdd(&rd.status[S_FREE], 1);
}
template <bool CONST_OBS>
__global__ void k_eval_thread(int E, int n_popped, DevLib lb, DevNodes nd, DevRound rd) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < E) eval_cand_thread<CONST_OBS>(e, n_popped, rd.eval_off, lb, nd, rd);
}

// 和舊節點的精確半徑查詢: 每個子節點一個 warp, lane 0..26 各查 3x3x3 鄰格中的一格
__device__ __forceinline__ void dedup_old(int e, int lane, int n_nodes, int p_cap, DevNodes nd, DevRound rd) {
  if (!rd.r_valid[e]) return;
  const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e], v = rd.r_v[e], w = rd.r_w[e];
  const float g = rd.r_g[e];
  const bool chosen = rd.r_inter[e] >= 0;
  int ix, iy, ik;
  cell_of(x, y, th, ix, iy, ik);
  bool has = false;
  if (lane < 27) {
    const int cx = ix + lane % 3 - 1, cy = iy + (lane / 3) % 3 - 1, dk = lane / 9 - 1;
    int ck = -1;
    if (c_p.nct >= 3) ck = (ik + dk + c_p.nct) % c_p.nct;
    else if (dk + 1 < c_p.nct) ck = dk + 1;
    if (ck >= 0 && cx >= 0 && cx < c_p.ncx && cy >= 0 && cy < c_p.ncy) {
      for (int n = nd.head[cell_id(cx, cy, ck)]; n >= 0; n = nd.next[n]) {
        if (n >= n_nodes) continue;
        const float d = jdist(x, y, th, v, w, nd.x[n], nd.y[n], nd.th[n], nd.v[n], nd.w[n]);
        if (d > c_p.r_novel) continue;
        has = true;
        if (chosen) continue;   // 中途到終點的子節點一律新增, 不更新舊節點 (同 CPU)
        const float tent = g + lbt(x, y, th, nd.x[n], nd.y[n], nd.th[n]);
        if (tent < nd.g[n]) {
          const int k = atomicAdd(&rd.status[S_PROPS], 1);
          if (k < p_cap) {
            rd.prop_node[k] = n; rd.prop_e[k] = e; rd.prop_g[k] = tent;
            atomicMin(&nd.best[n], (static_cast<unsigned long long>(ordf(tent)) << 32) | unsigned(e));
          } else {
            atomicAdd(&rd.status[S_PROP_OVF], 1);
          }
        }
      }
    }
  }
  has = __any_sync(kFull, has);
  if (lane == 0) rd.r_hasold[e] = has;
}
__global__ void k_dedup_old(int E, int n_nodes, int p_cap, DevNodes nd, DevRound rd) {
  const int e = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (e < E) dedup_old(e, threadIdx.x & 31, n_nodes, p_cap, nd, rd);
}

// 同一輪的新節點候選之間: 記錄排在自己前面、距離 <= 去重半徑的那些
__device__ __forceinline__ void conflicts(int e, int lane, DevRound rd) {
  if (!rd.r_valid[e]) return;
  const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e], v = rd.r_v[e], w = rd.r_w[e];
  int cnt = 0;
  for (int j0 = 0; j0 < e; j0 += 32) {
    const int j = j0 + lane;
    bool cf = false;
    if (j < e && rd.r_valid[j] && (!rd.r_hasold[j] || rd.r_inter[j] >= 0))
      cf = jdist(x, y, th, v, w, rd.r_x[j], rd.r_y[j], rd.r_th[j], rd.r_v[j], rd.r_w[j]) <= c_p.r_novel;
    const unsigned m = __ballot_sync(kFull, cf);
    if (cf) {
      const int pos = cnt + __popc(m & ((1u << lane) - 1u));
      if (pos < kMaxConf) rd.conf[static_cast<size_t>(e) * kMaxConf + pos] = j;
    }
    cnt += __popc(m);
  }
  if (lane == 0) {
    rd.conf_cnt[e] = min(cnt, kMaxConf);
    if (cnt > kMaxConf) atomicAdd(&rd.status[S_CONF_OVF], 1);
  }
}
__global__ void k_conflicts(int E, DevRound rd) {
  const int e = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (e < E) conflicts(e, threadIdx.x & 31, rd);
}

// 依固定順序 (取出順序, 再依基元編號) 決定插入哪些新節點, 結果和 CPU 逐條處理相同 (單一 thread)
__device__ __forceinline__ void resolve(int E, int n_nodes, DevRound rd) {
  int a = 0, upd = 0;
  for (int e = 0; e < E; ++e) {
    if (!rd.r_valid[e]) { rd.r_accept[e] = 0; continue; }
    const bool chosen = rd.r_inter[e] >= 0;
    const int nc = rd.conf_cnt[e];
    const int *cf = rd.conf + static_cast<size_t>(e) * kMaxConf;
    bool any_acc = false;
    for (int k = 0; k < nc && !any_acc; ++k) any_acc = rd.r_accept[cf[k]];
    const bool accept = chosen || (!rd.r_hasold[e] && !any_acc);
    if (!accept) {
      // 不是新的: 看能不能讓這一輪已插入的近鄰變便宜
      const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e], g = rd.r_g[e];
      for (int k = 0; k < nc; ++k) {
        const int j = cf[k];
        if (!rd.r_accept[j]) continue;
        const float tent = g + lbt(x, y, th, rd.r_x[j], rd.r_y[j], rd.r_th[j]);
        if (tent < rd.r_g[j]) {
          rd.r_g[j] = tent; rd.r_parent[j] = rd.r_parent[e]; rd.r_prim[j] = rd.r_prim[e];
          rd.r_inter[j] = -1;
          ++upd;
        }
      }
    }
    rd.r_accept[e] = accept;
    if (accept) rd.r_newid[e] = n_nodes + a++;
  }
  rd.status[S_NEW] = a;
  rd.status[S_UPD_NEW] = upd;
}
__global__ void k_resolve(int E, int n_nodes, DevRound rd) { resolve(E, n_nodes, rd); }

// 平行版 (結果和上面逐條處理完全相同). r_accept: -1 = 還沒決定, 0 = 不插入, 1 = 插入.
// 第 e 條只看排在它前面的近鄰 conf[e], 所以「前面的近鄰都決定了」就能決定自己:
//   有近鄰插入 -> 不插入; 近鄰全部不插入 -> 插入. 每回合至少決定還沒決定的裡面編號最小的那條, 重複到全部決定.
// 不插入的再拿自己的 g 去更新插入的近鄰: 每個近鄰用 atomicMin 留 (g 最小, 編號最小) 的那條, 等於逐條處理時最後留下的.
__device__ __forceinline__ void resolve_init(int e, DevRound rd) {
  rd.r_accept[e] = !rd.r_valid[e] ? 0 : rd.r_inter[e] >= 0 ? 1 : rd.r_hasold[e] ? 0 : -1;
  rd.r_best[e] = kNoKey;
}
__device__ __forceinline__ void resolve_pass(int e, DevRound rd, int *undecided) {
  if (vld(rd.r_accept + e) != -1) return;
  const int nc = rd.conf_cnt[e];
  const int *cf = rd.conf + static_cast<size_t>(e) * kMaxConf;
  bool all_rej = true;
  for (int k = 0; k < nc; ++k) {
    const int a = vld(rd.r_accept + cf[k]);
    if (a == 1) { rd.r_accept[e] = 0; return; }
    all_rej &= a == 0;
  }
  if (all_rej) rd.r_accept[e] = 1;
  else atomicAdd(undecided, 1);
}
__device__ __forceinline__ void resolve_propose(int e, DevRound rd) {
  if (!rd.r_valid[e] || rd.r_accept[e]) return;
  const int nc = rd.conf_cnt[e];
  const int *cf = rd.conf + static_cast<size_t>(e) * kMaxConf;
  const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e], g = rd.r_g[e];
  for (int k = 0; k < nc; ++k) {
    const int j = cf[k];
    if (rd.r_accept[j] != 1) continue;
    const float tent = g + lbt(x, y, th, rd.r_x[j], rd.r_y[j], rd.r_th[j]);
    if (tent < rd.r_g[j]) atomicMin(&rd.r_best[j], (static_cast<unsigned long long>(ordf(tent)) << 32) | unsigned(e));
  }
}
__device__ __forceinline__ void resolve_apply(int j, DevRound rd) {
  const unsigned long long b = rd.r_best[j];
  if (b == kNoKey) return;
  const int e = int(b & 0xffffffffu);
  rd.r_g[j] = rd.r_g[e] + lbt(rd.r_x[e], rd.r_y[e], rd.r_th[e], rd.r_x[j], rd.r_y[j], rd.r_th[j]);
  rd.r_parent[j] = rd.r_parent[e]; rd.r_prim[j] = rd.r_prim[e]; rd.r_inter[j] = -1;
  atomicAdd(&rd.status[S_UPD_NEW], 1);   // 平行版: 每個被更新的新節點算一次 (逐條版會把同一個節點的多次更新都算進去)
}

__device__ __forceinline__ void apply_old(int k, DevNodes nd, DevRound rd) {
  const int n = rd.prop_node[k], e = rd.prop_e[k];
  const float g = rd.prop_g[k];
  if (nd.best[n] == ((static_cast<unsigned long long>(ordf(g)) << 32) | unsigned(e))) {
    nd.g[n] = g; nd.parent[n] = rd.r_parent[e]; nd.prim[n] = rd.r_prim[e]; nd.inter[n] = -1;
    nd.open[n] = 1;
    if (nd.full) nd.full[n] = 0;   // 有退路的截斷: g 變好 -> 照原本重新展開 (截斷), 不再延後
    atomicAdd(&rd.status[S_UPD_OLD], 1);
  }
}
__global__ void k_apply_old(int P, DevNodes nd, DevRound rd) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < P) apply_old(k, nd, rd);
}
__global__ void k_reset_best(int P, DevNodes nd, DevRound rd) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < P) nd.best[rd.prop_node[k]] = kNoKey;
}

__device__ __forceinline__ void insert_node(int e, int max_nodes, DevNodes nd, DevRound rd) {
  if (!rd.r_valid[e] || !rd.r_accept[e]) return;
  const int id = rd.r_newid[e];
  if (id >= max_nodes) { atomicAdd(&rd.status[S_POOL_OVF], 1); return; }
  const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e];
  nd.x[id] = x; nd.y[id] = y; nd.th[id] = th; nd.v[id] = rd.r_v[e]; nd.w[id] = rd.r_w[e];
  nd.g[id] = rd.r_g[e]; nd.h[id] = rd.r_h[e];
  nd.parent[id] = rd.r_parent[e]; nd.prim[id] = rd.r_prim[e]; nd.inter[id] = rd.r_inter[e];
  nd.open[id] = 1;
  nd.best[id] = kNoKey;
  if (nd.full) nd.full[id] = 0;
  int ix, iy, ik;
  cell_of(x, y, th, ix, iy, ik);
  nd.next[id] = atomicExch(&nd.head[cell_id(ix, iy, ik)], id);
}
__global__ void k_insert(int E, int max_nodes, DevNodes nd, DevRound rd) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < E) insert_node(e, max_nodes, nd, rd);
}

// ---------------------------------------------------------------- 全 GPU 搜尋 (--loop device, 預設)
// 整個搜尋只開一個常駐 kernel (cooperative launch), 每個階段之間用 grid.sync() 等全部 block, 中間不回 CPU.
// 每輪 8 個階段 (S1..S8, 見 k_search), 計數器放在 GPU 記憶體 (兩份輪流用), 每個 thread 自己讀;
// 取 f 最小的 batch 個節點改成 GPU 內選前 32 名 (每個 warp 留前 32 → 每個 block 合併 → block 0 合併),
// 順序規則和 CUB 排序相同 (f 小, g 大, 編號小), 所以每輪取出的節點和 --loop host 完全相同.
constexpr int kSearchThreads = kFilterThreads;   // filter_node 需要整個 block 256 個 thread
#ifndef GDB_SEARCH_MIN_BLOCKS
#define GDB_SEARCH_MIN_BLOCKS 5   // 每個 SM 至少放幾個 block: 暫存器限制到 48 個, 換取更多 warp 隱藏延遲 (GTX 1060 上 1 / 3 / 4 / 5 / 6 試過, 5 最平均)
#endif
constexpr int kSearchWarps = kSearchThreads / 32;
constexpr float kDeferF = 1e6f;   // 有退路的截斷: 延後節點的 f 加上這個 (f 是秒數, 遠小於它)

struct KV {   // 排序鍵 (f, -g) + 節點編號
  unsigned long long k;
  int id;
};
__device__ __forceinline__ bool kv_less(const KV &a, const KV &b) {
  return a.k < b.k || (a.k == b.k && a.id < b.id);
}
__device__ __forceinline__ KV kv_shfl(const KV &v, int src) {
  return {__shfl_sync(kFull, v.k, src), __shfl_sync(kFull, v.id, src)};
}
__device__ __forceinline__ KV kv_shfl_xor(const KV &v, int m) {
  return {__shfl_xor_sync(kFull, v.k, m), __shfl_xor_sync(kFull, v.id, m)};
}
// warp 內 32 個元素由小到大排 (bitonic sort, lane i 拿第 i 小)
__device__ __forceinline__ KV kv_sort32(KV v, int lane) {
  for (int k = 2; k <= 32; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      const KV o = kv_shfl_xor(v, j);
      const bool keep_min = ((lane & j) == 0) == ((lane & k) == 0);
      if (kv_less(o, v) == keep_min) v = o;
    }
  return v;
}
// a、b 都已由小到大排好 (lane i = 第 i 小): 回傳兩串合起來最小的 32 個, 一樣由小到大
__device__ __forceinline__ KV kv_merge32(KV a, KV b, int lane) {
  const KV br = kv_shfl(b, 31 - lane);
  KV v = kv_less(br, a) ? br : a;   // 兩串前 32 小, 排成 bitonic
  for (int j = 16; j > 0; j >>= 1) {
    const KV o = kv_shfl_xor(v, j);
    if (kv_less(o, v) == ((lane & j) == 0)) v = o;
  }
  return v;
}

// --conf_hash: 同一輪新節點之間的近鄰 (同 conflicts 的定義: 排在前面、可插入、距離 <= 去重半徑) 改用雜湊格:
// lane 0..26 各走 3x3x3 鄰格中的一格 (同 dedup_old), 每次每個 lane 交出下一個符合的, warp 合併留編號最小的 32 個 (= 舊版的前 32 個)
__device__ __forceinline__ void conflicts_hash(int e, int lane, DevRound rd) {
  if (!rd.r_valid[e]) return;
  const float x = rd.r_x[e], y = rd.r_y[e], th = rd.r_th[e], v = rd.r_v[e], w = rd.r_w[e];
  int ix, iy, ik;
  cell_of(x, y, th, ix, iy, ik);
  int n = -1;
  if (lane < 27) {
    const int cx = ix + lane % 3 - 1, cy = iy + (lane / 3) % 3 - 1, dk = lane / 9 - 1;
    int ck = -1;
    if (c_p.nct >= 3) ck = (ik + dk + c_p.nct) % c_p.nct;
    else if (dk + 1 < c_p.nct) ck = dk + 1;
    if (ck >= 0 && cx >= 0 && cx < c_p.ncx && cy >= 0 && cy < c_p.ncy) n = rd.rhead[cell_id(cx, cy, ck)];
  }
  auto next_match = [&](int &n) {   // 這個 lane 的格裡下一個符合的 (沒有 = INT_MAX)
    while (n >= 0) {
      const int j = n;
      n = rd.rnext[j];
      if (j < e && (!rd.r_hasold[j] || rd.r_inter[j] >= 0) &&
          jdist(x, y, th, v, w, rd.r_x[j], rd.r_y[j], rd.r_th[j], rd.r_v[j], rd.r_w[j]) <= c_p.r_novel)
        return j;
    }
    return INT_MAX;
  };
  // 決定插入只看近鄰的集合 (有沒有插入的、atomicMin 更新), 和順序無關: 先照找到的順序寫
  int *out = rd.conf + static_cast<size_t>(e) * kMaxConf;
  const int n0 = n;
  int cnt = 0;
  for (;;) {
    const int c = next_match(n);
    const unsigned m = __ballot_sync(kFull, c != INT_MAX);
    if (!m) break;
    if (c != INT_MAX) {
      const int pos = cnt + __popc(m & ((1u << lane) - 1u));
      if (pos < kMaxConf) out[pos] = c;
    }
    cnt += __popc(m);
  }
  if (cnt > kMaxConf) {   // 超過上限: 重走一次, warp 合併留編號最小的 32 個 (= 舊版兩兩比較的前 32 個)
    const KV none{kNoKey, INT_MAX};
    KV best = none;
    n = n0;
    for (;;) {
      const int c = next_match(n);
      if (!__any_sync(kFull, c != INT_MAX)) break;
      const KV kv = c != INT_MAX ? KV{static_cast<unsigned long long>(c), 0} : none;
      best = kv_merge32(best, kv_sort32(kv, lane), lane);
    }
    out[lane] = int(best.k);
  }
  if (lane == 0) {
    rd.conf_cnt[e] = min(cnt, kMaxConf);
    if (cnt > kMaxConf) atomicAdd(&rd.status[S_CONF_OVF], 1);
  }
}

struct SearchCtl {
  int batch, max_nodes, p_cap, e_cap, path_cap;
  int par_resolve;          // 1 = 平行決定插入 (預設), 0 = 控制 thread 逐條處理 (同 --loop host)
  long long max_expands;
  unsigned long long time_limit_ns;
  unsigned long long *bk;   // 每個 block 的前 32 名 (鍵)
  int *bid;                 // 每個 block 的前 32 名 (節點編號)
  long long *out;           // 結果, 見 enum O_*
  float *path_s;            // 解路徑 (終點 -> 起點), 每個節點 5 個狀態
  int *path_prim, *path_inter;
  // 除錯 / 講解用 (環境變數 GDB_ROUNDS): 每輪的計數 (kTrF 個欄位)、取出的節點、第 0 輪 (展開起點) 每條候選的結果
  long long *tr;            // nullptr = 不記
  int *tr_pop, *tr_e0;
  float *tr_xy0;
  int tr_cap, tr_cap_e;
};
enum { T_NODES = 0, T_POPPED, T_PRE, T_E, T_FREE, T_P, T_UPD_OLD, T_NEW, T_UPD_NEW, T_PASSES, T_GOAL, T_TIME, kTrF };
enum { O_STATUS = 0, O_GOAL, O_NODES, O_PATH_LEN, O_COST, O_EXPANDS, O_ROUNDS, O_CAND, O_CHECKED, O_PAD32, O_FREE,
       O_INSERTED, O_UPDATED, O_PROP_OVF, O_CONF_OVF, O_T_SELECT, O_T_FILTER, O_T_EVAL, O_T_DEDUP, O_T_RESOLVE,
       O_RES_PASSES, O_TR_ROUNDS, O_FALLBACK, O_DEFER, O_T_DOLD, O_T_CONF, O_T_INS, O_COUNT };
constexpr int kStatusECap = 5;   // O_STATUS: 候選數超過暫存容量 (主機端丟例外)

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// MAP: 0 = 每條候選一個 warp, 1 = 一個 thread, 2 / 3 = 16 / 8 個 lane (同 --eval_map)
template <bool CONST_OBS, int MAP>
__global__ void __launch_bounds__(kSearchThreads, GDB_SEARCH_MIN_BLOCKS) k_search(DevLib lb, DevNodes nd, DevRound rd0, SearchCtl ctl) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();
  __shared__ unsigned long long s_k[kSearchWarps * 32];
  __shared__ int s_id[kSearchWarps * 32];
  __shared__ int s_off[33];
  const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
  const int gtid = blockIdx.x * blockDim.x + threadIdx.x, gthreads = gridDim.x * blockDim.x;
  const int gwarp = gtid >> 5, gwarps = gthreads >> 5;
  const bool ctrl = gtid == 0;   // 控制 thread: 統計、計時、停止條件 (也照常做每個階段的工作)
  const KV none{kNoKey, INT_MAX};

  long long expands = 0, rounds = 0, cand = 0, checked = 0, pad32 = 0, nfree = 0, inserted = 0, updated = 0,
            prop_ovf = 0, conf_ovf = 0, fallbacks = 0, deferred = 0;
  unsigned long long t_sel = 0, t_fil = 0, t_ev = 0, t_ded = 0, t_res = 0, t_dold = 0, t_conf = 0, t_ins = 0;
  long long res_passes = 0;
  typedef cub::BlockScan<int, kSearchThreads> BlockScan;
  __shared__ typename BlockScan::TempStorage s_scan;
  __shared__ int s_cnt;
  __shared__ int s_und;   // 一個 block 決定插入: 這回合還沒決定的數量
  const unsigned long long t0 = ctrl ? gtimer() : 0;
  unsigned long long tl = t0;
  auto lap = [&](unsigned long long &acc) {   // 控制 thread 在 grid.sync 之後記下這一段的時間
    if (ctrl) { const unsigned long long t = gtimer(); acc += t - tl; tl = t; }
  };

  int n_nodes = 1, prev_p = 0, result = kEmptyQueue, goal_id = -1;
  int prev_e = 0, tr_n = 0;   // GDB_ROUNDS
  long long passes_r = 0;
  for (int r = 0;; ++r) {
    DevRound rd = rd0, rp = rd0;
    rd.status = rd0.status + (r & 1) * S_COUNT;         // 這一輪的計數器
    rp.status = rd0.status + ((r + 1) & 1) * S_COUNT;   // 上一輪的 (也是下一輪的)

    // S1: 上一輪的收尾 (舊節點 best 重設、節點數、節點池) + 每個 warp 選前 32 名 -> 每個 block 合併
    if (r > 0) {
      for (int k = gtid; k < prev_p; k += gthreads) nd.best[rd.prop_node[k]] = kNoKey;
      const int n_new = vld(rp.status + S_NEW);
      if (ctl.tr && r - 1 < ctl.tr_cap) {   // 上一輪的計數; 第 0 輪 (展開起點) 另外記每條候選
        if (ctrl) {
          long long *t = ctl.tr + size_t(r - 1) * kTrF;
          t[T_FREE] = vld(rp.status + S_FREE); t[T_P] = prev_p; t[T_UPD_OLD] = vld(rp.status + S_UPD_OLD);
          t[T_NEW] = n_new; t[T_UPD_NEW] = vld(rp.status + S_UPD_NEW); t[T_PASSES] = passes_r;
          passes_r = 0;
        }
        if (r == 1)
          for (int e = gtid; e < min(prev_e, ctl.tr_cap_e); e += gthreads) {
            ctl.tr_e0[4 * e] = rd.cand[e];   // 第 0 輪只取出起點 (b = 0); 撞到的候選沒寫 r_prim, 所以從篩候選的結果拿
            ctl.tr_e0[4 * e + 1] = rd.r_valid[e];
            ctl.tr_e0[4 * e + 2] = rd.r_valid[e] ? rd.r_hasold[e] : 0; ctl.tr_e0[4 * e + 3] = rd.r_accept[e];
            ctl.tr_xy0[2 * e] = rd.r_x[e]; ctl.tr_xy0[2 * e + 1] = rd.r_y[e];
          }
      }
      if (ctrl) {
        nfree += vld(rp.status + S_FREE); inserted += n_new;
        updated += vld(rp.status + S_UPD_NEW) + vld(rp.status + S_UPD_OLD);
        prop_ovf += vld(rp.status + S_PROP_OVF); conf_ovf += vld(rp.status + S_CONF_OVF);
        fallbacks += vld(rp.status + S_FALLBACK); deferred += vld(rp.status + S_DEFER);
      }
      n_nodes += n_new;
      if (vld(rp.status + S_POOL_OVF) > 0 || n_nodes >= ctl.max_nodes) {
        n_nodes = min(n_nodes, ctl.max_nodes);
        result = kNodePoolFull;
        break;
      }
    }
    KV v = none;
    for (int base = gwarp * 32; base < n_nodes; base += gwarps * 32) {
      const int i = base + lane;
      KV c = none;
      if (i < n_nodes && nd.open[i]) {
        const float g = nd.g[i];
        const float f = g + nd.h[i] + (c_p.topk_fb && nd.full[i] == 2 ? kDeferF : 0.f);   // 延後的節點排在最後
        c = {(static_cast<unsigned long long>(ordf(f)) << 32) | ordf(-g), i};
      }
      const KV last = kv_shfl(v, 31);
      if (__any_sync(kFull, kv_less(c, last))) v = kv_merge32(v, kv_sort32(c, lane), lane);
    }
    s_k[threadIdx.x] = v.k; s_id[threadIdx.x] = v.id;
    __syncthreads();
    if (wib == 0) {
      for (int w = 1; w < kSearchWarps; ++w) v = kv_merge32(v, KV{s_k[w * 32 + lane], s_id[w * 32 + lane]}, lane);
      ctl.bk[blockIdx.x * 32 + lane] = v.k; ctl.bid[blockIdx.x * 32 + lane] = v.id;
    }
    grid.sync();

    // S2: block 0 合併所有 block 的前 32 名 -> 取出前 batch 個 (關掉 open, 檢查終點); 停止條件; 重設下一輪的計數器
    if (blockIdx.x == 0) {
      v = none;
      for (int b = wib; b < gridDim.x; b += kSearchWarps)
        v = kv_merge32(v, KV{ctl.bk[b * 32 + lane], ctl.bid[b * 32 + lane]}, lane);
      __syncthreads();
      s_k[threadIdx.x] = v.k; s_id[threadIdx.x] = v.id;
      __syncthreads();
      if (wib == 0) {
        for (int w = 1; w < kSearchWarps; ++w) v = kv_merge32(v, KV{s_k[w * 32 + lane], s_id[w * 32 + lane]}, lane);
        int stop = 0;
        if (ctrl) {
          if (expands >= ctl.max_expands) stop = kMaxExpands + 1;
          else if (gtimer() - t0 > ctl.time_limit_ns) stop = kMaxTime + 1;
        }
        stop = __shfl_sync(kFull, stop, 0);
        if (stop) {
          if (lane == 0) rd.status[S_STOP] = stop;
        } else {
          const bool take = lane < ctl.batch && v.k != kNoKey;
          const int id = take ? v.id : -1;
          bool hit = false;
          if (lane < ctl.batch) rd.pop[lane] = id;
          if (take) {
            nd.open[id] = 0;
            hit = jdist(nd.x[id], nd.y[id], nd.th[id], nd.v[id], nd.w[id], c_p.goal[0], c_p.goal[1], c_p.goal[2],
                        c_p.goal[3], c_p.goal[4]) < c_p.goal_tol;
          }
          const unsigned mt = __ballot_sync(kFull, take), mh = __ballot_sync(kFull, hit);
          if (lane == 0) {
            rd.status[S_POPPED] = __popc(mt);
            rd.status[S_GOAL] = mh ? __ffs(mh) - 1 : INT_MAX;
          }
        }
        if (lane == 0) {   // 上一輪的計數器在 S1 之後就沒人讀了
          for (int k = 0; k < S_COUNT; ++k) rp.status[k] = 0;
          rp.status[S_GOAL] = INT_MAX;
        }
      }
    }
    grid.sync();
    lap(t_sel);

    // S3: 每個 thread 讀同一份停止條件 (所以一起離開迴圈); 篩候選: 每個 block 一次做一個取出節點
    const int stop = vld(rd.status + S_STOP), n_popped = vld(rd.status + S_POPPED);
    const int gl = vld(rd.status + S_GOAL);
    if (ctl.tr && r < ctl.tr_cap && ctrl) {
      long long *t = ctl.tr + size_t(r) * kTrF;
      t[T_NODES] = n_nodes; t[T_POPPED] = stop ? 0 : n_popped; t[T_GOAL] = gl != INT_MAX ? gl : -1;
      t[T_TIME] = gtimer() - t0;
      for (int i = 0; i < n_popped && !stop; ++i) ctl.tr_pop[32 * r + i] = rd.pop[i];
      tr_n = r + 1;
    }
    if (stop) { result = stop - 1; break; }
    if (n_popped == 0) { result = kEmptyQueue; break; }
    expands += n_popped;
    if (gl != INT_MAX) { goal_id = rd.pop[gl]; result = kSolved; break; }
    ++rounds;
    for (int b = blockIdx.x; b < n_popped; b += gridDim.x) {
      filter_node(b, lb, nd, rd);
      __syncthreads();
    }
    grid.sync();
    lap(t_fil);

    // S4: 每個 block 自己算候選起點 (前綴和, 放 shared memory), 然後檢查候選
    if (wib == 0) {
      const int c = lane < n_popped ? rd.cand_cnt[lane] : 0;
      int s = c;
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, s, o);
        if (lane >= o) s += t;
      }
      s_off[lane + 1] = s;
      if (lane == 0) s_off[0] = 0;
      int pre = lane < n_popped ? rd.cand_pre[lane] : 0, pd = (c + 31) / 32 * 32;
      for (int o = 16; o; o >>= 1) { pre += __shfl_xor_sync(kFull, pre, o); pd += __shfl_xor_sync(kFull, pd, o); }
      if (ctrl) {
        cand += pre; pad32 += pd;
        if (ctl.tr && r < ctl.tr_cap) ctl.tr[size_t(r) * kTrF + T_PRE] = pre;
      }
    }
    __syncthreads();
    const int E = s_off[n_popped];
    if (E > ctl.e_cap) { result = kStatusECap; break; }
    if (ctrl) {
      checked += E;
      if (ctl.tr && r < ctl.tr_cap) ctl.tr[size_t(r) * kTrF + T_E] = E;
    }
    prev_e = E;
    if (MAP == 1) {
      for (int e = gtid; e < E; e += gthreads) eval_cand_thread<CONST_OBS>(e, n_popped, s_off, lb, nd, rd);
    } else {
      constexpr int G = MAP == 2 ? 16 : MAP == 3 ? 8 : 32;
      for (int e = gtid / G; e < E; e += gthreads / G) eval_cand<CONST_OBS, G>(e, n_popped, s_off, lb, nd, rd);
    }
    grid.sync();
    lap(t_ev);

    // 有退路的截斷: 截斷過、但留下的候選全部撞到的節點 -> 放回 open, 下次取出時不截斷
    if (c_p.topk_fb && c_p.k_narrow > 0)
      for (int b = gtid; b < n_popped; b += gthreads) {
        const int id = rd.pop[b];
        if (nd.full[id]) {                                    // 這次已經不截斷
          if (nd.full[id] == 2) atomicAdd(&rd.status[S_DEFER], 1);
          nd.full[id] = 1;
          continue;
        }
        if (rd.cand_cnt[b] >= rd.cand_pre[b]) continue;       // 這次沒有截斷
        int nf = 0;
        for (int e = s_off[b]; e < s_off[b + 1]; ++e) nf += rd.r_valid[e];
        // 全部撞到 -> 馬上重新展開 (不截斷); 否則延後: 一般 open 節點都用完 (原本會 EMPTY_QUEUE) 才回來檢查被截掉的候選
        nd.full[id] = nf == 0 ? 1 : 2;
        nd.open[id] = 1;
        if (nf == 0) atomicAdd(&rd.status[S_FALLBACK], 1);
      }

    // S5 和舊節點去重; S6 同一輪新節點之間的近鄰; S7 依固定順序決定插入; S8 更新舊節點 + 插入新節點
    for (int e = gwarp; e < E; e += gwarps) dedup_old(e, lane, n_nodes, ctl.p_cap, nd, rd);
    if (c_p.conf_hash)
      for (int e = gtid; e < E; e += gthreads) {
        int cid = -1;
        if (rd.r_valid[e]) {
          int ix, iy, ik;
          cell_of(rd.r_x[e], rd.r_y[e], rd.r_th[e], ix, iy, ik);
          cid = cell_id(ix, iy, ik);
          rd.rnext[e] = atomicExch(&rd.rhead[cid], e);
        }
        rd.rcell[e] = cid;
      }
    grid.sync();
    unsigned long long ts5 = 0;
    if (ctrl) { ts5 = gtimer(); t_dold += ts5 - tl; }
    if (c_p.conf_hash) for (int e = gwarp; e < E; e += gwarps) conflicts_hash(e, lane, rd);
    else for (int e = gwarp; e < E; e += gwarps) conflicts(e, lane, rd);
    if (ctl.par_resolve) {
      for (int e = gtid; e < E; e += gthreads) resolve_init(e, rd);
      if (ctrl) rd.res_cnt[0] = rd.res_cnt[1] = rd.res_cnt[2] = 0;
    }
    grid.sync();
    if (ctrl) t_conf += gtimer() - ts5;
    lap(t_ded);
    if (!ctl.par_resolve) {
      if (ctrl) resolve(E, n_nodes, rd);
      grid.sync();
    } else if (E <= c_p.resolve_block) {
      // 候選不多: block 0 自己一回合一回合決定 (同下面整個 GPU 的版本, 回合之間只要 __syncthreads), 其他 block 直接等
      if (blockIdx.x == 0) {
        for (;;) {
          if (threadIdx.x == 0) s_und = 0;
          __syncthreads();
          for (int e = threadIdx.x; e < E; e += blockDim.x) resolve_pass(e, rd, &s_und);
          __syncthreads();
          if (ctrl) { ++res_passes; ++passes_r; }
          const int und = s_und;
          __syncthreads();
          if (und == 0) break;
        }
        for (int e = threadIdx.x; e < E; e += blockDim.x) resolve_propose(e, rd);
        __syncthreads();
        for (int j = threadIdx.x; j < E; j += blockDim.x) resolve_apply(j, rd);
        int off = n_nodes;
        for (int base = 0; base < E; base += blockDim.x) {
          const int e = base + threadIdx.x, flag = e < E ? rd.r_accept[e] : 0;
          int pos, agg;
          BlockScan(s_scan).ExclusiveSum(flag, pos, agg);
          if (flag) rd.r_newid[e] = off + pos;
          off += agg;
          __syncthreads();
        }
        if (ctrl) rd.status[S_NEW] = off - n_nodes;
      }
      grid.sync();
    } else {
      // S7a 一回合一回合決定, 直到沒有還沒決定的 (計數器三份輪流: 第 it 回合用 it % 3, 同時把下一回合的歸零)
      for (int it = 0;; ++it) {
        if (ctrl) { rd.res_cnt[(it + 1) % 3] = 0; ++res_passes; ++passes_r; }
        for (int e = gtid; e < E; e += gthreads) resolve_pass(e, rd, rd.res_cnt + it % 3);
        grid.sync();
        if (vld(rd.res_cnt + it % 3) == 0) break;
      }
      // S7b 不插入的提出更新; 每個 block 數自己那一段 (連續的編號) 插入幾條
      const int chunk = (E + gridDim.x - 1) / gridDim.x, lo = min(E, int(blockIdx.x) * chunk), hi = min(E, lo + chunk);
      for (int e = gtid; e < E; e += gthreads) resolve_propose(e, rd);
      if (threadIdx.x == 0) s_cnt = 0;
      __syncthreads();
      int mine = 0;
      for (int e = lo + threadIdx.x; e < hi; e += blockDim.x) mine += rd.r_accept[e];
      if (mine) atomicAdd(&s_cnt, mine);
      __syncthreads();
      if (threadIdx.x == 0) rd.res_bcnt[blockIdx.x] = s_cnt;
      grid.sync();
      // S7c 套用更新; 新節點編號 = n_nodes + 前面 block 的總數 + 段內前綴和 (依編號順序, 同逐條處理)
      for (int j = gtid; j < E; j += gthreads) resolve_apply(j, rd);
      int off = n_nodes, total = 0;
      for (int b = 0; b < gridDim.x; ++b) {
        const int c = rd.res_bcnt[b];
        if (b < blockIdx.x) off += c;
        total += c;
      }
      if (ctrl) rd.status[S_NEW] = total;
      for (int base = lo; base < hi; base += blockDim.x) {
        const int e = base + threadIdx.x, flag = e < hi ? rd.r_accept[e] : 0;
        int pos, agg;
        BlockScan(s_scan).ExclusiveSum(flag, pos, agg);
        if (flag) rd.r_newid[e] = off + pos;
        off += agg;
        __syncthreads();
      }
      grid.sync();
    }
    lap(t_res);
    const int P = min(vld(rd.status + S_PROPS), ctl.p_cap);
    for (int k = gtid; k < P; k += gthreads) apply_old(k, nd, rd);
    for (int e = gtid; e < E; e += gthreads) insert_node(e, ctl.max_nodes, nd, rd);
    if (c_p.conf_hash)
      for (int e = gtid; e < E; e += gthreads)
        if (rd.rcell[e] >= 0) rd.rhead[rd.rcell[e]] = -1;
    prev_p = P;
    grid.sync();
    if (ctrl) t_ins += gtimer() - tl;
    lap(t_ded);
  }

  // 結束: 控制 thread 寫結果, 解出時沿父節點走回起點 (路徑留在 GPU, 主機只在最後拷一次)
  if (ctrl) {
    long long *o = ctl.out;
    o[O_STATUS] = result; o[O_GOAL] = goal_id; o[O_NODES] = n_nodes;
    o[O_COST] = result == kSolved ? __float_as_int(nd.g[goal_id]) : 0;
    o[O_EXPANDS] = expands; o[O_ROUNDS] = rounds; o[O_CAND] = cand; o[O_CHECKED] = checked; o[O_PAD32] = pad32;
    o[O_FREE] = nfree; o[O_INSERTED] = inserted; o[O_UPDATED] = updated;
    o[O_PROP_OVF] = prop_ovf; o[O_CONF_OVF] = conf_ovf;
    o[O_T_SELECT] = t_sel; o[O_T_FILTER] = t_fil; o[O_T_EVAL] = t_ev; o[O_T_DEDUP] = t_ded + t_res;
    o[O_T_RESOLVE] = t_res; o[O_RES_PASSES] = res_passes; o[O_T_DOLD] = t_dold; o[O_T_CONF] = t_conf; o[O_T_INS] = t_ins; o[O_TR_ROUNDS] = tr_n; o[O_FALLBACK] = fallbacks; o[O_DEFER] = deferred;
    int len = 0, n = result == kSolved ? goal_id : -1;
    for (; n >= 0 && len < ctl.path_cap; n = nd.parent[n], ++len) {
      float *s = ctl.path_s + 5 * len;
      s[0] = nd.x[n]; s[1] = nd.y[n]; s[2] = nd.th[n]; s[3] = nd.v[n]; s[4] = nd.w[n];
      ctl.path_prim[len] = nd.prim[n]; ctl.path_inter[len] = nd.inter[n];
    }
    o[O_PATH_LEN] = n >= 0 ? -1 : len;   // -1: 超過容量 (或父節點有環)
  }
}

// ---------------------------------------------------------------- 主機端
namespace {

template <typename T> T *dalloc(size_t n) {
  T *p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
template <typename T> T *dupload(const std::vector<T> &v) {
  T *p = dalloc<T>(v.size());
  if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
inline int blocks(long n, int t) { return int((n + t - 1) / t); }

}  // namespace

struct GpuPlanner::Impl {
  Library lib;
  Map map;
  RobotParams rp;
  Options opt;
  DevParams P{};
  DevLib L{};
  DevNodes D{};
  DevRound R{};
  std::vector<void *> allocs;
  cudaArray_t sdf_arr = nullptr;
  cudaTextureObject_t sdf_tex = 0;
  unsigned long long *keys_in = nullptr, *keys_out = nullptr;
  int *vals_in = nullptr, *vals_out = nullptr;
  void *cub_tmp = nullptr;
  size_t cub_bytes = 0;
  int *h_status = nullptr;     // pinned
  int E_cap = 0, P_cap = 0, n_cells = 0;
  double t_sdf = 0, t_upload = 0;
  cudaEvent_t ev[8];
  // --loop device
  void *search_fn = nullptr;   // k_search<CONST_OBS, MAP>
  int search_blocks = 0, path_cap = 1 << 16;
  unsigned long long *bk = nullptr;
  int *bid = nullptr, *path_prim = nullptr, *path_inter = nullptr;
  long long *d_out = nullptr;
  float *path_s = nullptr;

  template <typename T> T *keep(T *p) { allocs.push_back(static_cast<void *>(p)); return p; }
  template <typename T> T *alloc(size_t n) { return keep(dalloc<T>(n)); }
  template <typename T> T *upload(const std::vector<T> &v) { return keep(dupload(v)); }
};

GpuPlanner::GpuPlanner(const Library &lib, const Map &map, const HeuMap &heu, const RobotParams &rp,
                       const Options &opt)
    : impl_(new Impl) {
  Impl &I = *impl_;
  I.lib = lib; I.map = map; I.rp = rp; I.opt = opt;
  const double t0 = now_ms();

  // 基元庫 (SoA) 與 roadmap
  DevLib &L = I.L;
  L.len = I.upload(lib.len); L.enabled = I.upload(lib.enabled); L.rot = I.upload(lib.rot);
  L.sx = I.upload(lib.sx); L.sy = I.upload(lib.sy); L.sth = I.upload(lib.sth);
  L.sv = I.upload(lib.sv); L.sw = I.upload(lib.sw);
  L.jerk = I.upload(lib.jerk); L.rev = I.upload(lib.rev); L.turn = I.upload(lib.turn);
  L.ua = I.upload(lib.ua); L.ub = I.upload(lib.ub);
  L.gint = I.upload(lib.gint); L.fs_idx = I.upload(lib.fs_idx); L.fs_sign = I.upload(lib.fs_sign);
  L.start_th = I.upload(lib.start_th); L.start_v = I.upload(lib.start_v); L.start_w = I.upload(lib.start_w);
  L.doff = I.upload(lib.doff); L.dx = I.upload(lib.dx); L.dy = I.upload(lib.dy); L.dth = I.upload(lib.dth);
  L.arc0 = I.upload(lib.arc0); L.arc1 = I.upload(lib.arc1);
  L.bin_start = I.upload(lib.bin_start); L.bin_count = I.upload(lib.bin_count);
  L.bin_items = I.upload(lib.bin_items);
  L.hx = I.upload(heu.x); L.hy = I.upload(heu.y); L.hth = I.upload(heu.th);
  L.hv = I.upload(heu.v); L.hw = I.upload(heu.w); L.hd = I.upload(heu.d);
  if (opt.eval_map == 1) {   // 轉置: 名次 r 照分桶順序 (同一桶的基元相鄰), 不分桶時 r = p
    const int N = lib.N, Lm = lib.L;
    std::vector<int> order;
    if (opt.bins) order = lib.bin_items;
    for (int p = 0; p < N; ++p)
      if (!opt.bins || !lib.enabled[p]) order.push_back(p);
    std::vector<int> rank(N);
    for (int r = 0; r < N; ++r) rank[order[r]] = r;
    std::vector<float> tx(size_t(N) * Lm), ty(size_t(N) * Lm), tth(size_t(N) * Lm);
    for (int p = 0; p < N; ++p)
      for (int t = 0; t < Lm; ++t) {
        const size_t src = size_t(p) * Lm + t, dst = size_t(t) * N + rank[p];
        tx[dst] = lib.sx[src]; ty[dst] = lib.sy[src]; tth[dst] = lib.sth[src];
      }
    L.rank = I.upload(rank); L.tsx = I.upload(tx); L.tsy = I.upload(ty); L.tsth = I.upload(tth);
  }

  // 地圖: 障礙方塊 SoA -> float4 (中心 x, 中心 y, 半寬, 半高); 放得下就放常數記憶體
  const int n_obs = int(map.ocx.size());
  std::vector<float4> obs(n_obs);
  for (int k = 0; k < n_obs; ++k) obs[k] = make_float4(map.ocx[k], map.ocy[k], map.ohx[k], map.ohy[k]);
  L.obs = I.upload(obs);
  const bool obs_const = n_obs <= kMaxConstObs;
  if (obs_const && n_obs > 0) CUDA_CHECK(cudaMemcpyToSymbol(c_obs, obs.data(), n_obs * sizeof(float4)));
  // 障礙方塊均勻格 (同 cpu_planner.cpp): 每個方塊放進它的外框蓋到的格, 超出地圖的夾到邊上的格 (查詢也一樣夾)
  const float og = 0.25f;
  const int ogx = int(std::ceil((map.hi[0] - map.lo[0]) / og)) + 1, ogy = int(std::ceil((map.hi[1] - map.lo[1]) / og)) + 1;
  {
    auto ogc = [&](float x, float lo, int n) { return std::min(std::max(int(std::floor((x - lo) / og)), 0), n - 1); };
    std::vector<std::vector<int>> cells(size_t(ogx) * ogy);
    for (int o = 0; o < n_obs; ++o) {
      const int i0 = ogc(map.ocx[o] - map.ohx[o], map.lo[0], ogx), i1 = ogc(map.ocx[o] + map.ohx[o], map.lo[0], ogx);
      const int j0 = ogc(map.ocy[o] - map.ohy[o], map.lo[1], ogy), j1 = ogc(map.ocy[o] + map.ohy[o], map.lo[1], ogy);
      for (int i = i0; i <= i1; ++i)
        for (int j = j0; j <= j1; ++j) cells[size_t(i) * ogy + j].push_back(o);
    }
    std::vector<int> st(cells.size() + 1, 0), items;
    for (size_t c = 0; c < cells.size(); ++c) {
      st[c + 1] = st[c] + int(cells[c].size());
      items.insert(items.end(), cells[c].begin(), cells[c].end());
    }
    if (items.empty()) items.push_back(0);
    L.og_start = I.upload(st);
    L.og_items = I.upload(items);
  }

  // 參數
  DevParams &P = I.P;
  P.dt = rp.dt; P.vmax_abs = std::max(std::fabs(rp.v_max), std::fabs(rp.v_min)); P.w_max = rp.w_max;
  P.half_len = rp.half_len; P.half_wid = rp.half_wid;
  P.wd0 = rp.wd[0]; P.wd1 = rp.wd[1]; P.wd2 = rp.wd[2]; P.wd3 = rp.wd[3];
  P.se2 = rp.se2;
  P.r_expand = opt.alpha * opt.delta;
  P.r_novel = (1.f - opt.alpha) * opt.delta;
  P.goal_tol = opt.delta_factor_goal * opt.delta;
  P.cost_delta_factor = opt.cost_delta_factor; P.weight_heuristic = opt.weight_heuristic;
  P.w_jerk = opt.weight_jerk; P.w_rev = opt.weight_reverse; P.w_gear = opt.weight_gear; P.w_turn = opt.weight_turn;
  P.jj = opt.jerk_junction;
  P.heuristic = opt.heuristic; P.connect_radius_h = opt.connect_radius_h; P.heu_zero_vel = opt.heu_zero_vel;
  P.bins = opt.bins; P.bin_neighbors = std::min(opt.bin_neighbors, kMaxBinNb);
  P.bin_iv0 = lib.bin_iv0; P.bin_niv = lib.bin_niv; P.bin_iw0 = lib.bin_iw0; P.bin_niw = lib.bin_niw;
  P.bin_dv = opt.bin_dv; P.bin_dw = opt.bin_dw;
  P.k_narrow = opt.sdf_k_narrow; P.k_open = opt.sdf_k_open; P.d_narrow = opt.sdf_d_narrow;
  P.d_open = opt.sdf_d_open; P.w_progress = opt.sdf_w_progress; P.clearance_cap = opt.sdf_clearance_cap;
  P.topk_fb = opt.topk_fallback;
  P.collision = opt.collision; P.circ_off = opt.circle_offset; P.circ_r = opt.circle_radius;
  P.lo0 = map.lo[0]; P.lo1 = map.lo[1]; P.hi0 = map.hi[0]; P.hi1 = map.hi[1];
  for (int k = 0; k < 5; ++k) P.goal[k] = map.goal[k];
  P.n_obs = n_obs; P.obs_const = obs_const;
  P.obs_grid = opt.obs_grid; P.og = og; P.ogx = ogx; P.ogy = ogy;
  P.topk_select = opt.topk_select; P.conf_hash = opt.conf_hash; P.resolve_block = opt.resolve_block;
  P.N = lib.N; P.L = lib.L; P.n_heu = int(heu.d.size());
  P.cell_xy = P.r_novel / std::max(rp.wd[0], 1e-6f);
  P.nct = rp.wd[1] > 0 ? std::max(1, int(std::floor(kTwoPi / (P.r_novel / rp.wd[1])))) : 1;
  P.ncx = int(std::ceil((map.hi[0] - map.lo[0]) / P.cell_xy)) + 1;
  P.ncy = int(std::ceil((map.hi[1] - map.lo[1]) / P.cell_xy)) + 1;
  I.n_cells = P.ncx * P.ncy * P.nct;
  CUDA_CHECK(cudaDeviceSynchronize());
  I.t_upload = now_ms() - t0;

  // 距離場: GPU 上每格一個 thread 算到最近障礙方塊的精確距離, 放進 texture (硬體雙線性插值)
  const double t1 = now_ms();
  P.sdf_res = opt.sdf_resolution;
  const int nx = int(std::floor((map.hi[0] - map.lo[0]) / P.sdf_res + 1e-6)) + 1;
  const int ny = int(std::floor((map.hi[1] - map.lo[1]) / P.sdf_res + 1e-6)) + 1;
  float *buf = dalloc<float>(size_t(nx) * ny);
  k_build_sdf<<<dim3(blocks(nx, 16), blocks(ny, 16)), dim3(16, 16)>>>(nx, ny, map.lo[0], map.lo[1],
                                                                       P.sdf_res, L.obs, n_obs, buf);
  CUDA_CHECK(cudaGetLastError());
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
  CUDA_CHECK(cudaMallocArray(&I.sdf_arr, &desc, nx, ny));
  CUDA_CHECK(cudaMemcpy2DToArray(I.sdf_arr, 0, 0, buf, nx * sizeof(float), nx * sizeof(float), ny,
                                 cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaFree(buf));
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = I.sdf_arr;
  cudaTextureDesc td{};
  td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
  td.filterMode = cudaFilterModeLinear;
  td.readMode = cudaReadModeElementType;
  td.normalizedCoords = 0;
  CUDA_CHECK(cudaCreateTextureObject(&I.sdf_tex, &res, &td, nullptr));
  P.sdf_tex = I.sdf_tex;
  CUDA_CHECK(cudaMemcpyToSymbol(c_p, &P, sizeof(DevParams)));
  CUDA_CHECK(cudaDeviceSynchronize());
  I.t_sdf = now_ms() - t1;

  // 節點陣列 (SoA) 與雜湊格
  const int MN = opt.max_nodes;
  DevNodes &D = I.D;
  D.x = I.alloc<float>(MN); D.y = I.alloc<float>(MN); D.th = I.alloc<float>(MN);
  D.v = I.alloc<float>(MN); D.w = I.alloc<float>(MN); D.g = I.alloc<float>(MN); D.h = I.alloc<float>(MN);
  D.parent = I.alloc<int>(MN); D.prim = I.alloc<int>(MN); D.inter = I.alloc<int>(MN);
  D.open = I.alloc<int>(MN); D.next = I.alloc<int>(MN); D.head = I.alloc<int>(I.n_cells);
  D.best = I.alloc<unsigned long long>(MN);
  D.full = opt.topk_fallback ? I.alloc<int>(MN) : nullptr;
  if (opt.topk_fallback && opt.loop != 0) throw std::runtime_error("--topk_fallback needs --loop device");
  I.keys_in = I.alloc<unsigned long long>(MN); I.keys_out = I.alloc<unsigned long long>(MN);
  I.vals_in = I.alloc<int>(MN); I.vals_out = I.alloc<int>(MN);
  CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, I.cub_bytes, I.keys_in, I.keys_out, I.vals_in,
                                             I.vals_out, MN));
  I.cub_tmp = I.alloc<char>(I.cub_bytes);

  // 每輪的暫存
  const int batch = opt.batch, N = lib.N;
  // 有退路的截斷: 不截斷的展開會用到全部 N 條
  const int per_node = opt.sdf_k_narrow > 0 && !opt.topk_fallback ? std::min(N, std::max(opt.sdf_k_narrow, opt.sdf_k_open)) : N;
  I.E_cap = batch * std::max(per_node, 1);
  I.P_cap = I.E_cap * 8;
  DevRound &R = I.R;
  R.pop = I.alloc<int>(batch); R.cand = I.alloc<int>(size_t(batch) * N); R.keep = I.alloc<int>(size_t(batch) * N);
  R.score = I.alloc<float>(size_t(batch) * N);
  R.cand_cnt = I.alloc<int>(batch); R.cand_pre = I.alloc<int>(batch); R.eval_off = I.alloc<int>(batch + 1);
  const int EC = I.E_cap;
  R.r_valid = I.alloc<int>(EC); R.r_prim = I.alloc<int>(EC); R.r_parent = I.alloc<int>(EC);
  R.r_inter = I.alloc<int>(EC); R.r_hasold = I.alloc<int>(EC); R.r_accept = I.alloc<int>(EC);
  R.r_newid = I.alloc<int>(EC);
  R.r_x = I.alloc<float>(EC); R.r_y = I.alloc<float>(EC); R.r_th = I.alloc<float>(EC);
  R.r_v = I.alloc<float>(EC); R.r_w = I.alloc<float>(EC); R.r_g = I.alloc<float>(EC); R.r_h = I.alloc<float>(EC);
  R.conf_cnt = I.alloc<int>(EC); R.conf = I.alloc<int>(size_t(EC) * kMaxConf);
  R.rhead = I.alloc<int>(I.n_cells); R.rnext = I.alloc<int>(EC); R.rcell = I.alloc<int>(EC);
  R.prop_node = I.alloc<int>(I.P_cap); R.prop_e = I.alloc<int>(I.P_cap); R.prop_g = I.alloc<float>(I.P_cap);
  R.status = I.alloc<int>(2 * S_COUNT);   // --loop device 兩份輪流用; --loop host 只用第一份
  CUDA_CHECK(cudaMallocHost(&I.h_status, S_COUNT * sizeof(int)));

  // --loop device: 常駐 kernel 的 block 數 = 每個 SM 同時放得下幾個 x SM 數 (cooperative launch 要全部同時在 GPU 上)
  if (opt.loop == 0) {
    if (batch > 32) throw std::runtime_error("--loop device needs --batch <= 32");
    void *fns[2][4] = {{(void *)k_search<false, 0>, (void *)k_search<false, 1>, (void *)k_search<false, 2>,
                        (void *)k_search<false, 3>},
                       {(void *)k_search<true, 0>, (void *)k_search<true, 1>, (void *)k_search<true, 2>,
                        (void *)k_search<true, 3>}};
    I.search_fn = fns[obs_const ? 1 : 0][opt.eval_map];
    int dev = 0, n_sm = 0, per_sm = 0, coop = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, I.search_fn, kSearchThreads, 0));
    if (!coop || per_sm == 0) throw std::runtime_error("cooperative launch not available");
    I.search_blocks = per_sm * n_sm;
    I.bk = I.alloc<unsigned long long>(size_t(I.search_blocks) * 32);
    I.bid = I.alloc<int>(size_t(I.search_blocks) * 32);
    I.d_out = I.alloc<long long>(O_COUNT);
    R.r_best = I.alloc<unsigned long long>(I.E_cap);
    R.res_cnt = I.alloc<int>(3);
    R.res_bcnt = I.alloc<int>(I.search_blocks);
    I.path_s = I.alloc<float>(size_t(I.path_cap) * 5);
    I.path_prim = I.alloc<int>(I.path_cap);
    I.path_inter = I.alloc<int>(I.path_cap);
  }
  for (auto &e : I.ev) CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaDeviceSynchronize());
}

GpuPlanner::~GpuPlanner() {
  Impl &I = *impl_;
  for (void *p : I.allocs) cudaFree(p);
  if (I.sdf_tex) cudaDestroyTextureObject(I.sdf_tex);
  if (I.sdf_arr) cudaFreeArray(I.sdf_arr);
  if (I.h_status) cudaFreeHost(I.h_status);
  for (auto &e : I.ev) cudaEventDestroy(e);
  delete impl_;
}

double GpuPlanner::sdf_ms() const { return impl_->t_sdf; }
double GpuPlanner::upload_ms() const { return impl_->t_upload; }

// --loop device: 一次 cooperative launch 跑完整個搜尋 (含回溯), 結果最後拷回一次
// GDB_ROUNDS 的輸出 (json): rounds = 每輪計數, pop = 每輪取出的節點, e0 = 第 0 輪每條候選 [基元, 無碰撞, 有舊鄰居, 插入, x, y],
// nodes = 所有節點 [x, y, θ, v, ω, g, h, 父節點, 基元, 待展開]
static void write_rounds(const DevNodes &D, const SearchCtl &ctl, const long long *o, const char *file) {
  const int nr = int(o[O_TR_ROUNDS]), nn = int(o[O_NODES]);
  std::vector<long long> tr(size_t(nr) * kTrF);
  std::vector<int> pop(size_t(nr) * 32);
  if (nr > 0) {
    CUDA_CHECK(cudaMemcpy(tr.data(), ctl.tr, tr.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pop.data(), ctl.tr_pop, pop.size() * sizeof(int), cudaMemcpyDeviceToHost));
  }
  const int e0 = nr > 0 ? int(std::min<long long>(tr[T_E], ctl.tr_cap_e)) : 0;
  std::vector<int> ei(size_t(e0) * 4);
  std::vector<float> exy(size_t(e0) * 2);
  if (e0 > 0) {
    CUDA_CHECK(cudaMemcpy(ei.data(), ctl.tr_e0, ei.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(exy.data(), ctl.tr_xy0, exy.size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
  std::vector<float> f[7];
  float *src[7] = {D.x, D.y, D.th, D.v, D.w, D.g, D.h};
  for (int k = 0; k < 7; ++k) {
    f[k].resize(nn);
    CUDA_CHECK(cudaMemcpy(f[k].data(), src[k], nn * sizeof(float), cudaMemcpyDeviceToHost));
  }
  std::vector<int> par(nn), prim(nn), open(nn);
  CUDA_CHECK(cudaMemcpy(par.data(), D.parent, nn * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(prim.data(), D.prim, nn * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(open.data(), D.open, nn * sizeof(int), cudaMemcpyDeviceToHost));
  FILE *fp = std::fopen(file, "w");
  if (!fp) return;
  static const char *names[kTrF] = {"nodes", "popped", "cand_pre", "E", "free", "props", "upd_old", "new",
                                    "upd_new", "passes", "goal", "t_ns"};
  std::fprintf(fp, "{\"status\": %lld, \"goal_id\": %lld,\n \"rounds\": [", o[O_STATUS], o[O_GOAL]);
  for (int r = 0; r < nr; ++r) {
    std::fprintf(fp, "%s\n  {", r ? "," : "");
    for (int k = 0; k < kTrF; ++k) std::fprintf(fp, "%s\"%s\": %lld", k ? ", " : "", names[k], tr[size_t(r) * kTrF + k]);
    std::fprintf(fp, ", \"pop\": [");
    for (int i = 0, c = 0; i < 32; ++i)
      if (pop[size_t(r) * 32 + i] >= 0) std::fprintf(fp, "%s%d", c++ ? ", " : "", pop[size_t(r) * 32 + i]);
    std::fprintf(fp, "]}");
  }
  std::fprintf(fp, "],\n \"e0\": [");
  for (int e = 0; e < e0; ++e)
    std::fprintf(fp, "%s[%d, %d, %d, %d, %.4f, %.4f]", e ? ", " : "", ei[4 * e], ei[4 * e + 1], ei[4 * e + 2],
                 ei[4 * e + 3], exy[2 * e], exy[2 * e + 1]);
  std::fprintf(fp, "],\n \"nodes\": [");
  for (int n = 0; n < nn; ++n)
    std::fprintf(fp, "%s[%.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %d, %d, %d]", n ? ",\n  " : "\n  ", f[0][n], f[1][n],
                 f[2][n], f[3][n], f[4][n], f[5][n], f[6][n], par[n], prim[n], open[n]);
  std::fprintf(fp, "]}\n");
  std::fclose(fp);
}

SearchResult GpuPlanner::search_device() {
  Impl &I = *impl_;
  const Options &opt = I.opt;
  SearchResult out;
  SearchStats &st = out.stats;
  st.t_sdf_ms = I.t_sdf;
  st.t_upload_ms = I.t_upload;
  const double t0 = now_ms();
  CUDA_CHECK(cudaMemset(I.D.head, 0xff, I.n_cells * sizeof(int)));
  if (opt.conf_hash) CUDA_CHECK(cudaMemset(I.R.rhead, 0xff, I.n_cells * sizeof(int)));
  CUDA_CHECK(cudaMemset(I.D.best, 0xff, opt.max_nodes * sizeof(unsigned long long)));
  std::vector<int> st0(2 * S_COUNT, 0);
  st0[S_GOAL] = INT_MAX;
  CUDA_CHECK(cudaMemcpyAsync(I.R.status, st0.data(), st0.size() * sizeof(int), cudaMemcpyHostToDevice));
  const float *s = I.map.start;
  k_insert_start<<<1, 1>>>(I.L, I.D, s[0], s[1], s[2], s[3], s[4]);
  CUDA_CHECK(cudaGetLastError());
  SearchCtl ctl{opt.batch, opt.max_nodes, I.P_cap, I.E_cap, I.path_cap, opt.resolve == 0, opt.max_expands,
                static_cast<unsigned long long>(opt.timelimit_ms * 1e6), I.bk, I.bid, I.d_out, I.path_s,
                I.path_prim, I.path_inter, nullptr, nullptr, nullptr, nullptr, 0, 0};
  const char *trf = std::getenv("GDB_ROUNDS");   // 除錯 / 講解: 每輪的計數與節點寫成 json
  if (trf) {
    ctl.tr_cap = 1 << 16;
    ctl.tr_cap_e = I.E_cap;
    ctl.tr = I.alloc<long long>(size_t(ctl.tr_cap) * kTrF);
    ctl.tr_pop = I.alloc<int>(size_t(ctl.tr_cap) * 32);
    ctl.tr_e0 = I.alloc<int>(size_t(ctl.tr_cap_e) * 4);
    ctl.tr_xy0 = I.alloc<float>(size_t(ctl.tr_cap_e) * 2);
    CUDA_CHECK(cudaMemset(ctl.tr, 0, size_t(ctl.tr_cap) * kTrF * sizeof(long long)));
    CUDA_CHECK(cudaMemset(ctl.tr_pop, 0xff, size_t(ctl.tr_cap) * 32 * sizeof(int)));
  }
  void *args[] = {&I.L, &I.D, &I.R, &ctl};
  CUDA_CHECK(cudaLaunchCooperativeKernel(I.search_fn, dim3(I.search_blocks), dim3(kSearchThreads), args, 0, 0));
  long long o[O_COUNT];
  CUDA_CHECK(cudaMemcpy(o, I.d_out, sizeof(o), cudaMemcpyDeviceToHost));
  int len = int(o[O_PATH_LEN]);
  std::vector<float> ps(size_t(std::max(len, 0)) * 5);
  std::vector<int> pp(std::max(len, 0)), pi(std::max(len, 0));
  if (o[O_STATUS] == kSolved && len > 0) {
    CUDA_CHECK(cudaMemcpy(ps.data(), I.path_s, ps.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pp.data(), I.path_prim, pp.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pi.data(), I.path_inter, pi.size() * sizeof(int), cudaMemcpyDeviceToHost));
  }
  st.t_search_ms = now_ms() - t0;
  if (trf) write_rounds(I.D, ctl, o, trf);
  if (o[O_STATUS] == kStatusECap) throw std::runtime_error("E_cap exceeded");
  out.status = int(o[O_STATUS]);
  st.expands = o[O_EXPANDS]; st.rounds = o[O_ROUNDS]; st.nodes = o[O_NODES];
  st.candidates = o[O_CAND]; st.checked = o[O_CHECKED]; st.checked_pad32 = o[O_PAD32];
  st.collision_free = o[O_FREE]; st.inserted = o[O_INSERTED]; st.updated = o[O_UPDATED];
  st.proposal_overflow = o[O_PROP_OVF]; st.conflict_overflow = o[O_CONF_OVF];
  st.t_select_ms = o[O_T_SELECT] * 1e-6; st.t_filter_ms = o[O_T_FILTER] * 1e-6;
  st.t_eval_ms = st.t_eval_kernel_ms = o[O_T_EVAL] * 1e-6; st.t_dedup_ms = o[O_T_DEDUP] * 1e-6;
  st.t_dold_ms = o[O_T_DOLD] * 1e-6; st.t_conf_ms = o[O_T_CONF] * 1e-6; st.t_ins_ms = o[O_T_INS] * 1e-6;
  st.t_resolve_ms = o[O_T_RESOLVE] * 1e-6; st.resolve_passes = o[O_RES_PASSES]; st.topk_fallbacks = o[O_FALLBACK]; st.topk_deferred = o[O_DEFER];
  if (out.status == kSolved) {
    if (len <= 0) throw std::runtime_error("solution path longer than path_cap (or cycle in parent pointers)");
    const int c = int(o[O_COST]);
    std::memcpy(&out.cost, &c, sizeof(float));
    for (int k = len - 1; k >= 0; --k) {   // GPU 存的是終點 -> 起點
      PathEdge pe;
      for (int j = 0; j < 5; ++j) pe.state[j] = ps[size_t(k) * 5 + j];
      pe.prim = pp[k];
      pe.inter = pi[k];
      out.path.push_back(pe);
    }
  }
  return out;
}

SearchResult GpuPlanner::search() {
  Impl &I = *impl_;
  const Options &opt = I.opt;
  if (opt.loop == 0) return search_device();
  DevNodes &D = I.D;
  DevRound &R = I.R;
  SearchResult out;
  SearchStats &st = out.stats;
  st.t_sdf_ms = I.t_sdf;
  st.t_upload_ms = I.t_upload;
  const int batch = opt.batch, MN = opt.max_nodes, N = I.lib.N;
  int *hs = I.h_status;

  const double t0 = now_ms();
  CUDA_CHECK(cudaMemset(D.head, 0xff, I.n_cells * sizeof(int)));
  CUDA_CHECK(cudaMemset(D.best, 0xff, MN * sizeof(unsigned long long)));
  const float *s = I.map.start;
  k_insert_start<<<1, 1>>>(I.L, D, s[0], s[1], s[2], s[3], s[4]);
  CUDA_CHECK(cudaGetLastError());
  int n_nodes = 1, goal_id = -1;
  out.status = kEmptyQueue;
  std::vector<int> cnt(batch), pre(batch), off(batch + 1);
  float ms;
  FILE *trace = std::getenv("GDB_TRACE") ? std::fopen(std::getenv("GDB_TRACE"), "w") : nullptr;

  while (true) {
    if (st.expands >= opt.max_expands) { out.status = kMaxExpands; break; }
    if (now_ms() - t0 > opt.timelimit_ms) { out.status = kMaxTime; break; }

    // 取出 f 最小的 batch 個節點
    CUDA_CHECK(cudaEventRecord(I.ev[0]));
    k_keys<<<blocks(n_nodes, 256), 256>>>(n_nodes, D, I.keys_in, I.vals_in);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(I.cub_tmp, I.cub_bytes, I.keys_in, I.keys_out, I.vals_in,
                                               I.vals_out, n_nodes));
    CUDA_CHECK(cudaMemsetAsync(R.status, 0, S_COUNT * sizeof(int)));
    const int big = INT_MAX;
    CUDA_CHECK(cudaMemcpyAsync(R.status + S_GOAL, &big, sizeof(int), cudaMemcpyHostToDevice));
    k_pop<<<blocks(batch, 256), 256>>>(n_nodes, batch, I.keys_out, I.vals_out, D, R);
    CUDA_CHECK(cudaEventRecord(I.ev[1]));
    CUDA_CHECK(cudaMemcpy(hs, R.status, S_COUNT * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[0], I.ev[1]));
    st.t_select_ms += ms;
    const int n_popped = hs[S_POPPED];
    if (n_popped == 0) { out.status = kEmptyQueue; break; }
    if (trace) {   // 除錯用: 記錄取出的節點 (格式同 CPU 版的 DBASTAR_TRACE)
      std::vector<int> ids(n_popped);
      CUDA_CHECK(cudaMemcpy(ids.data(), R.pop, n_popped * sizeof(int), cudaMemcpyDeviceToHost));
      for (int k = 0; k < n_popped; ++k) {
        float v[7];
        int pr;
        float *src[7] = {D.x, D.y, D.th, D.v, D.w, D.g, D.h};
        for (int j = 0; j < 7; ++j)
          CUDA_CHECK(cudaMemcpy(&v[j], src[j] + ids[k], sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&pr, D.prim + ids[k], sizeof(int), cudaMemcpyDeviceToHost));
        std::fprintf(trace, "%ld %.5f %.5f %.5f %.5f %.5f g %.5f h %.5f m %d\n", st.expands + k, v[0], v[1], v[2],
                     v[3], v[4], v[5], v[6], pr);
      }
    }
    st.expands += n_popped;
    if (hs[S_GOAL] != INT_MAX) {
      CUDA_CHECK(cudaMemcpy(&goal_id, R.pop + hs[S_GOAL], sizeof(int), cudaMemcpyDeviceToHost));
      out.status = kSolved;
      break;
    }
    ++st.rounds;

    // 篩候選 (+ 截斷)
    CUDA_CHECK(cudaEventRecord(I.ev[1]));
    k_filter<<<n_popped, kFilterThreads>>>(I.L, D, R);
    CUDA_CHECK(cudaEventRecord(I.ev[2]));
    CUDA_CHECK(cudaMemcpy(cnt.data(), R.cand_cnt, n_popped * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pre.data(), R.cand_pre, n_popped * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[1], I.ev[2]));
    st.t_filter_ms += ms;
    off[0] = 0;
    for (int b = 0; b < n_popped; ++b) {
      off[b + 1] = off[b] + cnt[b];
      st.candidates += pre[b];
      st.checked_pad32 += (cnt[b] + 31) / 32 * 32;
    }
    const int E = off[n_popped];
    st.checked += E;
    if (E == 0) continue;
    if (E > I.E_cap) throw std::runtime_error("E_cap exceeded");
    CUDA_CHECK(cudaMemcpyAsync(R.eval_off, off.data(), (n_popped + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // 每條候選一個 warp (或 --eval_map thread: 一個 thread): 碰撞、中途終點、h、g
    CUDA_CHECK(cudaEventRecord(I.ev[5]));
    if (opt.eval_map == 1) {
      if (I.P.obs_const) k_eval_thread<true><<<blocks(E, 128), 128>>>(E, n_popped, I.L, D, R);
      else k_eval_thread<false><<<blocks(E, 128), 128>>>(E, n_popped, I.L, D, R);
    } else if (opt.eval_map == 2) {
      if (I.P.obs_const) k_eval<true, 16><<<blocks(long(E) * 16, 128), 128>>>(E, n_popped, I.L, D, R);
      else k_eval<false, 16><<<blocks(long(E) * 16, 128), 128>>>(E, n_popped, I.L, D, R);
    } else if (opt.eval_map == 3) {
      if (I.P.obs_const) k_eval<true, 8><<<blocks(long(E) * 8, 128), 128>>>(E, n_popped, I.L, D, R);
      else k_eval<false, 8><<<blocks(long(E) * 8, 128), 128>>>(E, n_popped, I.L, D, R);
    } else {
      if (I.P.obs_const) k_eval<true, 32><<<blocks(long(E) * 32, 128), 128>>>(E, n_popped, I.L, D, R);
      else k_eval<false, 32><<<blocks(long(E) * 32, 128), 128>>>(E, n_popped, I.L, D, R);
    }
    CUDA_CHECK(cudaEventRecord(I.ev[3]));

    // 去重
    k_dedup_old<<<blocks(long(E) * 32, 128), 128>>>(E, n_nodes, I.P_cap, D, R);
    k_conflicts<<<blocks(long(E) * 32, 128), 128>>>(E, R);
    CUDA_CHECK(cudaEventRecord(I.ev[6]));
    k_resolve<<<1, 1>>>(E, n_nodes, R);
    CUDA_CHECK(cudaEventRecord(I.ev[7]));
    CUDA_CHECK(cudaMemcpy(hs, R.status, S_COUNT * sizeof(int), cudaMemcpyDeviceToHost));
    const int P = std::min(hs[S_PROPS], I.P_cap);
    if (P > 0) k_apply_old<<<blocks(P, 256), 256>>>(P, D, R);
    if (P > 0) k_reset_best<<<blocks(P, 256), 256>>>(P, D, R);
    k_insert<<<blocks(E, 256), 256>>>(E, MN, D, R);
    CUDA_CHECK(cudaEventRecord(I.ev[4]));
    CUDA_CHECK(cudaMemcpy(hs + S_UPD_OLD, R.status + S_UPD_OLD, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[2], I.ev[3]));
    st.t_eval_ms += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[5], I.ev[3]));
    st.t_eval_kernel_ms += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[3], I.ev[4]));
    st.t_dedup_ms += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.ev[6], I.ev[7]));
    st.t_resolve_ms += ms;

    st.collision_free += hs[S_FREE];
    st.inserted += hs[S_NEW];
    st.updated += hs[S_UPD_NEW] + hs[S_UPD_OLD];
    st.proposal_overflow += hs[S_PROP_OVF];
    st.conflict_overflow += hs[S_CONF_OVF];
    n_nodes += hs[S_NEW];
    if (hs[S_POOL_OVF] > 0 || n_nodes >= MN) {
      n_nodes = std::min(n_nodes, MN);
      out.status = kNodePoolFull;
      break;
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  st.t_search_ms = now_ms() - t0;
  st.nodes = n_nodes;
  if (trace) std::fclose(trace);

  if (out.status == kSolved) {
    // 沿父節點編號走回起點
    std::vector<int> parent(n_nodes), prim(n_nodes), inter(n_nodes);
    std::vector<float> nx(n_nodes), ny(n_nodes), nth(n_nodes), nv(n_nodes), nw(n_nodes), ng(n_nodes);
    CUDA_CHECK(cudaMemcpy(parent.data(), D.parent, n_nodes * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(prim.data(), D.prim, n_nodes * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(inter.data(), D.inter, n_nodes * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nx.data(), D.x, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ny.data(), D.y, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nth.data(), D.th, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nv.data(), D.v, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nw.data(), D.w, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ng.data(), D.g, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    out.cost = ng[goal_id];
    std::vector<PathEdge> rev;
    for (int n = goal_id; n >= 0; n = parent[n]) {
      PathEdge pe;
      pe.state[0] = nx[n]; pe.state[1] = ny[n]; pe.state[2] = nth[n]; pe.state[3] = nv[n]; pe.state[4] = nw[n];
      pe.prim = prim[n];
      pe.inter = inter[n];
      rev.push_back(pe);
      if (int(rev.size()) > n_nodes) throw std::runtime_error("cycle in parent pointers");
    }
    out.path.assign(rev.rbegin(), rev.rend());
  }
  (void)N;
  return out;
}

// ---------------------------------------------------------------- ⑥ 輸出前驗證
__global__ void k_verify(long S, int K, const long *pre, const int *nsub, const float *x, const float *y,
                         const float *th, float lo0, float lo1, float hi0, float hi1, const float4 *obs,
                         int n_obs, float hl, float hw, int *first_bad) {
  const long s = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  int lo = 0, hi = K - 1;   // 最後一個 pre[k] <= s 的區段
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (pre[mid] <= s) lo = mid; else hi = mid - 1;
  }
  const int k = lo;
  if (k == K - 1 && s == pre[k] + nsub[k]) {   // 最後一個狀態 (只檢查碰撞, 同 Python 版)
    if (rect_hits<false>(x[k + 1], y[k + 1], th[k + 1], obs, n_obs, hl, hw)) atomicMin(first_bad, k + 1);
    return;
  }
  const float t = float(s - pre[k]) / float(nsub[k]);
  const float qx = x[k] + t * (x[k + 1] - x[k]), qy = y[k] + t * (y[k + 1] - y[k]);
  const float qth = th[k] + t * (th[k + 1] - th[k]);
  if (qx < lo0 || qx > hi0 || qy < lo1 || qy > hi1 || rect_hits<false>(qx, qy, qth, obs, n_obs, hl, hw))
    atomicMin(first_bad, k);
}

bool gpu_verify(const Map &map, const RobotParams &rp, const std::vector<float> &x,
                const std::vector<float> &y, const std::vector<float> &th, float step, int *first_bad,
                double *ms) {
  const double t0 = now_ms();
  const int n = int(x.size());
  if (n == 0) { *first_bad = -1; return true; }
  const int K = std::max(n - 1, 0);
  const double rmax = std::hypot(double(rp.half_len), double(rp.half_wid));
  // 航向先展開 (unwrap): 粗略解的航向在 ±π 之間會跳, 直接內插會讓車體「轉一大圈」造成假碰撞.
  // 連續的軌跡 (DDP / MPPI / MBD 的輸出) 不受影響, 結果和 Python 版 verify_collision 相同.
  std::vector<float> thu(th);
  for (int k = 1; k < n; ++k) {
    double d = std::fmod(double(th[k]) - th[k - 1] + M_PI, 2 * M_PI);
    if (d < 0) d += 2 * M_PI;
    thu[k] = float(thu[k - 1] + d - M_PI);
  }
  std::vector<long> pre(std::max(K, 1), 0);
  std::vector<int> nsub(std::max(K, 1), 0);
  long S = 0;
  for (int k = 0; k < K; ++k) {
    const double move = std::hypot(double(x[k + 1]) - x[k], double(y[k + 1]) - y[k]) +
                        rmax * std::fabs(double(thu[k + 1]) - thu[k]);
    nsub[k] = std::max(1, int(std::ceil(move / step)));
    pre[k] = S;
    S += nsub[k];
  }
  S += 1;   // 最後一個狀態
  int Kk = K;
  if (K == 0) {   // 只有一個狀態
    pre[0] = 0; nsub[0] = 0; Kk = 1;
  }
  std::vector<float4> obs(map.ocx.size());
  for (size_t k = 0; k < obs.size(); ++k) obs[k] = make_float4(map.ocx[k], map.ocy[k], map.ohx[k], map.ohy[k]);
  float4 *d_obs = dupload(obs);
  long *d_pre = dupload(pre);
  int *d_nsub = dupload(nsub);
  std::vector<float> xx = x, yy = y, tt = thu;
  if (K == 0) { xx.insert(xx.begin(), x[0]); yy.insert(yy.begin(), y[0]); tt.insert(tt.begin(), thu[0]); }
  float *d_x = dupload(xx), *d_y = dupload(yy), *d_th = dupload(tt);
  int *d_bad = dalloc<int>(1);
  const int big = INT_MAX;
  CUDA_CHECK(cudaMemcpy(d_bad, &big, sizeof(int), cudaMemcpyHostToDevice));
  k_verify<<<blocks(S, 256), 256>>>(S, Kk, d_pre, d_nsub, d_x, d_y, d_th, map.lo[0], map.lo[1], map.hi[0],
                                     map.hi[1], d_obs, int(obs.size()), rp.half_len, rp.half_wid, d_bad);
  CUDA_CHECK(cudaGetLastError());
  int bad;
  CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost));
  for (void *p : {static_cast<void *>(d_obs), static_cast<void *>(d_pre), static_cast<void *>(d_nsub),
                  static_cast<void *>(d_x), static_cast<void *>(d_y), static_cast<void *>(d_th),
                  static_cast<void *>(d_bad)})
    cudaFree(p);
  if (K == 0 && bad != INT_MAX) bad = 0;
  *first_bad = bad == INT_MAX ? -1 : bad;
  if (ms) *ms = now_ms() - t0;
  return bad == INT_MAX;
}

}  // namespace gdb
