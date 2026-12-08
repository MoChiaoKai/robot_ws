// 12-08 E1: GPU db-A* 的 CPU 版 (同一個演算法). 說明見 cpu_planner.hpp.
// 每一段都對照 planner.cu 的同名函式 (filter_node / eval_cand / dedup_old / conflicts / resolve / apply_old / insert_node).
#include "cpu_planner.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace gdb {

namespace {

constexpr int kMaxConf = 32;          // 同 planner.cu
constexpr int kMaxBinNb = 3;
constexpr unsigned long long kNoKey = ~0ull;
constexpr float kDeferF = 1e6f;

inline unsigned ordf(float f) {
  unsigned u;
  std::memcpy(&u, &f, sizeof(u));
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float wrapf(float a) {
  a = std::fmod(a + kPi, kTwoPi);
  if (a < 0.f) a += kTwoPi;
  return a - kPi;
}
inline float so2d(float a, float b) {
  const float d = std::fabs(a - b);
  return d > kPi ? kTwoPi - d : d;
}
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct HeapEntry {
  unsigned long long k;
  int id;
  unsigned ver;
};
struct HeapGreater {   // std::priority_queue 是最大堆, 反過來比 -> 取 (鍵, 編號) 最小的
  bool operator()(const HeapEntry &a, const HeapEntry &b) const { return a.k > b.k || (a.k == b.k && a.id > b.id); }
};

struct Prop {   // 舊節點的更新提案
  int n, e;
  float g;
  unsigned long long key;
};

}  // namespace

struct CpuPlanner::Impl {
  Library lib;
  Map map;
  HeuMap heu;
  RobotParams rp;
  Options opt;
  int T = 1;   // 執行緒數
  // 參數 (同 DevParams)
  float dt, vmax_abs, w_max, hl, hw, wd[4];
  float r_expand, r_novel, goal_tol;
  float cell_xy;
  int ncx, ncy, nct, n_cells;
  // 距離場 (同 k_build_sdf; 查詢模擬 texture 雙線性插值)
  int snx = 0, sny = 0;
  float sres = 0.02f;
  std::vector<float> sdf;
  // 障礙方塊的均勻格 (粗篩)
  float og = 0.25f;
  int ogx = 0, ogy = 0;
  std::vector<int> og_start, og_items;
  double t_sdf = 0, t_upload = 0;

  float jdist(float ax, float ay, float ath, float av, float aw, float bx, float by, float bth, float bv,
              float bw) const {
    return wd[0] * std::hypot(ax - bx, ay - by) + wd[1] * so2d(ath, bth) + wd[2] * std::fabs(av - bv) +
           wd[3] * std::fabs(aw - bw);
  }
  float lbt(float ax, float ay, float ath, float bx, float by, float bth) const {
    return std::max(std::hypot(ax - bx, ay - by) / vmax_abs, so2d(ath, bth) / w_max);
  }
  float tex(int i, int j) const {
    i = std::min(std::max(i, 0), snx - 1);
    j = std::min(std::max(j, 0), sny - 1);
    return sdf[size_t(j) * snx + i];
  }
  // tex2D(cudaFilterModeLinear, clamp): 座標 (x - lo) / res + 0.5, 權重是 8 位元小數的定點數
  float sdf_at(float x, float y) const {
    const float u = (x - map.lo[0]) / sres, v = (y - map.lo[1]) / sres;
    const float fu = std::floor(u), fv = std::floor(v);
    const float a = std::nearbyint((u - fu) * 256.f) / 256.f, b = std::nearbyint((v - fv) * 256.f) / 256.f;
    const int i = int(fu), j = int(fv);
    return (1.f - a) * (1.f - b) * tex(i, j) + a * (1.f - b) * tex(i + 1, j) + (1.f - a) * b * tex(i, j + 1) +
           a * b * tex(i + 1, j + 1);
  }
  void cell_of(float x, float y, float th, int &ix, int &iy, int &ik) const {
    ix = std::min(std::max(int(std::floor((x - map.lo[0]) / cell_xy)), 0), ncx - 1);
    iy = std::min(std::max(int(std::floor((y - map.lo[1]) / cell_xy)), 0), ncy - 1);
    ik = std::min(std::max(int(std::floor((wrapf(th) + kPi) / kTwoPi * nct)), 0), nct - 1);
  }
  int cell_id(int ix, int iy, int ik) const { return (ix * ncy + iy) * nct + ik; }
  // 3x3x3 鄰格 (同 dedup_old 的 lane 0..26); 回傳 -1 = 不存在
  int nb_cell(int ix, int iy, int ik, int l) const {
    const int cx = ix + l % 3 - 1, cy = iy + (l / 3) % 3 - 1, dk = l / 9 - 1;
    int ck = -1;
    if (nct >= 3) ck = (ik + dk + nct) % nct;
    else if (dk + 1 < nct) ck = dk + 1;
    if (ck < 0 || cx < 0 || cx >= ncx || cy < 0 || cy >= ncy) return -1;
    return cell_id(cx, cy, ck);
  }
  int ogc(float x, float lo, int n) const { return std::min(std::max(int(std::floor((x - lo) / og)), 0), n - 1); }
  // 車體長方形是否碰到任何障礙方塊 (SAT 同 rect_hits_box; 先用均勻格只取可能碰到的方塊)
  bool rect_hits(float x, float y, float th) const {
    float s, c;
    sincosf(th, &s, &c);
    const float ac = std::fabs(c), as = std::fabs(s);
    const float ex = ac * hl + as * hw, ey = as * hl + ac * hw;
    if (!opt.obs_grid) {   // --obs_grid 0: 不粗篩, 依序對全部方塊做 SAT (同 GPU 舊版)
      const int n = int(map.ocx.size());
      for (int o = 0; o < n; ++o) {
        const float oz = map.ohx[o], ow = map.ohy[o];
        const float dx = map.ocx[o] - x, dy = map.ocy[o] - y;
        if (std::fabs(dx) > oz + ac * hl + as * hw) continue;
        if (std::fabs(dy) > ow + as * hl + ac * hw) continue;
        if (std::fabs(dx * c + dy * s) > hl + oz * ac + ow * as) continue;
        if (std::fabs(-dx * s + dy * c) > hw + oz * as + ow * ac) continue;
        return true;
      }
      return false;
    }
    const int i0 = ogc(x - ex, map.lo[0], ogx), i1 = ogc(x + ex, map.lo[0], ogx);
    const int j0 = ogc(y - ey, map.lo[1], ogy), j1 = ogc(y + ey, map.lo[1], ogy);
    for (int i = i0; i <= i1; ++i)
      for (int j = j0; j <= j1; ++j) {
        const int cc = i * ogy + j;
        for (int k = og_start[cc]; k < og_start[cc + 1]; ++k) {
          const int o = og_items[k];
          const float oz = map.ohx[o], ow = map.ohy[o];
          const float dx = map.ocx[o] - x, dy = map.ocy[o] - y;
          if (std::fabs(dx) > oz + ac * hl + as * hw) continue;
          if (std::fabs(dy) > ow + as * hl + ac * hw) continue;
          if (std::fabs(dx * c + dy * s) > hl + oz * ac + ow * as) continue;
          if (std::fabs(-dx * s + dy * c) > hw + oz * as + ow * ac) continue;
          return true;
        }
      }
    return false;
  }
  float heur(float x, float y, float th, float v, float w) const {
    float h = lbt(x, y, th, map.goal[0], map.goal[1], map.goal[2]);
    if (opt.heuristic == 1) {
      float best = 1e8f;
      const int n = int(heu.d.size());
      for (int k = 0; k < n; ++k) {
        const float d = wd[0] * std::hypot(x - heu.x[k], y - heu.y[k]) + wd[1] * so2d(th, heu.th[k]) +
                        wd[2] * std::fabs(v - heu.v[k]) + wd[3] * std::fabs(w - heu.w[k]);
        if (d <= opt.connect_radius_h) best = std::min(best, heu.d[k] + lbt(heu.x[k], heu.y[k], heu.th[k], x, y, th));
      }
      h = std::max(h, best);
    }
    return h;
  }
};

CpuPlanner::CpuPlanner(const Library &lib, const Map &map, const HeuMap &heu, const RobotParams &rp,
                       const Options &opt)
    : impl_(new Impl) {
  Impl &I = *impl_;
  const double t0 = now_ms();
  I.lib = lib; I.map = map; I.heu = heu; I.rp = rp; I.opt = opt;
  if (opt.collision != kCollisionBox) throw std::runtime_error("--backend cpu supports only --collision box");
  I.T = std::max(1, opt.threads);
  I.dt = rp.dt;
  I.vmax_abs = std::max(std::fabs(rp.v_max), std::fabs(rp.v_min));
  I.w_max = rp.w_max;
  I.hl = rp.half_len; I.hw = rp.half_wid;
  for (int k = 0; k < 4; ++k) I.wd[k] = rp.wd[k];
  I.r_expand = opt.alpha * opt.delta;
  I.r_novel = (1.f - opt.alpha) * opt.delta;
  I.goal_tol = opt.delta_factor_goal * opt.delta;
  I.cell_xy = I.r_novel / std::max(rp.wd[0], 1e-6f);
  I.nct = rp.wd[1] > 0 ? std::max(1, int(std::floor(kTwoPi / (I.r_novel / rp.wd[1])))) : 1;
  I.ncx = int(std::ceil((map.hi[0] - map.lo[0]) / I.cell_xy)) + 1;
  I.ncy = int(std::ceil((map.hi[1] - map.lo[1]) / I.cell_xy)) + 1;
  I.n_cells = I.ncx * I.ncy * I.nct;

  // 障礙方塊均勻格: 每個方塊放進它的軸對齊外框蓋到的格 (超出地圖的夾到邊上的格, 查詢也一樣夾)
  I.ogx = int(std::ceil((map.hi[0] - map.lo[0]) / I.og)) + 1;
  I.ogy = int(std::ceil((map.hi[1] - map.lo[1]) / I.og)) + 1;
  const int n_obs = int(map.ocx.size());
  std::vector<std::vector<int>> cells(size_t(I.ogx) * I.ogy);
  for (int o = 0; o < n_obs; ++o) {
    const int i0 = I.ogc(map.ocx[o] - map.ohx[o], map.lo[0], I.ogx), i1 = I.ogc(map.ocx[o] + map.ohx[o], map.lo[0], I.ogx);
    const int j0 = I.ogc(map.ocy[o] - map.ohy[o], map.lo[1], I.ogy), j1 = I.ogc(map.ocy[o] + map.ohy[o], map.lo[1], I.ogy);
    for (int i = i0; i <= i1; ++i)
      for (int j = j0; j <= j1; ++j) cells[size_t(i) * I.ogy + j].push_back(o);
  }
  I.og_start.assign(cells.size() + 1, 0);
  for (size_t c = 0; c < cells.size(); ++c) {
    I.og_start[c + 1] = I.og_start[c] + int(cells[c].size());
    I.og_items.insert(I.og_items.end(), cells[c].begin(), cells[c].end());
  }
  I.t_upload = now_ms() - t0;

  // 距離場 (只有截斷的 K 用到: 節點位置的 clearance)
  const double t1 = now_ms();
  I.sres = opt.sdf_resolution;
  I.snx = int(std::floor((map.hi[0] - map.lo[0]) / I.sres + 1e-6)) + 1;
  I.sny = int(std::floor((map.hi[1] - map.lo[1]) / I.sres + 1e-6)) + 1;
  I.sdf.assign(size_t(I.snx) * I.sny, 10.f);
#pragma omp parallel for num_threads(I.T) schedule(static)
  for (int j = 0; j < I.sny; ++j)
    for (int i = 0; i < I.snx; ++i) {
      const float x = map.lo[0] + i * I.sres, y = map.lo[1] + j * I.sres;
      float d = 10.f;
      for (int k = 0; k < n_obs; ++k)
        d = std::min(d, std::hypot(std::max(std::fabs(x - map.ocx[k]) - map.ohx[k], 0.f),
                                   std::max(std::fabs(y - map.ocy[k]) - map.ohy[k], 0.f)));
      I.sdf[size_t(j) * I.snx + i] = d;
    }
  I.t_sdf = now_ms() - t1;
}

CpuPlanner::~CpuPlanner() { delete impl_; }
double CpuPlanner::sdf_ms() const { return impl_->t_sdf; }
double CpuPlanner::upload_ms() const { return impl_->t_upload; }

SearchResult CpuPlanner::search() {
  Impl &I = *impl_;
  const Options &opt = I.opt;
  const Library &lb = I.lib;
  const Map &map = I.map;
  const int T = I.T, N = lb.N, L = lb.L, batch = opt.batch, MN = opt.max_nodes;
  const bool topk = opt.sdf_k_narrow > 0, fb = opt.topk_fallback && topk;
  SearchResult out;
  SearchStats &st = out.stats;
  st.t_sdf_ms = I.t_sdf;
  st.t_upload_ms = I.t_upload;
  const double t0 = now_ms();

  // 節點 (SoA)
  std::vector<float> nx, ny, nth, nv, nw, ng, nh;
  std::vector<int> parent, prim, inter, open, full, next;
  std::vector<unsigned> ver;
  std::vector<unsigned long long> best;
  std::vector<int> head(I.n_cells, -1);
  for (auto *v : {&nx, &ny, &nth, &nv, &nw, &ng, &nh}) v->reserve(1 << 16);
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, HeapGreater> pq;
  auto key_of = [&](int i) {
    const float g = ng[i];
    const float f = g + nh[i] + (fb && full[i] == 2 ? kDeferF : 0.f);
    return (static_cast<unsigned long long>(ordf(f)) << 32) | ordf(-g);
  };
  auto push = [&](int i) { pq.push({key_of(i), i, ++ver[i]}); };
  auto add_node = [&](float x, float y, float th, float v, float w, float g, float h, int par, int pr, int it) {
    const int id = int(nx.size());
    nx.push_back(x); ny.push_back(y); nth.push_back(th); nv.push_back(v); nw.push_back(w);
    ng.push_back(g); nh.push_back(h);
    parent.push_back(par); prim.push_back(pr); inter.push_back(it);
    open.push_back(1); full.push_back(0); ver.push_back(0); best.push_back(kNoKey);
    int ix, iy, ik;
    I.cell_of(x, y, th, ix, iy, ik);
    const int c = I.cell_id(ix, iy, ik);
    next.push_back(head[c]);
    head[c] = id;
    push(id);
    return id;
  };
  {
    const float *s = map.start;
    add_node(s[0], s[1], s[2], s[3], s[4], 0.f,
             I.heur(s[0], s[1], s[2], opt.heu_zero_vel ? 0.f : s[3], opt.heu_zero_vel ? 0.f : s[4]) * opt.weight_heuristic,
             -1, -1, -1);
  }

  // 每輪的暫存
  std::vector<int> pop, cand_pre, cand_cnt, eoff, e_b, e_p;
  std::vector<std::vector<int>> cand(batch);
  std::vector<std::vector<float>> score(batch);
  std::vector<int> r_valid, r_prim, r_parent, r_inter, r_hasold, r_accept, r_newid, conf_cnt, conf;
  std::vector<float> r_x, r_y, r_th, r_v, r_w, r_g, r_h;
  std::vector<std::vector<Prop>> tprops(T);
  std::vector<Prop> props;
  std::vector<int> c_head(I.n_cells, -1), c_next, c_touched;   // 同一輪新節點的雜湊格
  std::vector<long> tconf_ovf(T, 0);

  int n_nodes = 1, goal_id = -1;
  int result = kEmptyQueue;
  for (;;) {
    // S1-S2 取出 f 最小的 batch 個 (open list = heap, 懶刪除); 停止條件; 終點
    double ta = now_ms();
    if (st.expands >= opt.max_expands) { result = kMaxExpands; break; }
    if (ta - t0 > opt.timelimit_ms) { result = kMaxTime; break; }
    pop.clear();
    while (int(pop.size()) < batch && !pq.empty()) {
      const HeapEntry h = pq.top();
      pq.pop();
      if (!open[h.id] || h.ver != ver[h.id]) continue;
      open[h.id] = 0;
      pop.push_back(h.id);
    }
    const int n_popped = int(pop.size());
    int gl = -1;
    for (int i = 0; i < n_popped && gl < 0; ++i) {
      const int id = pop[i];
      if (I.jdist(nx[id], ny[id], nth[id], nv[id], nw[id], map.goal[0], map.goal[1], map.goal[2], map.goal[3],
                  map.goal[4]) < I.goal_tol)
        gl = i;
    }
    double tb = now_ms();
    st.t_select_ms += tb - ta;
    if (n_popped == 0) { result = kEmptyQueue; break; }
    st.expands += n_popped;
    if (gl >= 0) { goal_id = pop[gl]; result = kSolved; break; }
    ++st.rounds;

    // S3 篩候選 (filter_node)
    cand_pre.assign(n_popped, 0);
    cand_cnt.assign(n_popped, 0);
#pragma omp parallel for num_threads(T) schedule(dynamic, 1) if (T > 1 && n_popped > 1)
    for (int b = 0; b < n_popped; ++b) {
      const int id = pop[b];
      const float x = nx[id], y = ny[id], th = nth[id], v = nv[id], w = nw[id];
      std::vector<int> &o = cand[b];
      o.clear();
      auto test = [&](int p) {
        if (!lb.enabled[p]) return;
        float d = I.wd[2] * std::fabs(v - lb.start_v[p]) + I.wd[3] * std::fabs(w - lb.start_w[p]);
        if (!lb.rot[p]) d += I.wd[1] * so2d(th, lb.start_th[p]);
        if (d <= I.r_expand) o.push_back(p);
      };
      if (opt.bins) {
        const int bn = std::min(opt.bin_neighbors, kMaxBinNb);
        const int iv0 = int(std::nearbyint(v / opt.bin_dv)), iw0 = int(std::nearbyint(w / opt.bin_dw));
        for (int a = -bn; a <= bn; ++a)
          for (int c = -bn; c <= bn; ++c) {
            const int iv = iv0 + a - lb.bin_iv0, iw = iw0 + c - lb.bin_iw0;
            if (iv < 0 || iv >= lb.bin_niv || iw < 0 || iw >= lb.bin_niw) continue;
            const int bi = iv * lb.bin_niw + iw;
            for (int k = 0; k < lb.bin_count[bi]; ++k) test(lb.bin_items[lb.bin_start[bi] + k]);
          }
      } else {
        for (int p = 0; p < N; ++p) test(p);
      }
      const int cnt = int(o.size());
      cand_pre[b] = cnt;
      // 碰撞檢查前截斷: 取 (分數大, 順序前) 的前 K 條, 保持原順序
      if (topk && cnt > 0 && !(fb && full[id])) {
        const float d0 = I.sdf_at(x, y);
        const float tt = std::min(std::max((d0 - opt.sdf_d_narrow) / (opt.sdf_d_open - opt.sdf_d_narrow), 0.f), 1.f);
        const int K = int(std::lround((1.f - tt) * opt.sdf_k_narrow + tt * opt.sdf_k_open));
        if (K < cnt) {
          std::vector<float> &sc = score[b];
          sc.resize(cnt);
          const float gx = map.goal[0], gy = map.goal[1], dg0 = std::hypot(x - gx, y - gy);
          float s, c;
          sincosf(th, &s, &c);
          for (int k = 0; k < cnt; ++k) {
            const int p = o[k], e = p * L + lb.len[p] - 1;
            float ex, ey;
            if (lb.rot[p]) { ex = x + c * lb.sx[e] - s * lb.sy[e]; ey = y + s * lb.sx[e] + c * lb.sy[e]; }
            else { ex = x + lb.sx[e]; ey = y + lb.sy[e]; }
            const float clear = std::min(I.sdf_at(ex, ey), opt.sdf_clearance_cap);
            sc[k] = clear + opt.sdf_w_progress * (dg0 - std::hypot(ex - gx, ey - gy));
          }
          std::vector<int> idx(cnt);
          std::iota(idx.begin(), idx.end(), 0);
          auto better = [&](int a, int b2) { return sc[a] > sc[b2] || (sc[a] == sc[b2] && a < b2); };
          std::nth_element(idx.begin(), idx.begin() + K, idx.end(), better);
          idx.resize(K);
          std::sort(idx.begin(), idx.end());
          for (int k = 0; k < K; ++k) idx[k] = o[idx[k]];
          o.swap(idx);
        }
      }
      cand_cnt[b] = int(o.size());
    }
    eoff.assign(n_popped + 1, 0);
    for (int b = 0; b < n_popped; ++b) {
      eoff[b + 1] = eoff[b] + cand_cnt[b];
      st.candidates += cand_pre[b];
      st.checked_pad32 += (cand_cnt[b] + 31) / 32 * 32;
    }
    const int E = eoff[n_popped];
    st.checked += E;
    e_b.resize(E); e_p.resize(E);
    for (int b = 0; b < n_popped; ++b)
      for (int k = 0; k < cand_cnt[b]; ++k) { e_b[eoff[b] + k] = b; e_p[eoff[b] + k] = cand[b][k]; }
    double tc = now_ms();
    st.t_filter_ms += tc - tb;

    // S4 檢查候選 (eval_cand)
    for (auto *v : {&r_valid, &r_prim, &r_parent, &r_inter, &r_hasold, &r_accept, &r_newid, &conf_cnt}) v->assign(E, 0);
    for (auto *v : {&r_x, &r_y, &r_th, &r_v, &r_w, &r_g, &r_h}) v->assign(E, 0.f);
    conf.resize(size_t(E) * kMaxConf);
    long nfree = 0;
#pragma omp parallel for num_threads(T) schedule(dynamic, 4) reduction(+ : nfree) if (T > 1)
    for (int e = 0; e < E; ++e) {
      const int b = e_b[e], p = e_p[e], pid = pop[b];
      const float px = nx[pid], py = ny[pid], pth = nth[pid], pv = nv[pid];
      const bool rr = lb.rot[p];
      float s = 0.f, c = 1.f;
      if (rr) sincosf(pth, &s, &c);
      auto world = [&](int q, float &wx, float &wy, float &wth) {
        if (rr) {
          wx = px + c * lb.sx[q] - s * lb.sy[q];
          wy = py + s * lb.sx[q] + c * lb.sy[q];
          wth = pth + lb.sth[q];
        } else {
          wx = px + lb.sx[q];
          wy = py + lb.sy[q];
          wth = lb.sth[q];
        }
      };
      const int len = lb.len[p], base = p * L;
      bool bad = false;
      for (int t = 0; t < len && !bad; ++t) {
        float wx, wy, wth;
        world(base + t, wx, wy, wth);
        if (wx < map.lo[0] || wx > map.hi[0] || wy < map.lo[1] || wy > map.hi[1]) bad = true;
        else if (I.rect_hits(wx, wy, wth)) bad = true;
      }
      if (bad) { r_valid[e] = 0; continue; }
      int chosen = -1;
      for (int j = 0; j < 4 && chosen < 0; ++j) {
        const int idx = int(float(j + 1) / 5.f * float(len));
        if (idx >= len) continue;
        float wx, wy, wth;
        world(base + idx, wx, wy, wth);
        if (I.jdist(wx, wy, wrapf(wth), lb.sv[base + idx], lb.sw[base + idx], map.goal[0], map.goal[1], map.goal[2],
                    map.goal[3], map.goal[4]) <= I.goal_tol)
          chosen = idx;
      }
      const int te = chosen >= 0 ? chosen : len - 1, q = base + te;
      float cx, cy, cth;
      world(q, cx, cy, cth);
      cth = wrapf(cth);
      const float qv = opt.heu_zero_vel ? 0.f : lb.sv[q], qw = opt.heu_zero_vel ? 0.f : lb.sw[q];
      const float h = I.heur(cx, cy, cth, qv, qw);
      float cm = te * I.dt;
      if (opt.weight_jerk > 0.f) {
        float jj = 0.f;
        if (opt.jerk_junction) {   // junction_jerk
          const int pp = prim[pid];
          if (pp >= 0 && len >= 2) {
            const int pte = inter[pid] >= 0 ? inter[pid] : lb.len[pp] - 1;
            if (pte >= 1) {
              const int a = pp * L + pte, bq = base + 1;
              const float da = lb.ua[bq] - lb.ua[a], db = lb.ub[bq] - lb.ub[a];
              jj = (da * da + db * db) / I.dt;
            }
          }
        }
        cm += opt.weight_jerk * (lb.jerk[q] + jj);
      }
      if (opt.weight_reverse > 0.f) cm += opt.weight_reverse * lb.rev[q];
      if (opt.weight_turn > 0.f) cm += opt.weight_turn * lb.turn[q];
      if (opt.weight_gear > 0.f) {
        const int psign = std::fabs(pv) > 0.05f ? (pv > 0.f ? 1 : -1) : 0, fi = lb.fs_idx[p];
        int gears = lb.gint[q];
        if (psign != 0 && fi >= 0 && fi <= te && lb.fs_sign[p] != psign) ++gears;
        cm += opt.weight_gear * gears;
      }
      float sx0, sy0, sth0;
      world(base, sx0, sy0, sth0);
      const float gap = I.lbt(px, py, pth, sx0, sy0, wrapf(sth0));
      r_valid[e] = 1;
      r_x[e] = cx; r_y[e] = cy; r_th[e] = cth;
      r_v[e] = lb.sv[q]; r_w[e] = lb.sw[q];
      r_g[e] = ng[pid] + cm + opt.cost_delta_factor * gap;
      r_h[e] = h * opt.weight_heuristic;
      r_prim[e] = p; r_parent[e] = pid; r_inter[e] = chosen;
      ++nfree;
    }
    st.collision_free += nfree;
    double td = now_ms();
    st.t_eval_ms += td - tc;
    st.t_eval_kernel_ms += td - tc;

    // 有退路的截斷
    if (fb)
      for (int b = 0; b < n_popped; ++b) {
        const int id = pop[b];
        if (full[id]) {
          if (full[id] == 2) ++st.topk_deferred;
          full[id] = 1;
          continue;
        }
        if (cand_cnt[b] >= cand_pre[b]) continue;
        int nf = 0;
        for (int e = eoff[b]; e < eoff[b + 1]; ++e) nf += r_valid[e];
        full[id] = nf == 0 ? 1 : 2;
        open[id] = 1;
        push(id);
        if (nf == 0) ++st.topk_fallbacks;
      }

    // S5 和舊節點去重 (dedup_old)
    for (auto &v : tprops) v.clear();
#pragma omp parallel num_threads(T) if (T > 1)
    {
      std::vector<Prop> &my = tprops[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 8)
      for (int e = 0; e < E; ++e) {
        if (!r_valid[e]) continue;
        const float x = r_x[e], y = r_y[e], th = r_th[e], v = r_v[e], w = r_w[e], g = r_g[e];
        const bool chosen = r_inter[e] >= 0;
        int ix, iy, ik;
        I.cell_of(x, y, th, ix, iy, ik);
        bool has = false;
        for (int l = 0; l < 27; ++l) {
          const int cc = I.nb_cell(ix, iy, ik, l);
          if (cc < 0) continue;
          for (int n = head[cc]; n >= 0; n = next[n]) {
            if (I.jdist(x, y, th, v, w, nx[n], ny[n], nth[n], nv[n], nw[n]) > I.r_novel) continue;
            has = true;
            if (chosen) continue;
            const float tent = g + I.lbt(x, y, th, nx[n], ny[n], nth[n]);
            if (tent < ng[n]) my.push_back({n, e, tent, (static_cast<unsigned long long>(ordf(tent)) << 32) | unsigned(e)});
          }
        }
        r_hasold[e] = has;
      }
    }
    props.clear();
    for (auto &v : tprops) props.insert(props.end(), v.begin(), v.end());
    for (const Prop &pr : props) best[pr.n] = std::min(best[pr.n], pr.key);

    // S6 同一輪新節點之間的近鄰 (conflicts): 符合條件的 j 依編號放進雜湊格, 每條 e 查 27 格, 取編號 < e 的前 32 個
    c_next.assign(E, -1);
    for (int j = E - 1; j >= 0; --j) {   // 倒著插入 -> 每格的串列由小到大
      if (!(r_valid[j] && (!r_hasold[j] || r_inter[j] >= 0))) continue;
      int ix, iy, ik;
      I.cell_of(r_x[j], r_y[j], r_th[j], ix, iy, ik);
      const int cc = I.cell_id(ix, iy, ik);
      if (c_head[cc] < 0) c_touched.push_back(cc);
      c_next[j] = c_head[cc];
      c_head[cc] = j;
    }
    long conf_ovf = 0;
#pragma omp parallel for num_threads(T) schedule(dynamic, 8) reduction(+ : conf_ovf) if (T > 1)
    for (int e = 0; e < E; ++e) {
      if (!r_valid[e]) continue;
      const float x = r_x[e], y = r_y[e], th = r_th[e], v = r_v[e], w = r_w[e];
      int ix, iy, ik;
      I.cell_of(x, y, th, ix, iy, ik);
      int found[27 * 64];
      int nf = 0;
      std::vector<int> big;
      for (int l = 0; l < 27; ++l) {
        const int cc = I.nb_cell(ix, iy, ik, l);
        if (cc < 0) continue;
        for (int j = c_head[cc]; j >= 0 && j < e; j = c_next[j]) {
          if (I.jdist(x, y, th, v, w, r_x[j], r_y[j], r_th[j], r_v[j], r_w[j]) > I.r_novel) continue;
          if (nf < 27 * 64) found[nf++] = j;
          else big.push_back(j);
        }
      }
      if (!big.empty()) { big.insert(big.end(), found, found + nf); }
      int *beg = big.empty() ? found : big.data();
      const int total = big.empty() ? nf : int(big.size());
      const int keepn = std::min(total, kMaxConf);
      std::partial_sort(beg, beg + keepn, beg + total);
      for (int k = 0; k < keepn; ++k) conf[size_t(e) * kMaxConf + k] = beg[k];
      conf_cnt[e] = keepn;
      if (total > kMaxConf) ++conf_ovf;
    }
    for (int cc : c_touched) c_head[cc] = -1;
    c_touched.clear();
    st.conflict_overflow += conf_ovf;
    double te_ = now_ms();

    // S7 依固定順序決定插入 (resolve, 逐條)
    int a = 0;
    long upd = 0;
    for (int e = 0; e < E; ++e) {
      if (!r_valid[e]) { r_accept[e] = 0; continue; }
      const bool chosen = r_inter[e] >= 0;
      const int nc = conf_cnt[e];
      const int *cf = conf.data() + size_t(e) * kMaxConf;
      bool any_acc = false;
      for (int k = 0; k < nc && !any_acc; ++k) any_acc = r_accept[cf[k]];
      const bool accept = chosen || (!r_hasold[e] && !any_acc);
      if (!accept) {
        const float x = r_x[e], y = r_y[e], th = r_th[e], g = r_g[e];
        for (int k = 0; k < nc; ++k) {
          const int j = cf[k];
          if (!r_accept[j]) continue;
          const float tent = g + I.lbt(x, y, th, r_x[j], r_y[j], r_th[j]);
          if (tent < r_g[j]) {
            r_g[j] = tent; r_parent[j] = r_parent[e]; r_prim[j] = r_prim[e]; r_inter[j] = -1;
            ++upd;
          }
        }
      }
      r_accept[e] = accept;
      if (accept) r_newid[e] = n_nodes + a++;
    }
    double tf = now_ms();
    st.t_resolve_ms += tf - te_;

    // S8 更新舊節點 (apply_old) + 插入新節點 (insert_node)
    long upd_old = 0;
    for (const Prop &pr : props)
      if (best[pr.n] == pr.key) {
        const int n = pr.n;
        ng[n] = pr.g; parent[n] = r_parent[pr.e]; prim[n] = r_prim[pr.e]; inter[n] = -1;
        open[n] = 1;
        full[n] = 0;
        push(n);
        ++upd_old;
      }
    for (const Prop &pr : props) best[pr.n] = kNoKey;
    bool pool_full = false;
    for (int e = 0; e < E; ++e) {
      if (!r_valid[e] || !r_accept[e]) continue;
      if (r_newid[e] >= MN) { pool_full = true; continue; }
      add_node(r_x[e], r_y[e], r_th[e], r_v[e], r_w[e], r_g[e], r_h[e], r_parent[e], r_prim[e], r_inter[e]);
    }
    st.inserted += a;
    st.updated += upd + upd_old;
    n_nodes += a;
    st.t_dedup_ms += now_ms() - td;
    if (pool_full || n_nodes >= MN) {
      n_nodes = std::min(n_nodes, MN);
      result = kNodePoolFull;
      break;
    }
  }

  // 沿父節點走回起點
  out.status = result;
  st.nodes = n_nodes;
  if (result == kSolved) {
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
  st.t_search_ms = now_ms() - t0;
  return out;
}

}  // namespace gdb
