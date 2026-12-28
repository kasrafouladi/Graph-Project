#ifndef KORNER_EXACT_HPP
#define KORNER_EXACT_HPP

#include <vector>
#include <cstdint>
#include <cmath>
#include <limits>
#include <algorithm>
#include <utility>

namespace korner {

using u64 = std::uint64_t;

struct Graph {
    int n = 0;
    std::vector<std::pair<int,int>> edges;
    std::vector<double> p;
    double H = 0.0;
};

struct ExactSolver {
    int n = 0;
    std::vector<u64> nonAdj;
    std::vector<u64> mis;
    bool overflow = false;
    std::size_t maxMIS = 200000;

    void bronk(u64 R, u64 P, u64 X) {
        if (overflow) return;
        if (!P && !X) {
            mis.push_back(R);
            if (mis.size() > maxMIS) overflow = true;
            return;
        }
        int pivot = -1, best = -1;
        for (u64 m = P | X; m; m &= m - 1) {
            int u = __builtin_ctzll(m);
            int c = __builtin_popcountll(P & nonAdj[u]);
            if (c > best) { best = c; pivot = u; }
        }
        u64 cand = P & ~nonAdj[pivot];
        for (u64 m = cand; m && !overflow; m &= m - 1) {
            int v = __builtin_ctzll(m);
            u64 bit = 1ULL << v;
            bronk(R | bit, P & nonAdj[v], X & nonAdj[v]);
            P &= ~bit;
            X |= bit;
        }
    }

    double compute(const Graph& g,
                   double eps = 1e-10,
                   int maxIter = 2000000) {
        n = g.n;
        u64 full = (n == 64) ? ~0ULL : ((1ULL << n) - 1);
        nonAdj.assign(n, 0);
        for (int v = 0; v < n; ++v) nonAdj[v] = full & ~(1ULL << v);
        for (auto e : g.edges) {
            int u = e.first, v = e.second;
            nonAdj[u] &= ~(1ULL << v);
            nonAdj[v] &= ~(1ULL << u);
        }

        mis.clear();
        overflow = false;
        bronk(0, full, 0);
        if (overflow) return std::numeric_limits<double>::quiet_NaN();

        int k = (int)mis.size();
        std::vector<double> q(k, 1.0 / k);
        std::vector<double> a(n, 0.0), w(n, 0.0), gs(k, 0.0);

        for (int it = 0; it < maxIter; ++it) {
            std::fill(a.begin(), a.end(), 0.0);
            for (int s = 0; s < k; ++s) {
                for (u64 m = mis[s]; m; m &= m - 1) {
                    a[__builtin_ctzll(m)] += q[s];
                }
            }
            for (int v = 0; v < n; ++v) {
                w[v] = (g.p[v] > 0 && a[v] > 0) ? g.p[v] / a[v] : 0.0;
            }
            double mx = 0.0;
            for (int s = 0; s < k; ++s) {
                gs[s] = 0.0;
                for (u64 m = mis[s]; m; m &= m - 1) {
                    gs[s] += w[__builtin_ctzll(m)];
                }
                mx = std::max(mx, gs[s]);
            }
            if (mx <= 0 || std::log2(mx) < eps) break;
            for (int s = 0; s < k; ++s) q[s] *= gs[s];
        }

        double H = 0.0;
        for (int v = 0; v < n; ++v) {
            if (g.p[v] > 0 && a[v] > 0) {
                H -= g.p[v] * std::log2(a[v]);
            }
        }
        return H;
    }
};

inline std::vector<std::vector<int>>
connectedComponents(int n, const std::vector<std::pair<int,int>>& edges) {
    std::vector<std::vector<int>> adj(n);
    for (auto e : edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }
    std::vector<int> comp(n, -1);
    std::vector<std::vector<int>> comps;
    for (int s = 0; s < n; ++s) {
        if (comp[s] != -1) continue;
        int cid = (int)comps.size();
        comps.emplace_back();
        std::vector<int> stack = {s};
        comp[s] = cid;
        while (!stack.empty()) {
            int v = stack.back(); stack.pop_back();
            comps[cid].push_back(v);
            for (int u : adj[v]) {
                if (comp[u] == -1) {
                    comp[u] = cid;
                    stack.push_back(u);
                }
            }
        }
    }
    return comps;
}

inline Graph induce(const Graph& g, const std::vector<int>& verts) {
    Graph s;
    s.n = (int)verts.size();
    std::vector<int> local(g.n, -1);
    for (int i = 0; i < s.n; ++i) local[verts[i]] = i;
    s.p.resize(s.n);
    for (int i = 0; i < s.n; ++i) s.p[i] = g.p[verts[i]];
    for (auto e : g.edges) {
        int u = local[e.first], v = local[e.second];
        if (u >= 0 && v >= 0) s.edges.push_back({u, v});
    }
    return s;
}

inline double computeExactAggregated(const Graph& g,
                                     ExactSolver& solver) {
    auto comps = connectedComponents(g.n, g.edges);
    double H = 0.0;
    for (auto& V : comps) {
        Graph sub = induce(g, V);
        double rho = 0.0;
        for (double pv : sub.p) rho += pv;
        if (rho <= 0.0) continue;
        for (double& pv : sub.p) pv /= rho;
        double h = solver.compute(sub);
        if (std::isnan(h)) return std::numeric_limits<double>::quiet_NaN();
        H += rho * h;
    }
    return H;
}

} // namespace korner

#endif // KORNER_EXACT_HPP
