#ifndef CANE_MODEL_HPP
#define CANE_MODEL_HPP

#include <torch/torch.h>
#include <vector>
#include <utility>
#include <cmath>
#include "korner_exact.hpp"

namespace cane {

namespace nn = torch::nn;

struct GraphConvImpl : nn::Module {
    nn::Linear lin_self, lin_neigh;

    GraphConvImpl(int64_t in, int64_t out)
        : lin_self(register_module("lin_self", nn::Linear(in, out))),
          lin_neigh(register_module("lin_neigh", nn::Linear(in, out))) {}

    torch::Tensor forward(torch::Tensor x, torch::Tensor edge_index) {
        auto n   = x.size(0);
        auto src = edge_index[0];
        auto dst = edge_index[1];

        auto msg = lin_neigh->forward(x.index_select(0, src));
        auto agg = torch::zeros({n, msg.size(1)}, msg.options());
        agg.index_add_(0, dst, msg);

        auto deg = torch::zeros({n, 1}, x.options());
        deg.index_add_(0, dst, torch::ones({dst.size(0), 1}, x.options()));
        agg = agg / deg.clamp_min(1.0);

        return torch::relu(lin_self->forward(x) + agg);
    }
};
TORCH_MODULE(GraphConv);

struct ComponentGNNImpl : nn::Module {
    nn::Linear    node_in;
    GraphConv     conv1, conv2, conv3, conv4;
    nn::LayerNorm ln1, ln2;
    nn::Linear    mlp1, mlp2, reg;

    ComponentGNNImpl(int64_t in_feat, int64_t hidden, int64_t graph_feat)
        : node_in(register_module("node_in", nn::Linear(in_feat, hidden))),
          conv1(register_module("conv1", GraphConv(hidden, hidden))),
          conv2(register_module("conv2", GraphConv(hidden, hidden))),
          conv3(register_module("conv3", GraphConv(hidden, hidden))),
          conv4(register_module("conv4", GraphConv(hidden, hidden))),
          ln1(register_module("ln1", nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          ln2(register_module("ln2", nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          mlp1(register_module("mlp1",
                nn::Linear(3 * hidden + graph_feat, hidden))),
          mlp2(register_module("mlp2",
                nn::Linear(hidden, hidden / 2))),
          reg(register_module("reg",
                nn::Linear(hidden / 2, 1))) {}

    torch::Tensor forward(torch::Tensor x,
                          torch::Tensor edge_index,
                          torch::Tensor gfeat) {
        x = torch::relu(node_in->forward(x));
        x = ln1->forward(conv1->forward(x, edge_index));
        x = ln2->forward(conv2->forward(x, edge_index));
        x = torch::relu(conv3->forward(x, edge_index));
        x = torch::relu(conv4->forward(x, edge_index));

        auto mean = x.mean(0);
        auto maxv = std::get<0>(x.max(0));
        auto sum  = x.sum(0);

        auto z = torch::cat({mean, maxv, sum, gfeat}, 0);
        z = torch::relu(mlp1->forward(z));
        z = torch::relu(mlp2->forward(z));
        return torch::sigmoid(reg->forward(z)).squeeze(-1);
    }
};
TORCH_MODULE(ComponentGNN);

inline torch::Tensor nodeFeatures(const korner::Graph& g) {
    int n = g.n;
    std::vector<std::vector<int>> adj(n);
    for (auto e : g.edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }

    std::vector<double> deg(n, 0.0), clus(n, 0.0);
    for (int v = 0; v < n; ++v) {
        deg[v] = (double)adj[v].size();
        if (adj[v].size() < 2) { clus[v] = 0.0; continue; }
        int links = 0;
        for (size_t i = 0; i < adj[v].size(); ++i)
            for (size_t j = i + 1; j < adj[v].size(); ++j) {
                int a = adj[v][i], b = adj[v][j];
                for (int u : adj[a]) if (u == b) { links++; break; }
            }
        double k = (double)adj[v].size();
        clus[v] = (2.0 * links) / (k * (k - 1.0));
    }

    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor feat = torch::zeros({n, 4}, opts);
    double denom = std::max(1.0, (double)n - 1.0);
    for (int v = 0; v < n; ++v) {
        feat[v][0] = (float)g.p[v];
        feat[v][1] = (float)(deg[v] / denom);
        feat[v][2] = (float)std::log1p(deg[v]);
        feat[v][3] = (float)clus[v];
    }
    return feat;
}

inline torch::Tensor graphFeatures(const korner::Graph& g) {
    int n = g.n;
    double m = (double)g.edges.size();
    std::vector<double> deg(n, 0.0);
    std::vector<std::vector<int>> adj(n);
    for (auto e : g.edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }
    double sum = 0.0, mxp = 0.0;
    for (int v = 0; v < n; ++v) {
        deg[v] = (double)adj[v].size();
        sum += deg[v];
        mxp = std::max(mxp, g.p[v]);
    }
    double mean = n ? sum / n : 0.0;
    double var = 0.0;
    for (double d : deg) var += (d - mean) * (d - mean);
    var = n ? var / n : 0.0;
    double dens = (n > 1) ? (2.0 * m) / ((double)n * (n - 1.0)) : 0.0;

    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    return torch::tensor({
        (float)n, (float)m, (float)dens,
        (float)mean, (float)std::sqrt(var), (float)mxp
    }, opts);
}

inline torch::Tensor edgeIndex(const korner::Graph& g) {
    auto opts = torch::TensorOptions().dtype(torch::kInt64);
    std::vector<int64_t> src, dst;
    for (auto e : g.edges) {
        src.push_back(e.first);  dst.push_back(e.second);
        src.push_back(e.second); dst.push_back(e.first);
    }
    if (src.empty()) {
        return torch::zeros({2, 0}, opts);
    }
    auto t = torch::empty({2, (int64_t)src.size()}, opts);
    for (size_t i = 0; i < src.size(); ++i) {
        t[0][i] = src[i];
        t[1][i] = dst[i];
    }
    return t;
}

} // namespace cane

#endif // CANE_MODEL_HPP
