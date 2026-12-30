#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

// ---------- Standard GNN ----------
struct StandardGNNImpl : nn::Module {
    nn::Linear node_in;
    GraphConv  conv1, conv2, conv3, conv4;
    nn::LayerNorm ln1, ln2;
    nn::Linear mlp1, mlp2, head;

    StandardGNNImpl(int64_t in_feat, int64_t hidden, int64_t g_feat)
        : node_in(register_module("node_in", nn::Linear(in_feat, hidden))),
          conv1(register_module("conv1", GraphConv(hidden, hidden))),
          conv2(register_module("conv2", GraphConv(hidden, hidden))),
          conv3(register_module("conv3", GraphConv(hidden, hidden))),
          conv4(register_module("conv4", GraphConv(hidden, hidden))),
          ln1(register_module("ln1", nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          ln2(register_module("ln2", nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          mlp1(register_module("mlp1", nn::Linear(3 * hidden + g_feat, hidden))),
          mlp2(register_module("mlp2", nn::Linear(hidden, hidden / 2))),
          head(register_module("head", nn::Linear(hidden / 2, 1))) {}

    // Predicts raw H_K (no ratio parametrization, no decomposition).
    torch::Tensor forward(torch::Tensor x, torch::Tensor ei, torch::Tensor gfeat) {
        x = torch::relu(node_in->forward(x));
        x = ln1->forward(conv1->forward(x, ei));
        x = ln2->forward(conv2->forward(x, ei));
        x = torch::relu(conv3->forward(x, ei));
        x = torch::relu(conv4->forward(x, ei));
        auto mean = x.mean(0);
        auto maxv = std::get<0>(x.max(0));
        auto sum  = x.sum(0);
        auto z = torch::cat({mean, maxv, sum, gfeat}, 0);
        z = torch::relu(mlp1->forward(z));
        z = torch::relu(mlp2->forward(z));
        return head->forward(z).squeeze(-1);   // raw H, not ratio
    }
};
TORCH_MODULE(StandardGNN);

struct Metrics { double mae = 0, rmse = 0, r2 = 0, maxErr = 0; int n = 0; };

static Metrics computeMetrics(const vector<double>& p, const vector<double>& t) {
    Metrics m; m.n = (int)p.size(); if (m.n == 0) return m;
    double mean = 0, sa = 0, ss = 0, mx = 0;
    for (double y : t) mean += y; mean /= m.n;
    double st = 0;
    for (int i = 0; i < m.n; ++i) {
        double e = p[i] - t[i];
        sa += fabs(e); ss += e * e;
        mx = max(mx, fabs(e));
        st += (t[i] - mean) * (t[i] - mean);
    }
    m.mae = sa / m.n; m.rmse = sqrt(ss / m.n);
    m.maxErr = mx;
    m.r2 = (st > 0) ? 1.0 - ss / st : 0.0;
    return m;
}

static vector<pair<string, Graph>> loadCSV(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << '\n'; exit(1); }
    string line; getline(in, line);
    vector<pair<string, Graph>> out;
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> parts;
        size_t start = 0;
        while (true) {
            size_t pos = line.find(',', start);
            if (pos == string::npos) { parts.push_back(line.substr(start)); break; }
            parts.push_back(line.substr(start, pos - start));
            start = pos + 1;
        }
        if (parts.size() < 4) continue;
        string fam = parts[0];
        Graph g;
        g.n = stoi(parts[1]);
        g.p.assign(g.n, 1.0 / g.n);
        g.H = stod(parts[3]);
        for (size_t i = 4; i < parts.size(); ++i) {
            if (parts[i].empty()) continue;
            auto c = parts[i].find(':');
            if (c == string::npos) continue;
            int u = stoi(parts[i].substr(0, c));
            int v = stoi(parts[i].substr(c + 1));
            g.edges.push_back({u, v});
        }
        out.push_back({fam, std::move(g)});
    }
    return out;
}

static double predictWholeGraph(const Graph& g, StandardGNN& model) {
    torch::NoGradGuard ng;
    return model->forward(cane::nodeFeatures(g),
                          cane::edgeIndex(g),
                          cane::graphFeatures(g)).item<double>();
}

int main(int argc, char** argv) {
    auto all = loadCSV("korner_dataset.csv");
    cout << "Loaded " << all.size() << " graphs\n";

    vector<pair<string, Graph>> connected, disconnected;
    for (auto& [fam, g] : all) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back({fam, g});
        else                   disconnected.push_back({fam, g});
    }
    cout << "Connected: " << connected.size()
         << "  Disconnected: " << disconnected.size() << '\n';

    // Build training items from connected graphs
    vector<pair<Graph, double>> items;
    for (auto& [fam, g] : connected) if (g.n >= 2) items.push_back({g, g.H});
    shuffle(items.begin(), items.end(), mt19937(12345));
    size_t split = (size_t)(0.85 * items.size());
    vector<pair<Graph, double>> train(items.begin(), items.begin() + split);
    vector<pair<Graph, double>> val  (items.begin() + split, items.end());
    cout << "Train: " << train.size() << "  Val: " << val.size() << '\n';

    StandardGNN model(4, 128, 6);
    auto opt = std::make_unique<torch::optim::Adam>(
        model->parameters(), torch::optim::AdamOptions(1e-3));

    const int EPOCHS = 200;
    double best_val = numeric_limits<double>::infinity();
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        model->train();
        double trainLoss = 0.0;
        for (auto& [g, H] : train) {
            auto pred = model->forward(cane::nodeFeatures(g),
                                       cane::edgeIndex(g),
                                       cane::graphFeatures(g));
            auto target = torch::tensor((float)H,
                torch::TensorOptions().dtype(torch::kFloat32));
            auto loss = torch::mse_loss(pred, target);
            opt->zero_grad(); loss.backward(); opt->step();
            trainLoss += loss.item<double>();
        }
        trainLoss /= std::max<size_t>(1, train.size());

        model->eval();
        double valLoss = 0.0;
        {
            torch::NoGradGuard ng;
            for (auto& [g, H] : val) {
                auto pred = model->forward(cane::nodeFeatures(g),
                                           cane::edgeIndex(g),
                                           cane::graphFeatures(g));
                auto target = torch::tensor((float)H,
                    torch::TensorOptions().dtype(torch::kFloat32));
                valLoss += torch::mse_loss(pred, target).item<double>();
            }
            valLoss /= std::max<size_t>(1, val.size());
        }
        if (valLoss < best_val) {
            best_val = valLoss;
            torch::save(model, "baseline_gnn_best.pt");
        }
        if (epoch % 10 == 0 || epoch == EPOCHS - 1)
            cout << "epoch " << setw(3) << epoch
                 << "  train " << fixed << setprecision(6) << trainLoss
                 << "  val "   << valLoss << '\n' << flush;
    }

    torch::save(model, "baseline_gnn.pt");

    // ---------- Evaluation ----------
    torch::load(model, "baseline_gnn_best.pt");
    model->eval();

    cout << "\n=== Baseline GNN — connected (whole-graph) ===\n";
    vector<double> t_c, p_c;
    for (auto& [fam, g] : connected) {
        if (g.n < 2) continue;
        t_c.push_back(g.H);
        p_c.push_back(predictWholeGraph(g, model));
    }
    auto mc = computeMetrics(p_c, t_c);
    cout << "MAE=" << mc.mae << "  RMSE=" << mc.rmse
         << "  R2=" << mc.r2 << "  max=" << mc.maxErr << '\n';

    cout << "\n=== Baseline GNN — disconnected (whole-graph, NO decomposition) ===\n";
    vector<double> t_d, p_d;
    for (auto& [fam, g] : disconnected) {
        t_d.push_back(g.H);
        p_d.push_back(predictWholeGraph(g, model));
    }
    auto md = computeMetrics(p_d, t_d);
    cout << "MAE=" << md.mae << "  RMSE=" << md.rmse
         << "  R2=" << md.r2 << "  max=" << md.maxErr << '\n';

    return 0;
}