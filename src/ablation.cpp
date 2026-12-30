#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

// ---------- Ablation-configurable model ----------
struct AblationGNNImpl : nn::Module {
    nn::Linear    node_in{nullptr};
    vector<GraphConv> convs;
    nn::LayerNorm ln1a{nullptr}, ln2a{nullptr};
    nn::Linear    mlp1{nullptr}, mlp2{nullptr}, reg{nullptr};

    int  num_layers;
    bool use_ratio;
    bool use_graph_feat;
    bool use_p_feat;
    bool use_ln;

    AblationGNNImpl(int64_t in_feat, int64_t hidden,
                    int nl, bool ratio, bool gfeat, bool pfeat, bool ln)
        : num_layers(nl), use_ratio(ratio),
          use_graph_feat(gfeat), use_p_feat(pfeat), use_ln(ln) {
        node_in = register_module("node_in", nn::Linear(in_feat, hidden));
        for (int i = 0; i < nl; ++i)
            convs.push_back(register_module("conv" + to_string(i),
                                            GraphConv(hidden, hidden)));
        if (ln) {
            ln1a = register_module("ln1a",
                nn::LayerNorm(nn::LayerNormOptions({hidden})));
            ln2a = register_module("ln2a",
                nn::LayerNorm(nn::LayerNormOptions({hidden})));
        }
        int64_t g_size = gfeat ? 6 : 0;
        mlp1 = register_module("mlp1",
            nn::Linear(3 * hidden + g_size, hidden));
        mlp2 = register_module("mlp2", nn::Linear(hidden, hidden / 2));
        reg  = register_module("reg",  nn::Linear(hidden / 2, 1));
    }

    torch::Tensor forward(torch::Tensor x, torch::Tensor ei, torch::Tensor gfeat) {
        x = torch::relu(node_in->forward(x));
        for (int i = 0; i < num_layers; ++i) {
            x = convs[i]->forward(x, ei);
            if (use_ln && i < 2) x = (i == 0 ? ln1a : ln2a)->forward(x);
            if (i < num_layers - 1) x = torch::relu(x);
        }
        auto mean = x.mean(0);
        auto maxv = std::get<0>(x.max(0));
        auto sum  = x.sum(0);
        auto z = use_graph_feat
            ? torch::cat({mean, maxv, sum, gfeat}, 0)
            : torch::cat({mean, maxv, sum}, 0);
        z = torch::relu(mlp1->forward(z));
        z = torch::relu(mlp2->forward(z));
        auto out = reg->forward(z).squeeze(-1);
        return use_ratio ? torch::sigmoid(out) : out;
    }
};
TORCH_MODULE(AblationGNN);

// ---------- Metrics ----------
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

// ---------- CSV loader ----------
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

// Node features with configurable p_v inclusion.
static torch::Tensor nodeFeat(const Graph& g, bool use_p_feat) {
    auto f = cane::nodeFeatures(g);
    if (use_p_feat) return f;
    auto f2 = f.clone();
    f2.slice(1, 0, 1).zero_();   // zero the p_v column
    return f2;
}

static double predictConnected(const Graph& g, AblationGNN& model,
                               bool use_ratio, bool use_graph_feat,
                               bool use_p_feat) {
    torch::NoGradGuard ng;
    auto x  = nodeFeat(g, use_p_feat);
    auto ei = cane::edgeIndex(g);
    auto gf = use_graph_feat ? cane::graphFeatures(g)
                             : torch::zeros({6},
                                 torch::TensorOptions().dtype(torch::kFloat32));
    auto raw = model->forward(x, ei, gf).item<double>();
    double log2n = std::log2((double)g.n);
    return use_ratio ? raw * log2n : raw;
}

static double predictAggregated(const Graph& g, AblationGNN& model,
                                bool use_ratio, bool use_graph_feat,
                                bool use_p_feat) {
    auto comps = connectedComponents(g.n, g.edges);
    double total = 0.0;
    torch::NoGradGuard ng;
    for (auto& V : comps) {
        Graph sub = induce(g, V);
        double rho = 0.0;
        for (double pv : sub.p) rho += pv;
        if (rho <= 0.0) continue;
        for (double& pv : sub.p) pv /= rho;
        if (sub.n < 2) continue;
        auto x  = nodeFeat(sub, use_p_feat);
        auto ei = cane::edgeIndex(sub);
        auto gf = use_graph_feat
            ? cane::graphFeatures(sub)
            : torch::zeros({6},
                torch::TensorOptions().dtype(torch::kFloat32));
        auto raw = model->forward(x, ei, gf).item<double>();
        double log2n = std::log2((double)sub.n);
        double h = use_ratio ? raw * log2n : raw;
        total += rho * h;
    }
    return total;
}

// Filename-safe version of a variant name.
static string slug(const string& s) {
    string r;
    for (char c : s) r += (c == ' ' ? '_' : c);
    return r;
}

struct Variant {
    string name;
    int  num_layers;
    bool use_ratio;
    bool use_graph_feat;
    bool use_p_feat;
    bool use_ln;
};

int main() {
    auto all = loadCSV("korner_dataset.csv");
    vector<Graph> connected, disconnected;
    for (auto& [fam, g] : all) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back(g);
        else                   disconnected.push_back(g);
    }
    cout << "Connected: " << connected.size()
         << "  Disconnected: " << disconnected.size() << '\n';

    vector<Graph> items;
    for (auto& g : connected) if (g.n >= 2) items.push_back(g);
    shuffle(items.begin(), items.end(), mt19937(12345));
    size_t split = (size_t)(0.85 * items.size());
    vector<Graph> train(items.begin(), items.begin() + split);
    vector<Graph> val  (items.begin() + split, items.end());
    cout << "Train: " << train.size() << "  Val: " << val.size() << '\n';

    vector<Variant> variants = {
        {"full CANE",         4, true,  true,  true,  true},
        {"no ratio",          4, false, true,  true,  true},
        {"no graph features", 4, true,  false, true,  true},
        {"no p_v feature",    4, true,  true,  false, true},
        {"2 layers",          2, true,  true,  true,  true},
        {"no LayerNorm",      4, true,  true,  true,  false},
    };

    cout << "\n";
    cout << left << setw(22) << "variant"
         << setw(12) << "conn MAE" << setw(10) << "conn R2"
         << setw(12) << "disc MAE" << setw(10) << "disc R2" << '\n';
    cout << string(66, '-') << '\n';

    for (auto& v : variants) {
        string ckpt = "ablation_" + slug(v.name) + "_best.pt";
        AblationGNN model(4, 128, v.num_layers, v.use_ratio,
                          v.use_graph_feat, v.use_p_feat, v.use_ln);
        auto opt = std::make_unique<torch::optim::Adam>(
            model->parameters(), torch::optim::AdamOptions(1e-3));

        double best_val = numeric_limits<double>::infinity();
        const int EPOCHS = 200;

        for (int epoch = 0; epoch < EPOCHS; ++epoch) {
            model->train();
            double trainLoss = 0.0;
            for (auto& g : train) {
                auto x  = nodeFeat(g, v.use_p_feat);
                auto ei = cane::edgeIndex(g);
                auto gf = v.use_graph_feat
                    ? cane::graphFeatures(g)
                    : torch::zeros({6},
                        torch::TensorOptions().dtype(torch::kFloat32));
                auto pred = model->forward(x, ei, gf);
                double log2n = std::log2((double)g.n);
                float target = v.use_ratio ? (float)(g.H / log2n)
                                           : (float)g.H;
                auto loss = torch::mse_loss(pred,
                    torch::tensor(target,
                        torch::TensorOptions().dtype(torch::kFloat32)));
                opt->zero_grad(); loss.backward(); opt->step();
                trainLoss += loss.item<double>();
            }
            trainLoss /= std::max<size_t>(1, train.size());

            model->eval();
            double valLoss = 0.0;
            {
                torch::NoGradGuard ng;
                for (auto& g : val) {
                    auto x  = nodeFeat(g, v.use_p_feat);
                    auto ei = cane::edgeIndex(g);
                    auto gf = v.use_graph_feat
                        ? cane::graphFeatures(g)
                        : torch::zeros({6},
                            torch::TensorOptions().dtype(torch::kFloat32));
                    auto pred = model->forward(x, ei, gf);
                    double log2n = std::log2((double)g.n);
                    float target = v.use_ratio ? (float)(g.H / log2n)
                                               : (float)g.H;
                    valLoss += torch::mse_loss(pred,
                        torch::tensor(target,
                            torch::TensorOptions().dtype(torch::kFloat32))).item<double>();
                }
                valLoss /= std::max<size_t>(1, val.size());
            }
            if (valLoss < best_val) {
                best_val = valLoss;
                torch::save(model, ckpt);
            }
        }

        // Load best and evaluate
        torch::load(model, ckpt);
        model->eval();

        vector<double> tc, pc, td, pd;
        for (auto& g : connected) {
            if (g.n < 2) continue;
            tc.push_back(g.H);
            pc.push_back(predictConnected(g, model, v.use_ratio,
                                          v.use_graph_feat, v.use_p_feat));
        }
        for (auto& g : disconnected) {
            td.push_back(g.H);
            pd.push_back(predictAggregated(g, model, v.use_ratio,
                                           v.use_graph_feat, v.use_p_feat));
        }
        auto mc = computeMetrics(pc, tc);
        auto md = computeMetrics(pd, td);
        cout << left << setw(22) << v.name
             << setw(12) << fixed << setprecision(4) << mc.mae
             << setw(10) << mc.r2
             << setw(12) << md.mae
             << setw(10) << md.r2 << '\n' << flush;
    }

    return 0;
}