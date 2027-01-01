#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

// ---------------- Standard GNN (raw H, whole graph) ----------------
struct StandardGNNImpl : nn::Module {
    nn::Linear    node_in{nullptr};
    GraphConv     conv1{nullptr}, conv2{nullptr}, conv3{nullptr}, conv4{nullptr};
    nn::LayerNorm ln1{nullptr}, ln2{nullptr};
    nn::Linear    mlp1{nullptr}, mlp2{nullptr}, head{nullptr};

    StandardGNNImpl(int64_t in_feat, int64_t hidden, int64_t g_feat)
        : node_in(register_module("node_in", nn::Linear(in_feat, hidden))),
          conv1(register_module("conv1", GraphConv(hidden, hidden))),
          conv2(register_module("conv2", GraphConv(hidden, hidden))),
          conv3(register_module("conv3", GraphConv(hidden, hidden))),
          conv4(register_module("conv4", GraphConv(hidden, hidden))),
          ln1(register_module("ln1",
              nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          ln2(register_module("ln2",
              nn::LayerNorm(nn::LayerNormOptions({hidden})))),
          mlp1(register_module("mlp1",
              nn::Linear(3 * hidden + g_feat, hidden))),
          mlp2(register_module("mlp2", nn::Linear(hidden, hidden / 2))),
          head(register_module("head", nn::Linear(hidden / 2, 1))) {}

    torch::Tensor forward(torch::Tensor x, torch::Tensor ei, torch::Tensor gf) {
        x = torch::relu(node_in->forward(x));
        x = ln1->forward(conv1->forward(x, ei));
        x = ln2->forward(conv2->forward(x, ei));
        x = torch::relu(conv3->forward(x, ei));
        x = torch::relu(conv4->forward(x, ei));
        auto mean = x.mean(0);
        auto maxv = std::get<0>(x.max(0));
        auto sum  = x.sum(0);
        auto z = torch::cat({mean, maxv, sum, gf}, 0);
        z = torch::relu(mlp1->forward(z));
        z = torch::relu(mlp2->forward(z));
        return head->forward(z).squeeze(-1);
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
            g.edges.push_back({stoi(parts[i].substr(0, c)),
                               stoi(parts[i].substr(c + 1))});
        }
        out.push_back({fam, std::move(g)});
    }
    return out;
}

static double predictWhole(const Graph& g, StandardGNN& model) {
    torch::NoGradGuard ng;
    return model->forward(cane::nodeFeatures(g),
                          cane::edgeIndex(g),
                          cane::graphFeatures(g)).item<double>();
}

int main(int argc, char** argv) {
    int seed = (argc >= 2) ? atoi(argv[1]) : 42;
    torch::manual_seed(seed);
    cout << "seed = " << seed << '\n';

    auto all = loadCSV("korner_dataset.csv");
    vector<pair<string, Graph>> connected, disconnected;
    for (auto& [fam, g] : all) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back({fam, g});
        else                   disconnected.push_back({fam, g});
    }
    cout << "Connected: " << connected.size()
         << "  Disconnected: " << disconnected.size() << '\n';

    // ---- Same fixed split ----
    shuffle(connected.begin(), connected.end(), mt19937(12345));
    size_t n_test = 42, n_val = 40;
    size_t n_train = connected.size() - n_test - n_val;

    vector<pair<string, Graph>> trainG(
        connected.begin(), connected.begin() + n_train);
    vector<pair<string, Graph>> valG(
        connected.begin() + n_train,
        connected.begin() + n_train + n_val);
    vector<pair<string, Graph>> testG(
        connected.begin() + n_train + n_val, connected.end());

    cout << "Split: train=" << trainG.size()
         << "  val=" << valG.size()
         << "  test=" << testG.size() << '\n';

    StandardGNN model(4, 128, 6);
    auto opt = std::make_unique<torch::optim::Adam>(
        model->parameters(), torch::optim::AdamOptions(1e-3));

    string bestPath = "baseline_best_seed" + to_string(seed) + ".pt";
    double best_val = numeric_limits<double>::infinity();
    const int EPOCHS = 200;

    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        model->train();
        for (auto& [fam, g] : trainG) {
            if (g.n < 2) continue;
            auto pred = model->forward(cane::nodeFeatures(g),
                                       cane::edgeIndex(g),
                                       cane::graphFeatures(g));
            auto target = torch::tensor((float)g.H,
                torch::TensorOptions().dtype(torch::kFloat32));
            auto loss = torch::mse_loss(pred, target);
            opt->zero_grad(); loss.backward(); opt->step();
        }

        model->eval();
        double valLoss = 0.0;
        {
            torch::NoGradGuard ng;
            int count = 0;
            for (auto& [fam, g] : valG) {
                if (g.n < 2) continue;
                auto pred = model->forward(cane::nodeFeatures(g),
                                           cane::edgeIndex(g),
                                           cane::graphFeatures(g));
                auto target = torch::tensor((float)g.H,
                    torch::TensorOptions().dtype(torch::kFloat32));
                valLoss += torch::mse_loss(pred, target).item<double>();
                count++;
            }
            valLoss /= std::max(1, count);
        }
        if (valLoss < best_val) {
            best_val = valLoss;
            torch::save(model, bestPath);
        }
        if (epoch % 10 == 0 || epoch == EPOCHS - 1)
            cout << "epoch " << setw(3) << epoch
                 << "  val " << fixed << setprecision(6) << valLoss << '\n'
                 << flush;
    }

    torch::load(model, bestPath);
    model->eval();

    // ---- Evaluate on test (42) ----
    vector<double> tc, pc;
    for (auto& [fam, g] : testG) {
        if (g.n < 2) continue;
        tc.push_back(g.H);
        pc.push_back(predictWhole(g, model));
    }
    auto mc = computeMetrics(pc, tc);

    // ---- Evaluate on disconnected (544, whole graph, no decomposition) ----
    vector<double> td, pd;
    for (auto& [fam, g] : disconnected) {
        td.push_back(g.H);
        pd.push_back(predictWhole(g, model));
    }
    auto md = computeMetrics(pd, td);

    cout << "\n=== Baseline GNN — TEST connected (" << testG.size() << ") ===\n";
    cout << "MAE="  << fixed << setprecision(4) << mc.mae
         << "  RMSE=" << mc.rmse
         << "  R2="   << mc.r2
         << "  max="  << mc.maxErr << '\n';

    cout << "\n=== Baseline GNN — disconnected (whole, NO decomp) ===\n";
    cout << "MAE="  << md.mae
         << "  RMSE=" << md.rmse
         << "  R2="   << md.r2
         << "  max="  << md.maxErr << '\n';

    ofstream sum("baseline_seed" + to_string(seed) + "_summary.txt");
    sum << "seed " << seed << '\n'
        << "test_connected_mae " << mc.mae << '\n'
        << "test_connected_rmse " << mc.rmse << '\n'
        << "test_connected_r2 " << mc.r2 << '\n'
        << "disconnected_mae " << md.mae << '\n'
        << "disconnected_rmse " << md.rmse << '\n'
        << "disconnected_r2 " << md.r2 << '\n';
    sum.close();
    cout << "\nSummary written to baseline_seed" << seed << "_summary.txt\n";
    return 0;
}