#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

// ---------------- Common encoder, no head activation ----------------
struct FactGNNImpl : nn::Module {
    nn::Linear    node_in{nullptr};
    GraphConv     conv1{nullptr}, conv2{nullptr}, conv3{nullptr}, conv4{nullptr};
    nn::LayerNorm ln1{nullptr}, ln2{nullptr};
    nn::Linear    mlp1{nullptr}, mlp2{nullptr}, head{nullptr};

    FactGNNImpl(int64_t in_feat, int64_t hidden, int64_t g_feat)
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

    torch::Tensor forward_raw(torch::Tensor x, torch::Tensor ei,
                              torch::Tensor gf) {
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
TORCH_MODULE(FactGNN);

// ---------------- Metrics ----------------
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

// ---------------- CSV loader ----------------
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

// ---------------- Prediction modes ----------------
enum PredMode   { RATIO, RAW };
enum DecompMode { DECOMP, WHOLE };

// Predict HK for a single graph
static double predict(const Graph& g, FactGNN& model,
                      PredMode pm, DecompMode dm) {
    torch::NoGradGuard ng;

    auto one = [&](const Graph& sub) -> double {
        auto z = model->forward_raw(cane::nodeFeatures(sub),
                                    cane::edgeIndex(sub),
                                    cane::graphFeatures(sub)).item<double>();
        double log2n = std::log2((double)sub.n);
        return (pm == RATIO) ? (1.0 / (1.0 + std::exp(-z))) * log2n : z;
    };

    if (dm == WHOLE) return one(g);

    double total = 0.0;
    auto comps = connectedComponents(g.n, g.edges);
    for (auto& V : comps) {
        Graph sub = induce(g, V);
        double rho = 0.0;
        for (double pv : sub.p) rho += pv;
        if (rho <= 0.0) continue;
        for (double& pv : sub.p) pv /= rho;
        if (sub.n < 2) continue;
        total += rho * one(sub);
    }
    return total;
}

struct Item {
    torch::Tensor x, edge_index, gfeat;
    double H, ratio, log2n;
};

static Item makeItem(const Graph& g) {
    Item it;
    it.x = cane::nodeFeatures(g);
    it.edge_index = cane::edgeIndex(g);
    it.gfeat = cane::graphFeatures(g);
    it.log2n = std::max(1e-9, std::log2(std::max(2, g.n)));
    it.H = g.H;
    it.ratio = g.H / it.log2n;
    return it;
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

    // ---- Same fixed split as train.cpp ----
    shuffle(connected.begin(), connected.end(), mt19937(12345));
    size_t n_test  = 42, n_val = 40;
    size_t n_train = connected.size() - n_test - n_val;

    vector<pair<string, Graph>> trainG(
        connected.begin(), connected.begin() + n_train);
    vector<pair<string, Graph>> valG  (
        connected.begin() + n_train,
        connected.begin() + n_train + n_val);
    vector<pair<string, Graph>> testG (
        connected.begin() + n_train + n_val, connected.end());

    auto buildItems = [](const vector<pair<string, Graph>>& gs) {
        vector<Item> out;
        for (auto& [fam, g] : gs) if (g.n >= 2) out.push_back(makeItem(g));
        return out;
    };
    vector<Item> train = buildItems(trainG);
    vector<Item> val   = buildItems(valG);
    vector<Item> test  = buildItems(testG);
    cout << "Items: train=" << train.size() << "  val=" << val.size()
         << "  test=" << test.size() << '\n';

    vector<pair<PredMode, DecompMode>> combos = {
        {RATIO, DECOMP},
        {RATIO, WHOLE},
        {RAW,   DECOMP},
        {RAW,   WHOLE},
    };
    vector<string> names = {
        "DECOMP_RATIO",
        "WHOLE_RATIO",
        "DECOMP_RAW",
        "WHOLE_RAW",
    };

    cout << "\n";
    cout << left << setw(16) << "variant"
         << setw(12) << "test MAE" << setw(10) << "test R2"
         << setw(12) << "disc MAE" << setw(10) << "disc R2" << '\n';
    cout << string(60, '-') << '\n';

    ofstream summary("factorial_seed" + to_string(seed) + "_summary.txt");
    summary << "seed " << seed << '\n';

    for (size_t ci = 0; ci < combos.size(); ++ci) {
        auto [pm, dm] = combos[ci];
        FactGNN model(4, 128, 6);
        auto opt = std::make_unique<torch::optim::Adam>(
            model->parameters(), torch::optim::AdamOptions(1e-3));

        string bestPath = "fact_" + names[ci] + "_seed"
                        + to_string(seed) + ".pt";
        double best_val = numeric_limits<double>::infinity();
        const int EPOCHS = 200;

        for (int epoch = 0; epoch < EPOCHS; ++epoch) {
            model->train();
            for (auto& it : train) {
                auto raw = model->forward_raw(it.x, it.edge_index, it.gfeat);
                torch::Tensor pred, target;
                if (pm == RATIO) {
                    pred   = torch::sigmoid(raw);
                    target = torch::tensor((float)it.ratio,
                        torch::TensorOptions().dtype(torch::kFloat32));
                } else {
                    pred   = raw;
                    target = torch::tensor((float)it.H,
                        torch::TensorOptions().dtype(torch::kFloat32));
                }
                auto loss = torch::mse_loss(pred, target);
                opt->zero_grad(); loss.backward(); opt->step();
            }

            model->eval();
            double valLoss = 0.0;
            {
                torch::NoGradGuard ng;
                for (auto& it : val) {
                    auto raw = model->forward_raw(it.x, it.edge_index, it.gfeat);
                    torch::Tensor pred, target;
                    if (pm == RATIO) {
                        pred   = torch::sigmoid(raw);
                        target = torch::tensor((float)it.ratio,
                            torch::TensorOptions().dtype(torch::kFloat32));
                    } else {
                        pred   = raw;
                        target = torch::tensor((float)it.H,
                            torch::TensorOptions().dtype(torch::kFloat32));
                    }
                    valLoss += torch::mse_loss(pred, target).item<double>();
                }
                valLoss /= std::max<size_t>(1, val.size());
            }
            if (valLoss < best_val) {
                best_val = valLoss;
                torch::save(model, bestPath);
            }
        }

        // Load best and evaluate
        torch::load(model, bestPath);
        model->eval();

        // Test connected (42)
        vector<double> tc, pc;
        for (auto& [fam, g] : testG) {
            if (g.n < 2) continue;
            tc.push_back(g.H);
            pc.push_back(predict(g, model, pm, dm));
        }
        // Disconnected (544)
        vector<double> td, pd;
        for (auto& [fam, g] : disconnected) {
            td.push_back(g.H);
            pd.push_back(predict(g, model, pm, dm));
        }
        auto mc = computeMetrics(pc, tc);
        auto md = computeMetrics(pd, td);

        cout << left << setw(16) << names[ci]
             << setw(12) << fixed << setprecision(4) << mc.mae
             << setw(10) << mc.r2
             << setw(12) << md.mae
             << setw(10) << md.r2 << '\n' << flush;

        summary << names[ci]
                << " test_mae=" << mc.mae
                << " test_r2=" << mc.r2
                << " disc_mae=" << md.mae
                << " disc_r2=" << md.r2 << '\n';
    }
    summary.close();
    cout << "\nSummary written to factorial_seed" << seed << "_summary.txt\n";
    return 0;
}