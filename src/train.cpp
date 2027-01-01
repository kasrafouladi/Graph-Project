#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
#include <filesystem>
using namespace std;
using namespace korner;
using namespace cane;

// ---------------- CSV loader ----------------
static vector<Graph> loadCSV(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << '\n'; exit(1); }
    string line; getline(in, line);
    vector<Graph> out;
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
        out.push_back(std::move(g));
    }
    return out;
}

struct Item {
    torch::Tensor x, edge_index, gfeat;
    double ratio;
    double H;
    double log2n;
};

static Item makeItem(const Graph& g) {
    Item it;
    it.x          = cane::nodeFeatures(g);
    it.edge_index = cane::edgeIndex(g);
    it.gfeat      = cane::graphFeatures(g);
    it.log2n      = std::max(1e-9, std::log2(std::max(2, g.n)));
    it.H          = g.H;
    it.ratio      = g.H / it.log2n;
    return it;
}

static double predictAggregated(const Graph& g, ComponentGNN& model) {
    auto comps = connectedComponents(g.n, g.edges);
    double total = 0.0;
    torch::NoGradGuard no_grad;
    for (auto& V : comps) {
        Graph sub = induce(g, V);
        double rho = 0.0;
        for (double pv : sub.p) rho += pv;
        if (rho <= 0.0) continue;
        for (double& pv : sub.p) pv /= rho;
        if (sub.n < 2) continue;
        auto r = model->forward(cane::nodeFeatures(sub),
                                cane::edgeIndex(sub),
                                cane::graphFeatures(sub)).item<double>();
        total += rho * r * std::log2((double)sub.n);
    }
    return total;
}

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

int main(int argc, char** argv) {
    int seed = (argc >= 2) ? atoi(argv[1]) : 42;
    torch::manual_seed(seed);
    cout << "Model init seed = " << seed << '\n';

    auto graphs = loadCSV("korner_dataset.csv");
    cout << "Loaded " << graphs.size() << " graphs\n";

    // ---- Decompose into connected / disconnected ----
    vector<Graph> connected, disconnected;
    for (auto& g : graphs) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back(g);
        else                   disconnected.push_back(g);
    }
    cout << "Connected:    " << connected.size() << "\n";
    cout << "Disconnected: " << disconnected.size() << " (held-out test)\n";

    // ---- Fixed 3-way split: shuffle, then 180 / 40 / 42 ----
    shuffle(connected.begin(), connected.end(), mt19937(12345));
    size_t n_test  = 42;
    size_t n_val   = 40;
    size_t n_train = connected.size() - n_test - n_val;
    cout << "Split: train=" << n_train << "  val=" << n_val
         << "  test=" << n_test << '\n';

    auto buildItems = [](const vector<Graph>& gs) {
        vector<Item> out;
        for (auto& g : gs) if (g.n >= 2) out.push_back(makeItem(g));
        return out;
    };
    vector<Item> train = buildItems(
        vector<Graph>(connected.begin(), connected.begin() + n_train));
    vector<Item> val   = buildItems(
        vector<Graph>(connected.begin() + n_train,
                      connected.begin() + n_train + n_val));
    vector<Item> test  = buildItems(
        vector<Graph>(connected.begin() + n_train + n_val,
                      connected.end()));
    cout << "Items: train=" << train.size() << "  val=" << val.size()
         << "  test=" << test.size() << '\n' << flush;

    ComponentGNN model(4, 128, 6);
    auto opt = std::make_unique<torch::optim::Adam>(
        model->parameters(), torch::optim::AdamOptions(1e-3));

    string ckptBest = "cane_best_seed" + to_string(seed) + ".pt";
    string ckptLast = "cane_last_seed" + to_string(seed) + ".pt";

    double best_val = numeric_limits<double>::infinity();
    const int EPOCHS = 200;

    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        model->train();
        double trainLoss = 0.0;
        for (auto& it : train) {
            auto pred = model->forward(it.x, it.edge_index, it.gfeat);
            auto target = torch::tensor(it.ratio,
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
            for (auto& it : val) {
                auto pred = model->forward(it.x, it.edge_index, it.gfeat);
                auto target = torch::tensor(it.ratio,
                    torch::TensorOptions().dtype(torch::kFloat32));
                valLoss += torch::mse_loss(pred, target).item<double>();
            }
            valLoss /= std::max<size_t>(1, val.size());
        }
        if (valLoss < best_val) {
            best_val = valLoss;
            torch::save(model, ckptBest);
        }
        if (epoch % 10 == 0 || epoch == EPOCHS - 1)
            cout << "epoch " << setw(3) << epoch
                 << "  train " << fixed << setprecision(6) << trainLoss
                 << "  val "   << valLoss << '\n' << flush;
    }
    torch::save(model, ckptLast);

    // ---- Load best and evaluate ----
    torch::load(model, ckptBest);
    model->eval();
    cout << "\nBest val loss = " << fixed << setprecision(6) << best_val << '\n';

    // ---- TEST (connected, held-out 42) ----
    vector<double> t_test, p_test;
    for (auto& it : test) {
        torch::NoGradGuard ng;
        auto r = model->forward(it.x, it.edge_index, it.gfeat).item<double>();
        p_test.push_back(r * it.log2n);
        t_test.push_back(it.H);
    }
    Metrics mTest = computeMetrics(p_test, t_test);
    cout << "\n=== TEST connected (held-out " << test.size() << ") ===\n";
    cout << "MAE  = " << fixed << setprecision(4) << mTest.mae  << '\n'
         << "RMSE = " << mTest.rmse << '\n'
         << "R2   = " << mTest.r2   << '\n'
         << "max  = " << mTest.maxErr << '\n';

    // ---- Disconnected (544, held-out) ----
    vector<double> t_disc, p_disc;
    for (auto& g : disconnected) {
        p_disc.push_back(predictAggregated(g, model));
        t_disc.push_back(g.H);
    }
    Metrics mDisc = computeMetrics(p_disc, t_disc);
    cout << "\n=== Disconnected (held-out " << disconnected.size() << ") ===\n";
    cout << "MAE  = " << fixed << setprecision(4) << mDisc.mae  << '\n'
         << "RMSE = " << mDisc.rmse << '\n'
         << "R2   = " << mDisc.r2   << '\n'
         << "max  = " << mDisc.maxErr << '\n';

    // ---- Write per-seed summary ----
    ofstream sum("cane_seed" + to_string(seed) + "_summary.txt");
    sum << "seed " << seed << '\n'
        << "test_connected_mae " << mTest.mae << '\n'
        << "test_connected_rmse " << mTest.rmse << '\n'
        << "test_connected_r2 " << mTest.r2 << '\n'
        << "test_connected_max " << mTest.maxErr << '\n'
        << "disconnected_mae " << mDisc.mae << '\n'
        << "disconnected_rmse " << mDisc.rmse << '\n'
        << "disconnected_r2 " << mDisc.r2 << '\n'
        << "disconnected_max " << mDisc.maxErr << '\n';
    sum.close();
    cout << "\nSummary written to cane_seed" << seed << "_summary.txt\n";
    return 0;
}