#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
#include <filesystem>
using namespace std;
using namespace korner;
using namespace cane;

static vector<Graph> loadCSV(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << '\n'; exit(1); }
    string line;
    getline(in, line);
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
            int u = stoi(parts[i].substr(0, c));
            int v = stoi(parts[i].substr(c + 1));
            g.edges.push_back({u, v});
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

struct Metrics {
    double mae = 0, rmse = 0, r2 = 0, maxErr = 0;
    int n = 0;
};

static Metrics computeMetrics(const vector<double>& pred,
                              const vector<double>& truth) {
    Metrics m;
    m.n = (int)pred.size();
    if (m.n == 0) return m;
    double mean = 0, sumAbs = 0, sumSq = 0, maxE = 0;
    for (double y : truth) mean += y;
    mean /= m.n;
    double ssTot = 0;
    for (int i = 0; i < m.n; ++i) {
        double e = pred[i] - truth[i];
        sumAbs += std::fabs(e);
        sumSq  += e * e;
        maxE = std::max(maxE, std::fabs(e));
        ssTot += (truth[i] - mean) * (truth[i] - mean);
    }
    m.mae    = sumAbs / m.n;
    m.rmse   = std::sqrt(sumSq / m.n);
    m.maxErr = maxE;
    m.r2     = (ssTot > 0) ? 1.0 - sumSq / ssTot : 0.0;
    return m;
}

static const string CKPT_MODEL = "cane_model.pt";
static const string CKPT_OPT   = "cane_opt.pt";
static const string CKPT_META  = "cane_meta.pt";
static const string BEST_MODEL = "cane_best.pt";

int main() {
    auto graphs = loadCSV("korner_dataset.csv");
    cout << "Loaded " << graphs.size() << " graphs\n";

    vector<Graph> connected, disconnected;
    for (auto& g : graphs) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back(g);
        else                   disconnected.push_back(g);
    }
    cout << "Connected:    " << connected.size()    << "\n";
    cout << "Disconnected: " << disconnected.size() << " (validation only)\n";

    vector<Item> connItems;
    connItems.reserve(connected.size());
    for (auto& g : connected)
        if (g.n >= 2) connItems.push_back(makeItem(g));

    shuffle(connItems.begin(), connItems.end(), mt19937(12345));
    size_t split = (size_t)(0.85 * connItems.size());
    vector<Item> train(connItems.begin(), connItems.begin() + split);
    vector<Item> valConn(connItems.begin() + split, connItems.end());
    cout << "Train: " << train.size() << "  Val: " << valConn.size() << "\n" << flush;

    ComponentGNN model(4, 128, 6);
    auto opt = std::make_unique<torch::optim::Adam>(
        model->parameters(),
        torch::optim::AdamOptions(1e-3));

    int    start_epoch = 0;
    double best_val    = numeric_limits<double>::infinity();

    bool has_ckpt = filesystem::exists(CKPT_MODEL) &&
                    filesystem::exists(CKPT_OPT)   &&
                    filesystem::exists(CKPT_META);
    if (has_ckpt) {
        cout << "Found checkpoint, loading...\n";
        torch::load(model, CKPT_MODEL);
        torch::load(*opt, CKPT_OPT);
        torch::Tensor meta;
        torch::load(meta, CKPT_META);
        start_epoch = (int)meta[0].item<double>() + 1;
        best_val    = meta[1].item<double>();
        cout << "Resuming at epoch " << start_epoch
             << "  (best_val = " << fixed << setprecision(8) << best_val << ")\n" << flush;
    } else {
        cout << "No checkpoint, starting from epoch 0\n" << flush;
    }

    const int EPOCHS = 200;

    for (int epoch = start_epoch; epoch < EPOCHS; ++epoch) {
        model->train();
        double trainLoss = 0.0;
        for (auto& it : train) {
            auto pred = model->forward(it.x, it.edge_index, it.gfeat);
            auto target = torch::tensor(it.ratio,
                torch::TensorOptions().dtype(torch::kFloat32));
            auto loss = torch::mse_loss(pred, target);
            opt->zero_grad();
            loss.backward();
            opt->step();
            trainLoss += loss.item<double>();
        }
        trainLoss /= std::max<size_t>(1, train.size());

        model->eval();
        double valLoss = 0.0;
        {
            torch::NoGradGuard ng;
            for (auto& it : valConn) {
                auto pred = model->forward(it.x, it.edge_index, it.gfeat);
                auto target = torch::tensor(it.ratio,
                    torch::TensorOptions().dtype(torch::kFloat32));
                valLoss += torch::mse_loss(pred, target).item<double>();
            }
            valLoss /= std::max<size_t>(1, valConn.size());
        }

        bool is_best = valLoss < best_val;
        if (is_best) {
            best_val = valLoss;
            torch::save(model, BEST_MODEL);
        }

        torch::save(model, CKPT_MODEL);
        torch::save(*opt, CKPT_OPT);
        vector<double> meta_v = {(double)epoch, best_val};
        torch::save(torch::tensor(meta_v), CKPT_META);

        if (epoch % 5 == 0 || epoch == EPOCHS - 1 || is_best) {
            cout << "epoch " << setw(3) << epoch
                 << "  train " << fixed << setprecision(6) << trainLoss
                 << "  val "   << valLoss
                 << (is_best ? "  [BEST]" : "") << '\n' << flush;
        }
    }

    cout << "\nFinal model: " << CKPT_MODEL << '\n';
    cout << "Best  model: " << BEST_MODEL
         << "  (best_val = " << fixed << setprecision(8) << best_val << ")\n";

    // ============================================================
    // Additivity check — uses BEST model, clean metrics
    // ============================================================
    torch::load(model, BEST_MODEL);
    model->eval();

    cout << "\n=== Additivity check on " << disconnected.size()
         << " disconnected graphs (using best model) ===\n";

    vector<double> pred_d, truth_d;
    vector<pair<double,double>> items_d;
    for (auto& g : disconnected) {
        double p = predictAggregated(g, model);
        pred_d.push_back(p);
        truth_d.push_back(g.H);
        items_d.push_back({p, g.H});
    }

    Metrics m = computeMetrics(pred_d, truth_d);
    cout << fixed << setprecision(6)
         << "MAE  = " << m.mae    << "\n"
         << "RMSE = " << m.rmse   << "\n"
         << "R2   = " << m.r2     << "\n"
         << "max  = " << m.maxErr << "\n";

    // Top-10 worst predictions
    vector<tuple<double, int, double, double>> worst;
    for (size_t i = 0; i < disconnected.size(); ++i) {
        double e = std::fabs(pred_d[i] - truth_d[i]);
        worst.push_back({e, disconnected[i].n, truth_d[i], pred_d[i]});
    }
    sort(worst.begin(), worst.end(),
         [](auto& a, auto& b) { return get<0>(a) > get<0>(b); });

    cout << "\nTop-10 worst predictions:\n";
    for (int i = 0; i < min((int)worst.size(), 10); ++i) {
        auto [e, n, t, p] = worst[i];
        cout << "  n=" << setw(2) << n
             << "  truth=" << fixed << setprecision(4) << t
             << "  pred="  << p
             << "  |err|=" << e << "\n";
    }

    return 0;
}