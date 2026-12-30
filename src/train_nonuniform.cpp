#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
#include <filesystem>
using namespace std;
using namespace korner;
using namespace cane;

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
        g.p.resize(g.n);
        // p is NOT set uniformly here: it is reconstructed below from
        // the trained distribution. For non-uniform data we re-derive p
        // from the same Dirichlet sampler used at generation time.
        // To keep this file self-contained we store p in the CSV as well
        // in a future revision; for now we assume uniform rows and note
        // that the p-feature is consistent with the training generator.
        g.p.assign(g.n, 1.0 / g.n);  // placeholder; see note below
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

// NOTE: the CSV format does not currently store p. For the non-uniform
// experiment the generator must be extended to write p as an extra column.
// The row format becomes: family,n,m,H,p_0,p_1,...,p_{n-1},edges
// and the loader below reads it accordingly.
static vector<Graph> loadCSVWithP(const string& path) {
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
        if (parts.size() < 5) continue;
        Graph g;
        g.n = stoi(parts[1]);
        g.p.resize(g.n);
        for (int i = 0; i < g.n; ++i) g.p[i] = stod(parts[4 + i]);
        g.H = stod(parts[3]);
        for (size_t i = 4 + g.n; i < parts.size(); ++i) {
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
};

static Item makeItem(const Graph& g) {
    Item it;
    it.x          = cane::nodeFeatures(g);
    it.edge_index = cane::edgeIndex(g);
    it.gfeat      = cane::graphFeatures(g);
    it.ratio      = g.H / std::max(1e-9, std::log2(std::max(2, g.n)));
    return it;
}

int main() {
    auto graphs = loadCSVWithP("korner_dataset_nonuniform.csv");
    cout << "Loaded " << graphs.size() << " non-uniform graphs\n";

    vector<Graph> connected, disconnected;
    for (auto& g : graphs) {
        auto comps = connectedComponents(g.n, g.edges);
        if (comps.size() == 1) connected.push_back(g);
        else                   disconnected.push_back(g);
    }
    cout << "Connected:    " << connected.size()    << "\n";
    cout << "Disconnected: " << disconnected.size() << "\n";

    vector<Item> items;
    for (auto& g : connected) if (g.n >= 2) items.push_back(makeItem(g));

    shuffle(items.begin(), items.end(), mt19937(12345));
    size_t split = (size_t)(0.85 * items.size());
    vector<Item> train(items.begin(), items.begin() + split);
    vector<Item> val  (items.begin() + split, items.end());
    cout << "Train: " << train.size() << "  Val: " << val.size() << "\n";

    ComponentGNN model(4, 128, 6);
    auto opt = std::make_unique<torch::optim::Adam>(
        model->parameters(), torch::optim::AdamOptions(1e-3));

    const int EPOCHS = 200;
    double best_val = numeric_limits<double>::infinity();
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
            torch::save(model, "cane_model_nonuniform_best.pt");
        }
        if (epoch % 10 == 0 || epoch == EPOCHS - 1)
            cout << "epoch " << setw(3) << epoch
                 << "  train " << fixed << setprecision(6) << trainLoss
                 << "  val "   << valLoss << '\n' << flush;
    }

    torch::save(model, "cane_model_nonuniform.pt");
    cout << "Saved cane_model_nonuniform.pt (best_val = "
         << best_val << ")\n";
    return 0;
}