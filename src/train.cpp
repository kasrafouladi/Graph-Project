#include "cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

static vector<Graph> loadCSV(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << '\n'; exit(1); }
    string line;
    getline(in, line); // header

    vector<Graph> out;
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> parts;
        size_t start = 0;
        while (true) {
            size_t pos = line.find(',', start);
            if (pos == string::npos) {
                parts.push_back(line.substr(start));
                break;
            }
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
    double log2n;
};

static Item makeItem(const Graph& sub, double H) {
    Item it;
    it.x          = cane::nodeFeatures(sub);
    it.edge_index = cane::edgeIndex(sub);
    it.gfeat      = cane::graphFeatures(sub);
    it.log2n      = std::max(1e-9, std::log2(std::max(2, sub.n)));
    it.ratio      = H / it.log2n;
    return it;
}

int main() {
    auto graphs = loadCSV("korner_dataset.csv");
    cout << "Loaded " << graphs.size() << " graphs\n";

    ExactSolver solver;
    vector<Item> items;
    items.reserve(graphs.size() * 2);

    for (const auto& g : graphs) {
        auto comps = connectedComponents(g.n, g.edges);
        for (auto& V : comps) {
            Graph sub = induce(g, V);
            double rho = 0.0;
            for (double pv : sub.p) rho += pv;
            if (rho <= 0.0) continue;
            for (double& pv : sub.p) pv /= rho;
            if (sub.n < 2) continue;
            double h = solver.compute(sub);
            if (std::isnan(h)) continue;
            items.push_back(makeItem(sub, h));
        }
    }
    cout << "Built " << items.size() << " component items\n";

    shuffle(items.begin(), items.end(), mt19937(12345));
    size_t split = (size_t)(0.85 * items.size());
    vector<Item> train(items.begin(), items.begin() + split);
    vector<Item> val  (items.begin() + split, items.end());

    ComponentGNN model(/*in=*/4, /*hidden=*/128, /*graph_feat=*/6);
    torch::optim::Adam opt(model->parameters(),
                           torch::optim::AdamOptions(1e-3));

    for (int epoch = 0; epoch < 200; ++epoch) {
        model->train();
        double trainLoss = 0.0;

        for (auto& it : train) {
            auto pred = model->forward(it.x, it.edge_index, it.gfeat);
            auto target = torch::tensor(it.ratio,
                torch::TensorOptions().dtype(torch::kFloat32));
            auto loss = torch::mse_loss(pred, target);

            opt.zero_grad();
            loss.backward();
            opt.step();
            trainLoss += loss.item<double>();
        }
        trainLoss /= std::max<size_t>(1, train.size());

        model->eval();
        double valLoss = 0.0;
        {
            torch::NoGradGuard no_grad;
            for (auto& it : val) {
                auto pred = model->forward(it.x, it.edge_index, it.gfeat);
                auto target = torch::tensor(it.ratio,
                    torch::TensorOptions().dtype(torch::kFloat32));
                valLoss += torch::mse_loss(pred, target).item<double>();
            }
            valLoss /= std::max<size_t>(1, val.size());
        }

        if (epoch % 5 == 0 || epoch == 199) {
            cout << "epoch " << setw(3) << epoch
                 << "  train " << setprecision(6) << trainLoss
                 << "  val "   << valLoss << '\n';
        }
    }

    torch::save(model, "cane_model.pt");
    cout << "Model saved to cane_model.pt\n";
    return 0;
}
