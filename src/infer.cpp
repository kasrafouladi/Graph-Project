#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

static double estimateAggregated(const Graph& g, ComponentGNN& model) {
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

        auto x   = cane::nodeFeatures(sub);
        auto ei  = cane::edgeIndex(sub);
        auto gf  = cane::graphFeatures(sub);
        auto r   = model->forward(x, ei, gf).item<double>();
        double log2n = std::log2((double)sub.n);
        total += rho * r * log2n;
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <graph.txt>\n";
        return 1;
    }
    ifstream in(argv[1]);
    if (!in) { cerr << "Cannot open " << argv[1] << '\n'; return 1; }

    int n, m;
    in >> n >> m;
    Graph g;
    g.n = n;
    g.p.assign(n, 1.0 / n);
    for (int i = 0; i < m; ++i) {
        int u, v; in >> u >> v;
        g.edges.push_back({u, v});
    }

    ComponentGNN model(4, 128, 6);
    torch::load(model, "cane_model.pt");
    model->eval();

    double H = estimateAggregated(g, model);

    cout << fixed << setprecision(6)
         << "Estimated H_K(G,p) = " << H << '\n';

    // Uncomment to cross-check with exact solver for small graphs:
    // ExactSolver solver;
    // double Hx = computeExactAggregated(g, solver);
    // if (!std::isnan(Hx))
    //     cout << "Exact H_K(G,p)     = " << Hx << '\n';

    return 0;
}
