#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

// ---------------- CSV loader ----------------
static vector<pair<string, Graph>> loadCSV(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << '\n'; exit(1); }
    string line;
    getline(in, line);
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

// ---------------- Metrics ----------------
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

static void printMetrics(const string& label, const Metrics& m) {
    cout << left << setw(28) << label
         << " n=" << setw(4) << m.n
         << "  MAE="  << fixed << setprecision(4) << m.mae
         << "  RMSE=" << m.rmse
         << "  R2="   << m.r2
         << "  maxErr=" << m.maxErr << '\n';
}

// ---------------- Prediction ----------------
static double predictConnected(const Graph& g, ComponentGNN& model) {
    torch::NoGradGuard ng;
    auto r = model->forward(cane::nodeFeatures(g),
                            cane::edgeIndex(g),
                            cane::graphFeatures(g)).item<double>();
    return r * std::log2((double)g.n);
}

static double predictAggregated(const Graph& g, ComponentGNN& model) {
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
        auto r = model->forward(cane::nodeFeatures(sub),
                                cane::edgeIndex(sub),
                                cane::graphFeatures(sub)).item<double>();
        total += rho * r * std::log2((double)sub.n);
    }
    return total;
}

// ---------------- Small graph builders for sanity checks ----------------
static Graph makeBipartite(int a, int b) {
    Graph g; g.n = a + b; g.p.assign(g.n, 1.0 / g.n);
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < b; ++j)
            g.edges.push_back({i, a + j});
    return g;
}

static Graph makePath(int n) {
    Graph g; g.n = n; g.p.assign(n, 1.0 / n);
    for (int i = 0; i < n - 1; ++i) g.edges.push_back({i, i + 1});
    return g;
}

static Graph makeUnion(const Graph& g1, const Graph& g2) {
    Graph g;
    g.n = g1.n + g2.n;
    g.p.assign(g.n, 1.0 / g.n);
    for (auto e : g1.edges) g.edges.push_back(e);
    for (auto e : g2.edges) g.edges.push_back({e.first + g1.n, e.second + g1.n});
    return g;
}

static double h2(double x) {
    if (x <= 0 || x >= 1) return 0.0;
    return -x * log2(x) - (1 - x) * log2(1 - x);
}

int main(int argc, char** argv) {
    string modelPath = (argc >= 2) ? argv[1] : "cane_best.pt";
    cout << "Loading model: " << modelPath << '\n';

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

    ComponentGNN model(4, 128, 6);
    torch::load(model, modelPath);
    model->eval();

    // ============================================================
    // 1) Connected: model vs baselines
    // ============================================================
    cout << "\n=== Connected graphs (" << connected.size() << ") ===\n";
    vector<double> truth_c, pred_model, pred_log2n, pred_half;
    for (auto& [fam, g] : connected) {
        if (g.n < 2) continue;
        truth_c.push_back(g.H);
        pred_log2n.push_back(std::log2((double)g.n));
        pred_half.push_back(0.5 * std::log2((double)g.n));
        pred_model.push_back(predictConnected(g, model));
    }
    printMetrics("Model",              computeMetrics(pred_model, truth_c));
    printMetrics("Baseline: log2(n)",  computeMetrics(pred_log2n, truth_c));
    printMetrics("Baseline: 0.5log2n", computeMetrics(pred_half,  truth_c));

    // ============================================================
    // 2) Disconnected: additivity
    // ============================================================
    if (!disconnected.empty()) {
        cout << "\n=== Disconnected graphs (" << disconnected.size() << ") ===\n";
        vector<double> pred_d, truth_d;
        for (auto& [fam, g] : disconnected) {
            pred_d.push_back(predictAggregated(g, model));
            truth_d.push_back(g.H);
        }
        printMetrics("Model (aggregated)", computeMetrics(pred_d, truth_d));
    }

    // ============================================================
    // 3) Per-family (connected)
    // ============================================================
    cout << "\n=== Per-family (connected) ===\n";
    map<string, vector<pair<double,double>>> perFam;
    for (auto& [fam, g] : connected) {
        if (g.n < 2) continue;
        perFam[fam].push_back({predictConnected(g, model), g.H});
    }
    for (auto& [fam, pairs] : perFam) {
        vector<double> p, t;
        for (auto& [a, b] : pairs) { p.push_back(a); t.push_back(b); }
        printMetrics("  " + fam, computeMetrics(p, t));
    }

    // ============================================================
    // 4) Per-size (connected) — for generalization analysis
    // ============================================================
    cout << "\n=== Per-size (connected) ===\n";
    map<int, vector<pair<double,double>>> bySize;
    for (auto& [fam, g] : connected) {
        if (g.n < 2) continue;
        bySize[g.n].push_back({predictConnected(g, model), g.H});
    }
    for (auto& [sz, pairs] : bySize) {
        vector<double> p, t;
        for (auto& [a, b] : pairs) { p.push_back(a); t.push_back(b); }
        printMetrics("  n=" + to_string(sz), computeMetrics(p, t));
    }

    // ============================================================
    // 5) Per-family (disconnected)
    // ============================================================
    if (!disconnected.empty()) {
        cout << "\n=== Per-family (disconnected) ===\n";
        map<string, vector<pair<double,double>>> perFamD;
        for (auto& [fam, g] : disconnected) {
            perFamD[fam].push_back({predictAggregated(g, model), g.H});
        }
        for (auto& [fam, pairs] : perFamD) {
            vector<double> p, t;
            for (auto& [a, b] : pairs) { p.push_back(a); t.push_back(b); }
            printMetrics("  " + fam, computeMetrics(p, t));
        }
    }

    // ============================================================
    // 6) Timing
    // ============================================================
    cout << "\n=== Timing ===\n";
    {
        auto t0 = chrono::steady_clock::now();
        int reps = 100;
        for (int i = 0; i < reps && i < (int)connected.size(); ++i)
            predictConnected(connected[i].second, model);
        double dt = chrono::duration<double>(
            chrono::steady_clock::now() - t0).count();
        cout << "Model inference (connected):   "
             << fixed << setprecision(3)
             << dt / min(reps, (int)connected.size()) * 1000.0 << " ms/graph\n";

        // Disconnected timing
        auto td0 = chrono::steady_clock::now();
        int repsD = 50;
        for (int i = 0; i < repsD && i < (int)disconnected.size(); ++i)
            predictAggregated(disconnected[i].second, model);
        double dtd = chrono::duration<double>(
            chrono::steady_clock::now() - td0).count();
        if (!disconnected.empty()) {
            cout << "Model inference (disconnected): "
                 << dtd / min(repsD, (int)disconnected.size()) * 1000.0 << " ms/graph\n";
        }

        // Exact solver timing (small graphs only)
        ExactSolver solver;
        auto t1 = chrono::steady_clock::now();
        int exact_reps = 0;
        for (int i = 0; i < reps && i < (int)connected.size(); ++i) {
            if (connected[i].second.n <= 20) {
                solver.compute(connected[i].second);
                exact_reps++;
            }
        }
        double dt1 = chrono::duration<double>(
            chrono::steady_clock::now() - t1).count();
        if (exact_reps > 0) {
            cout << "Exact solver (n<=20 only):     "
                 << dt1 / exact_reps * 1000.0
                 << " ms/graph  (over " << exact_reps << " graphs)\n";
        }
    }

    // ============================================================
    // 7) Worst predictions
    // ============================================================
    cout << "\n=== Top-10 worst predictions (connected) ===\n";
    {
        vector<tuple<double, string, int, double, double>> errors;
        for (auto& [fam, g] : connected) {
            if (g.n < 2) continue;
            double p = predictConnected(g, model);
            double e = std::fabs(p - g.H);
            errors.push_back({e, fam, g.n, g.H, p});
        }
        sort(errors.begin(), errors.end(),
             [](auto& a, auto& b) { return get<0>(a) > get<0>(b); });
        for (int i = 0; i < min((int)errors.size(), 10); ++i) {
            auto [e, fam, n, t, p] = errors[i];
            cout << "  " << left << setw(18) << fam
                 << " n=" << setw(2) << n
                 << "  truth=" << fixed << setprecision(4) << t
                 << "  pred="  << p
                 << "  |err|=" << e << '\n';
        }
    }

    // ============================================================
    // 8) In-distribution sanity checks
    // ============================================================
    cout << "\n=== In-distribution sanity checks ===\n";

    // Solver sanity: K_{4,4} via solver should be exactly 1.0
    {
        ExactSolver s;
        Graph g = makeBipartite(4, 4);
        double h = computeExactAggregated(g, s);
        cout << "Solver K_{4,4}:     " << fixed << setprecision(6) << h
             << "  (expect 1.000000)\n";
    }

    // Test 1: K_{4,4} (complete_bipartite family, n=8) -> H = 1.0
    {
        Graph g = makeBipartite(4, 4);
        double p = predictConnected(g, model);
        cout << "K_{4,4}:            pred=" << fixed << setprecision(4) << p
             << "  truth=1.0000  err=" << p - 1.0 << '\n';
    }

    // Test 2: K_{6,4} (complete_bipartite, n=10) -> H = h2(0.6)
    {
        Graph g = makeBipartite(6, 4);
        double p = predictConnected(g, model);
        double t = h2(0.6);
        cout << "K_{6,4}:            pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }

    // Test 3: K_{4,4} U K_{4,4} (two in-dist complete bipartites) -> H = 1.0
    {
        Graph g = makeUnion(makeBipartite(4, 4), makeBipartite(4, 4));
        double p = predictAggregated(g, model);
        cout << "K_{4,4} U K_{4,4}:  pred=" << fixed << setprecision(4) << p
             << "  truth=1.0000  err=" << p - 1.0 << '\n';
    }

    // Test 4: K_{6,4} U K_{4,6} (two in-dist, uniform) -> H = h2(0.6)
    {
        Graph g = makeUnion(makeBipartite(6, 4), makeBipartite(4, 6));
        double p = predictAggregated(g, model);
        double t = h2(0.6);
        cout << "K_{6,4} U K_{4,6}:  pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }

    // Test 5: P_8 (tree family, n=8) -> H from solver
    {
        Graph g = makePath(8);
        ExactSolver s;
        double t = s.compute(g);
        double p = predictConnected(g, model);
        cout << "P_8:                pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }

    // Test 6: P_8 U P_8 (two in-dist trees, disconnected)
    {
        Graph g = makeUnion(makePath(8), makePath(8));
        ExactSolver s;
        double t = computeExactAggregated(g, s);
        double p = predictAggregated(g, model);
        cout << "P_8 U P_8:          pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }

    // ============================================================
    // 9) CSV export for plotting
    // ============================================================
    {
        ofstream out("eval_predictions.csv");
        out << "family,n,truth,pred,error\n";
        for (auto& [fam, g] : connected) {
            if (g.n < 2) continue;
            double p = predictConnected(g, model);
            out << fam << ',' << g.n << ','
                << fixed << setprecision(10) << g.H << ','
                << p << ',' << p - g.H << '\n';
        }
        for (auto& [fam, g] : disconnected) {
            double p = predictAggregated(g, model);
            out << fam << ',' << g.n << ','
                << fixed << setprecision(10) << g.H << ','
                << p << ',' << p - g.H << '\n';
        }
        cout << "\nPredictions saved to eval_predictions.csv\n";
    }

    return 0;
}