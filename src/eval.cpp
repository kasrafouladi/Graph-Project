#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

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

static void printMetrics(const string& label, const Metrics& m) {
    cout << left << setw(30) << label
         << " n=" << setw(4) << m.n
         << "  MAE="  << fixed << setprecision(4) << m.mae
         << "  RMSE=" << m.rmse
         << "  R2="   << m.r2
         << "  maxErr=" << m.maxErr << '\n';
}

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

static Graph makeBipartite(int a, int b) {
    Graph g; g.n = a + b; g.p.assign(g.n, 1.0 / g.n);
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < b; ++j) g.edges.push_back({i, a + j});
    return g;
}
static Graph makePath(int n) {
    Graph g; g.n = n; g.p.assign(n, 1.0 / n);
    for (int i = 0; i < n - 1; ++i) g.edges.push_back({i, i + 1});
    return g;
}
static Graph makeUnion(const Graph& g1, const Graph& g2) {
    Graph g; g.n = g1.n + g2.n; g.p.assign(g.n, 1.0 / g.n);
    for (auto e : g1.edges) g.edges.push_back(e);
    for (auto e : g2.edges) g.edges.push_back({e.first + g1.n, e.second + g1.n});
    return g;
}
static double h2(double x) {
    if (x <= 0 || x >= 1) return 0.0;
    return -x * log2(x) - (1 - x) * log2(1 - x);
}

int main(int argc, char** argv) {
    string modelPath = (argc >= 2) ? argv[1] : "cane_best_seed42.pt";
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

    // ---- Same fixed 3-way split as train.cpp ----
    shuffle(connected.begin(), connected.end(), mt19937(12345));
    size_t n_test  = 42;
    size_t n_val   = 40;
    size_t n_train = connected.size() - n_test - n_val;

    vector<pair<string, Graph>> testConnected(
        connected.begin() + n_train + n_val, connected.end());
    cout << "Test connected subset: " << testConnected.size()
         << " (held-out)\n";

    ComponentGNN model(4, 128, 6);
    torch::load(model, modelPath);
    model->eval();

    // ============ 1) Connected TEST ============
    cout << "\n=== Connected TEST (held-out " << testConnected.size() << ") ===\n";
    vector<double> t_c, p_c, p_log2n, p_half;
    for (auto& [fam, g] : testConnected) {
        if (g.n < 2) continue;
        t_c.push_back(g.H);
        p_log2n.push_back(std::log2((double)g.n));
        p_half.push_back(0.5 * std::log2((double)g.n));
        p_c.push_back(predictConnected(g, model));
    }
    printMetrics("Model",              computeMetrics(p_c,      t_c));
    printMetrics("Baseline: log2(n)",  computeMetrics(p_log2n,  t_c));
    printMetrics("Baseline: 0.5log2n", computeMetrics(p_half,   t_c));

    // ============ 2) Disconnected (544, held-out) ============
    cout << "\n=== Disconnected (held-out " << disconnected.size() << ") ===\n";
    vector<double> t_d, p_d;
    for (auto& [fam, g] : disconnected) {
        p_d.push_back(predictAggregated(g, model));
        t_d.push_back(g.H);
    }
    printMetrics("Model (aggregated)", computeMetrics(p_d, t_d));

    // ============ 3) Per-family (connected TEST) ============
    cout << "\n=== Per-family (connected TEST) ===\n";
    map<string, vector<pair<double,double>>> perFam;
    for (auto& [fam, g] : testConnected) {
        if (g.n < 2) continue;
        perFam[fam].push_back({predictConnected(g, model), g.H});
    }
    for (auto& [fam, pairs] : perFam) {
        if (pairs.size() < 3) {
            cout << "  " << left << setw(20) << fam
                 << " n=" << pairs.size() << " (too few, skipped)\n";
            continue;
        }
        vector<double> p, t;
        for (auto& [a, b] : pairs) { p.push_back(a); t.push_back(b); }
        printMetrics("  " + fam, computeMetrics(p, t));
    }

    // ============ 4) Per-family (disconnected) ============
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

    // ============ 5) Timing ============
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
             << dt / min(reps, (int)connected.size()) * 1000.0
             << " ms/graph\n";

        auto td0 = chrono::steady_clock::now();
        int repsD = 50;
        for (int i = 0; i < repsD && i < (int)disconnected.size(); ++i)
            predictAggregated(disconnected[i].second, model);
        double dtd = chrono::duration<double>(
            chrono::steady_clock::now() - td0).count();
        if (!disconnected.empty())
            cout << "Model inference (disconnected): "
                 << dtd / min(repsD, (int)disconnected.size()) * 1000.0
                 << " ms/graph\n";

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
        if (exact_reps > 0)
            cout << "Exact solver (n<=20 only):     "
                 << dt1 / exact_reps * 1000.0
                 << " ms/graph  (over " << exact_reps << " graphs)\n";
    }

    // ============ 6) In-distribution sanity checks ============
    cout << "\n=== In-distribution sanity checks ===\n";
    {
        ExactSolver s;
        Graph g = makeBipartite(4, 4);
        double h = computeExactAggregated(g, s);
        cout << "Solver K_{4,4}:     " << fixed << setprecision(6) << h
             << "  (expect 1.000000)\n";
    }
    {
        Graph g = makeBipartite(4, 4);
        double p = predictConnected(g, model);
        cout << "K_{4,4}:            pred=" << fixed << setprecision(4) << p
             << "  truth=1.0000  err=" << p - 1.0 << '\n';
    }
    {
        Graph g = makeBipartite(6, 4);
        double p = predictConnected(g, model);
        double t = h2(0.6);
        cout << "K_{6,4}:            pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }
    {
        Graph g = makeUnion(makeBipartite(4, 4), makeBipartite(4, 4));
        double p = predictAggregated(g, model);
        cout << "K_{4,4} U K_{4,4}:  pred=" << fixed << setprecision(4) << p
             << "  truth=1.0000  err=" << p - 1.0 << '\n';
    }
    {
        Graph g = makeUnion(makeBipartite(6, 4), makeBipartite(4, 6));
        double p = predictAggregated(g, model);
        double t = h2(0.6);
        cout << "K_{6,4} U K_{4,6}:  pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }
    {
        Graph g = makePath(8);
        ExactSolver s;
        double t = s.compute(g);
        double p = predictConnected(g, model);
        cout << "P_8:                pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }
    {
        Graph g = makeUnion(makePath(8), makePath(8));
        ExactSolver s;
        double t = computeExactAggregated(g, s);
        double p = predictAggregated(g, model);
        cout << "P_8 U P_8:          pred=" << fixed << setprecision(4) << p
             << "  truth=" << t << "  err=" << p - t << '\n';
    }

    // ============ 7) CSV export ============
    {
        ofstream out("eval_predictions_test.csv");
        out << "family,n,truth,pred,error\n";
        for (auto& [fam, g] : testConnected) {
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
        cout << "\nPredictions saved to eval_predictions_test.csv\n";
    }

    return 0;
}