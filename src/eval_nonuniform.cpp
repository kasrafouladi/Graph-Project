#include "../include/cane_model.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;
using namespace cane;

static vector<pair<string, Graph>> loadCSVWithP(const string& path) {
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
        if (parts.size() < 5) continue;
        string fam = parts[0];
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
    cout << left << setw(32) << label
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

int main(int argc, char** argv) {
    string modelPath = (argc >= 2) ? argv[1] : "cane_model_nonuniform_best.pt";
    cout << "Loading model: " << modelPath << '\n';

    auto all = loadCSVWithP("korner_dataset_nonuniform.csv");
    cout << "Loaded " << all.size() << " non-uniform graphs\n";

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

    cout << "\n=== Non-uniform — connected ===\n";
    vector<double> t_c, p_c, p_log2n, p_half;
    for (auto& [fam, g] : connected) {
        if (g.n < 2) continue;
        t_c.push_back(g.H);
        p_log2n.push_back(std::log2((double)g.n));
        p_half.push_back(0.5 * std::log2((double)g.n));
        p_c.push_back(predictConnected(g, model));
    }
    printMetrics("Model",              computeMetrics(p_c,      t_c));
    printMetrics("Baseline: log2(n)",  computeMetrics(p_log2n,  t_c));
    printMetrics("Baseline: 0.5log2n", computeMetrics(p_half,   t_c));

    if (!disconnected.empty()) {
        cout << "\n=== Non-uniform — disconnected (aggregated) ===\n";
        vector<double> t_d, p_d;
        for (auto& [fam, g] : disconnected) {
            p_d.push_back(predictAggregated(g, model));
            t_d.push_back(g.H);
        }
        printMetrics("Model (aggregated)", computeMetrics(p_d, t_d));
    }

    cout << "\n=== Non-uniform — per-family (connected) ===\n";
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

    return 0;
}