#include "../include/korner_exact.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;

// Two separate RNGs:
//   rngGraph : SAME seed as gen_dataset.cpp -> identical graph structures
//   rngP     : samples Dirichlet p
static mt19937_64 rngGraph(123456789ULL);
static mt19937_64 rngP    (987654321ULL);

static vector<double> sampleDirichlet(int n, double alpha) {
    std::gamma_distribution<double> G(alpha, 1.0);
    vector<double> p(n);
    double s = 0.0;
    for (int i = 0; i < n; ++i) { p[i] = G(rngP); s += p[i]; }
    for (double& x : p) x /= s;
    return p;
}

Graph makeGraph(int n) {
    Graph g; g.n = n;
    g.p = sampleDirichlet(n, 0.5);
    return g;
}

void addEdge(Graph& g, int u, int v) {
    if (u != v) g.edges.push_back({u, v});
}

Graph erdos(int n, double prob) {
    Graph g = makeGraph(n);
    uniform_real_distribution<double> U(0.0, 1.0);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (U(rngGraph) < prob) addEdge(g, i, j);
    return g;
}

Graph barabasi(int n, int m) {
    Graph g = makeGraph(n);
    vector<int> repeated;
    for (int i = 0; i <= m && i < n; ++i)
        for (int j = i + 1; j <= m && j < n; ++j) {
            addEdge(g, i, j);
            repeated.push_back(i); repeated.push_back(j);
        }
    for (int v = m + 1; v < n; ++v) {
        for (int k = 0; k < m; ++k) {
            int u = repeated[rngGraph() % repeated.size()];
            addEdge(g, v, u);
            repeated.push_back(v); repeated.push_back(u);
        }
    }
    return g;
}

Graph randomTree(int n) {
    Graph g = makeGraph(n);
    if (n <= 1) return g;
    vector<int> deg(n, 1), code(max(0, n - 2));
    for (int i = 0; i < n - 2; ++i) {
        code[i] = (int)(rngGraph() % n);
        deg[code[i]]++;
    }
    for (int x : code) {
        int leaf = -1;
        for (int i = 0; i < n; ++i) if (deg[i] == 1) { leaf = i; break; }
        addEdge(g, leaf, x); deg[leaf]--; deg[x]--;
    }
    int a = -1, b = -1;
    for (int i = 0; i < n; ++i)
        if (deg[i] == 1) { if (a == -1) a = i; else { b = i; break; } }
    if (a != -1 && b != -1) addEdge(g, a, b);
    return g;
}

Graph completeBipartite(int a, int b) {
    Graph g = makeGraph(a + b);
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < b; ++j) addEdge(g, i, a + j);
    return g;
}

Graph disjointUnion(const vector<Graph>& comps) {
    Graph g;
    g.n = 0;
    for (auto& c : comps) g.n += c.n;
    g.p = sampleDirichlet(g.n, 0.5);
    int off = 0;
    for (auto& c : comps) {
        for (auto e : c.edges) addEdge(g, off + e.first, off + e.second);
        off += c.n;
    }
    return g;
}

void writeRow(ostream& out, const string& fam, const Graph& g) {
    out << fam << ',' << g.n << ',' << g.edges.size() << ','
        << setprecision(12) << g.H;
    for (int i = 0; i < g.n; ++i)
        out << ',' << setprecision(12) << g.p[i];
    for (size_t i = 0; i < g.edges.size(); ++i)
        out << ',' << g.edges[i].first << ':' << g.edges[i].second;
    out << '\n';
}

int main() {
    ofstream out("korner_dataset_nonuniform.csv");
    out << "family,n,m,H,p,edges\n";
    ExactSolver solver;

    auto emit = [&](const string& fam, Graph g) {
        g.H = computeExactAggregated(g, solver);
        if (std::isnan(g.H)) return;
        writeRow(out, fam, g);
    };

    // Same loops as gen_dataset.cpp, but with rngGraph for structure
    // and rngP for p -> identical graph topologies, different p.
    for (int n : {8, 12, 16, 20, 24, 28})
        for (double p : {0.1, 0.2, 0.3, 0.5, 0.7})
            for (int rep = 0; rep < 5; ++rep) emit("er", erdos(n, p));

    for (int n : {8, 12, 16, 20, 24, 28})
        for (int m : {1, 2, 3})
            for (int rep = 0; rep < 5; ++rep) emit("ba", barabasi(n, m));

    for (int n : {8, 12, 16, 20, 24, 28})
        for (int rep = 0; rep < 5; ++rep) emit("tree", randomTree(n));

    for (int a : {4, 6, 8, 10, 12, 14})
        for (int b : {4, 6, 8, 10, 12, 14})
            emit("complete_bipartite", completeBipartite(a, b));

    for (int t = 0; t < 500; ++t) {
        int k = 2 + (int)(rngGraph() % 4);
        vector<Graph> comps;
        for (int i = 0; i < k; ++i) {
            Graph c = randomTree(4 + (int)(rngGraph() % 8));
            comps.push_back(c);
        }
        if (comps.size() >= 2) {
            Graph u = disjointUnion(comps);
            u.H = computeExactAggregated(u, solver);
            if (!std::isnan(u.H)) writeRow(out, "union", u);
        }
    }

    cout << "Non-uniform dataset written (same graphs, different p)\n";
    return 0;
}