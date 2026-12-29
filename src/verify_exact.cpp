#include "../include/korner_exact.hpp"
#include <bits/stdc++.h>
using namespace std;
using namespace korner;

static double h2(double x) {
    if (x <= 0 || x >= 1) return 0.0;
    return -x * log2(x) - (1 - x) * log2(1 - x);
}

static void check(const string& name, double got, double expected) {
    double err = fabs(got - expected);
    cout << left << setw(28) << name
         << " got=" << setprecision(10) << got
         << "  expected=" << expected
         << "  |err|=" << err
         << (err < 1e-6 ? "  [OK]" : "  [FAIL]")
         << '\n';
}

static Graph makeComplete(int n) {
    Graph g; g.n = n; g.p.assign(n, 1.0 / n);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            g.edges.push_back({i, j});
    return g;
}

static Graph makeEmpty(int n) {
    Graph g; g.n = n; g.p.assign(n, 1.0 / n);
    return g;
}

static Graph makeBipartite(int a, int b) {
    Graph g; g.n = a + b; g.p.assign(g.n, 1.0 / g.n);
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < b; ++j)
            g.edges.push_back({i, a + j});
    return g;
}

int main() {
    ExactSolver solver;

    // 1) Empty graph -> HK = 0
    {
        Graph g = makeEmpty(5);
        double h = computeExactAggregated(g, solver);
        check("Empty(5)", h, 0.0);
    }

    // 2) Complete graph K_5 -> HK = log2(5)
    {
        Graph g = makeComplete(5);
        double h = computeExactAggregated(g, solver);
        check("K_5", h, log2(5.0));
    }

    // 3) K_{3,3} -> HK = h2(1/2) = 1
    {
        Graph g = makeBipartite(3, 3);
        double h = computeExactAggregated(g, solver);
        check("K_{3,3}", h, 1.0);
    }

    // 4) K_{2,8} -> HK = h2(2/10) = h2(0.2)
    {
        Graph g = makeBipartite(2, 8);
        double h = computeExactAggregated(g, solver);
        check("K_{2,8}", h, h2(0.2));
    }

    // 5) K_3 disjoint union K_2 -> (3/5)log2(3) + (2/5)log2(2)
    {
        Graph g; g.n = 5; g.p.assign(5, 0.2);
        g.edges = {{0,1},{0,2},{1,2},{3,4}};
        double h = computeExactAggregated(g, solver);
        double exp = (3.0/5.0)*log2(3.0) + (2.0/5.0)*log2(2.0);
        check("K_3 U K_2", h, exp);
    }

    // 6) K_3 U K_3 -> (3/6)log2(3) + (3/6)log2(3) = log2(3)
    {
        Graph g; g.n = 6; g.p.assign(6, 1.0/6.0);
        g.edges = {{0,1},{0,2},{1,2},{3,4},{3,5},{4,5}};
        double h = computeExactAggregated(g, solver);
        check("K_3 U K_3", h, log2(3.0));
    }

    // 7) Isolated vertex + K_3 -> (3/4)log2(3)
    {
        Graph g; g.n = 4; g.p.assign(4, 0.25);
        g.edges = {{0,1},{0,2},{1,2}};
        double h = computeExactAggregated(g, solver);
        check("K_3 U {v}", h, (3.0/4.0)*log2(3.0));
    }

    cout << "\nAll checks done.\n";
    return 0;
}
