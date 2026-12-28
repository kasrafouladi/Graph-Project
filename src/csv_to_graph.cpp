#include <bits/stdc++.h>
using namespace std;

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0]
             << " <korner_dataset.csv> <row_index> [out.txt]\n";
        return 1;
    }
    string csvPath = argv[1];
    int row = stoi(argv[2]);
    string outPath = (argc >= 4) ? argv[3] : "extracted_graph.txt";

    ifstream in(csvPath);
    if (!in) { cerr << "Cannot open " << csvPath << '\n'; return 1; }

    string line;
    getline(in, line); // header
    int cur = 0;
    while (getline(in, line)) {
        if (cur == row) break;
        cur++;
    }
    if (cur != row) { cerr << "Row " << row << " not found\n"; return 1; }

    // parse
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
    if (parts.size() < 4) { cerr << "Malformed row\n"; return 1; }

    string family = parts[0];
    int n = stoi(parts[1]);
    int m = stoi(parts[2]);
    double H = stod(parts[3]);

    ofstream out(outPath);
    out << n << ' ' << m << '\n';
    for (size_t i = 4; i < parts.size(); ++i) {
        if (parts[i].empty()) continue;
        auto c = parts[i].find(':');
        if (c == string::npos) continue;
        int u = stoi(parts[i].substr(0, c));
        int v = stoi(parts[i].substr(c + 1));
        out << u << ' ' << v << '\n';
    }
    out.close();

    cout << "Extracted row " << row << ": family=" << family
         << " n=" << n << " m=" << m
         << " exact_H=" << setprecision(12) << H << '\n';
    cout << "Graph written to " << outPath << '\n';
    return 0;
}
