#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <random>

struct Graph {
    int n;
    std::vector<std::vector<int>> adj;

    Graph() : n(0) {}
    Graph(int n) : n(n), adj(n) {}

    void add_edge(int u, int v) {
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    static Graph from_file(const std::string& path) {
        std::ifstream f(path);
        int n, m;
        f >> n >> m;
        Graph g(n);
        for (int i = 0; i < m; i++) {
            int u, v;
            f >> u >> v;
            g.add_edge(u, v);
        }
        return g;
    }

    static Graph random(int n, double edge_prob, int seed = 42) {
        Graph g(n);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<> dist(0.0, 1.0);
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (dist(rng) < edge_prob) {
                    g.add_edge(i, j);
                }
            }
        }
        return g;
    }

    static Graph petersen() {
        Graph g(10);
        for (int i = 0; i < 5; i++) {
            g.add_edge(i, (i + 1) % 5);
            g.add_edge(i + 5, ((i + 2) % 5) + 5);
            g.add_edge(i, i + 5);
        }
        return g;
    }
};

// CSR (Compressed Sparse Row) graph format for GPU
struct GraphCSR {
    int n;                       // number of vertices
    std::vector<int> row_offsets; // size n+1, row_offsets[u] = start of neighbors for u
    std::vector<int> col_indices; // all neighbor indices concatenated

    static GraphCSR from_graph(const Graph& g) {
        GraphCSR csr;
        csr.n = g.n;
        csr.row_offsets.resize(g.n + 1);

        int offset = 0;
        for (int u = 0; u < g.n; u++) {
            csr.row_offsets[u] = offset;
            offset += g.adj[u].size();
        }
        csr.row_offsets[g.n] = offset;

        csr.col_indices.reserve(offset);
        for (int u = 0; u < g.n; u++) {
            for (int v : g.adj[u]) {
                csr.col_indices.push_back(v);
            }
        }
        return csr;
    }

    int degree(int u) const { return row_offsets[u + 1] - row_offsets[u]; }
};

struct Coloring {
    std::vector<int> colors;
    int n_colors;

    bool valid(const Graph& g) const {
        for (int u = 0; u < g.n; u++) {
            if (colors[u] < 0 || colors[u] >= n_colors) return false;
            for (int v : g.adj[u]) {
                if (colors[u] == colors[v]) return false;
            }
        }
        return true;
    }

    void print() const {
        for (int i = 0; i < (int)colors.size(); i++) {
            printf("node %d -> color %d\n", i, colors[i]);
        }
    }
};

inline bool is_safe(const Graph& g, const std::vector<int>& colors, int node, int color) {
    for (int neighbor : g.adj[node]) {
        if (colors[neighbor] == color) return false;
    }
    return true;
}
