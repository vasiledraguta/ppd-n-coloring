#pragma once
#include <mpi.h>
#include <vector>
#include <string>
#include <fstream>
#include <random>
#include <optional>
#include <queue>
#include <cstring>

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

    // Serialize graph for MPI broadcast
    std::vector<int> serialize() const {
        std::vector<int> data;
        data.push_back(n);
        int total_edges = 0;
        for (int u = 0; u < n; u++) {
            total_edges += adj[u].size();
        }
        data.push_back(total_edges / 2); // undirected, so edges counted twice

        for (int u = 0; u < n; u++) {
            for (int v : adj[u]) {
                if (u < v) { // avoid duplicates
                    data.push_back(u);
                    data.push_back(v);
                }
            }
        }
        return data;
    }

    static Graph deserialize(const std::vector<int>& data) {
        int n = data[0];
        int m = data[1];
        Graph g(n);
        for (int i = 0; i < m; i++) {
            int u = data[2 + 2*i];
            int v = data[2 + 2*i + 1];
            g.add_edge(u, v);
        }
        return g;
    }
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

struct MPIColoring {
    const Graph& g;
    int k;
    int rank;
    int n_ranks;
    bool terminated = false;
    int iteration_count = 0;
    static constexpr int CHECK_INTERVAL = 1000;
    static constexpr int TAG_TERMINATE = 99;

    MPIColoring(const Graph& g, int k) : g(g), k(k) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
    }

    bool check_termination() {
        if (++iteration_count % CHECK_INTERVAL != 0) return terminated;

        int flag;
        MPI_Status status;
        MPI_Iprobe(MPI_ANY_SOURCE, TAG_TERMINATE, MPI_COMM_WORLD, &flag, &status);
        if (flag) {
            int dummy;
            MPI_Recv(&dummy, 1, MPI_INT, status.MPI_SOURCE, TAG_TERMINATE,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            terminated = true;
        }
        return terminated;
    }

    void broadcast_termination() {
        terminated = true;
        int dummy = 1;
        for (int r = 0; r < n_ranks; r++) {
            if (r != rank) {
                MPI_Send(&dummy, 1, MPI_INT, r, TAG_TERMINATE, MPI_COMM_WORLD);
            }
        }
    }

    bool backtrack(std::vector<int>& colors, int node) {
        if (check_termination()) return false;
        if (node == g.n) return true;

        for (int c = 0; c < k && !terminated; c++) {
            if (is_safe(g, colors, node, c)) {
                colors[node] = c;
                if (backtrack(colors, node + 1)) return true;
                colors[node] = -1;
            }
        }
        return false;
    }

    std::optional<Coloring> solve() {
        if (g.n == 0) return Coloring{{}, k};

        // Clear any stale termination messages from previous runs
        int flag;
        MPI_Status status;
        do {
            MPI_Iprobe(MPI_ANY_SOURCE, TAG_TERMINATE, MPI_COMM_WORLD, &flag, &status);
            if (flag) {
                int dummy;
                MPI_Recv(&dummy, 1, MPI_INT, status.MPI_SOURCE, TAG_TERMINATE,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        } while (flag);

        // Generate tasks (same BFS as parallel version)
        std::vector<std::pair<std::vector<int>, int>> all_tasks;

        if (rank == 0) {
            std::queue<std::pair<std::vector<int>, int>> q;
            q.push({std::vector<int>(g.n, -1), 0});

            int target_tasks = n_ranks * 4;
            while (!q.empty() && (int)all_tasks.size() < target_tasks) {
                auto [colors, node] = q.front();
                q.pop();

                if (node == g.n) {
                    // Found solution during task generation
                    broadcast_termination();
                    return Coloring{colors, k};
                }

                for (int c = 0; c < k; c++) {
                    if (is_safe(g, colors, node, c)) {
                        auto new_colors = colors;
                        new_colors[node] = c;
                        if ((int)(all_tasks.size() + q.size()) < target_tasks && node < g.n / 3) {
                            q.push({new_colors, node + 1});
                        } else {
                            all_tasks.push_back({new_colors, node + 1});
                        }
                    }
                }
            }

            while (!q.empty()) {
                all_tasks.push_back(q.front());
                q.pop();
            }
        }

        // Broadcast number of tasks
        int total_tasks = all_tasks.size();
        MPI_Bcast(&total_tasks, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (total_tasks == 0) return std::nullopt;

        // Distribute tasks
        int tasks_per_rank = total_tasks / n_ranks;
        int extra = total_tasks % n_ranks;
        int my_task_count = tasks_per_rank + (rank < extra ? 1 : 0);

        // Serialize and scatter tasks
        // Task format: [start_node, colors[0], colors[1], ..., colors[n-1]]
        int task_size = 1 + g.n;
        std::vector<int> all_serialized;

        if (rank == 0) {
            all_serialized.resize(total_tasks * task_size);
            for (int i = 0; i < total_tasks; i++) {
                all_serialized[i * task_size] = all_tasks[i].second;
                for (int j = 0; j < g.n; j++) {
                    all_serialized[i * task_size + 1 + j] = all_tasks[i].first[j];
                }
            }
        }

        // Prepare scatter counts and displacements
        std::vector<int> send_counts(n_ranks), displs(n_ranks);
        for (int r = 0; r < n_ranks; r++) {
            int r_count = tasks_per_rank + (r < extra ? 1 : 0);
            send_counts[r] = r_count * task_size;
            displs[r] = (r * tasks_per_rank + std::min(r, extra)) * task_size;
        }

        std::vector<int> my_serialized(my_task_count * task_size);
        MPI_Scatterv(all_serialized.data(), send_counts.data(), displs.data(), MPI_INT,
                     my_serialized.data(), my_task_count * task_size, MPI_INT,
                     0, MPI_COMM_WORLD);

        // Deserialize my tasks
        std::vector<std::pair<std::vector<int>, int>> my_tasks(my_task_count);
        for (int i = 0; i < my_task_count; i++) {
            int start_node = my_serialized[i * task_size];
            std::vector<int> colors(g.n);
            for (int j = 0; j < g.n; j++) {
                colors[j] = my_serialized[i * task_size + 1 + j];
            }
            my_tasks[i] = {colors, start_node};
        }

        // Process my tasks
        std::optional<Coloring> local_result;
        for (auto& [colors, start_node] : my_tasks) {
            if (terminated) break;
            if (backtrack(colors, start_node)) {
                local_result = Coloring{colors, k};
                broadcast_termination();
                break;
            }
        }

        // Gather results - send 1 if found, 0 if not
        int found_local = local_result.has_value() ? 1 : 0;
        std::vector<int> all_found(n_ranks);
        MPI_Gather(&found_local, 1, MPI_INT, all_found.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        // If we found a solution, send it to rank 0
        if (local_result.has_value()) {
            if (rank == 0) {
                return local_result;
            } else {
                MPI_Send(local_result->colors.data(), g.n, MPI_INT, 0, 0, MPI_COMM_WORLD);
            }
        }

        // Rank 0 collects results
        if (rank == 0) {
            for (int r = 1; r < n_ranks; r++) {
                if (all_found[r]) {
                    std::vector<int> colors(g.n);
                    MPI_Recv(colors.data(), g.n, MPI_INT, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    return Coloring{colors, k};
                }
            }
        }

        return std::nullopt;
    }
};

inline std::optional<Coloring> solve_mpi(const Graph& g, int k) {
    MPIColoring solver(g, k);
    return solver.solve();
}

// Broadcast graph from rank 0 to all ranks
inline Graph broadcast_graph(Graph& g, int rank) {
    if (rank == 0) {
        auto data = g.serialize();
        int size = data.size();
        MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(data.data(), size, MPI_INT, 0, MPI_COMM_WORLD);
        return g;
    } else {
        int size;
        MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<int> data(size);
        MPI_Bcast(data.data(), size, MPI_INT, 0, MPI_COMM_WORLD);
        return Graph::deserialize(data);
    }
}
