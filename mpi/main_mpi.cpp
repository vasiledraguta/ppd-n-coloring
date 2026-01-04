#include "mpi_coloring.hpp"
#include <cstdio>

// Store sequential times for speedup calculation
static double seq_times[4] = {0};

void run_test(const std::string& name, Graph g, int k, int rank, int test_idx) {
    // Broadcast graph to all ranks
    g = broadcast_graph(g, rank);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    auto result = solve_mpi(g, k);
    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed = (MPI_Wtime() - start) * 1000.0;

    if (rank == 0) {
        printf("\n=== %s (n=%d, k=%d) ===\n", name.c_str(), g.n, k);

        int n_ranks;
        MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
        printf("MPI ranks: %d\n", n_ranks);

        double speedup = (seq_times[test_idx] > 0) ? seq_times[test_idx] / elapsed : 0;
        printf("MPI time:     %.2f ms (speedup: %.2fx)\n", elapsed, speedup);

        if (result) {
            printf("Solution found: %s\n", result->valid(g) ? "valid" : "INVALID");
        } else {
            printf("No solution found\n");
        }
    }
}

void run_sequential_baseline(const std::string& name, const Graph& g, int k, int test_idx) {
    printf("\n=== %s (n=%d, k=%d) - Sequential Baseline ===\n", name.c_str(), g.n, k);

    double start = MPI_Wtime();

    // Sequential solve
    std::vector<int> colors(g.n, -1);
    std::function<bool(int)> backtrack = [&](int node) -> bool {
        if (node == g.n) return true;
        for (int c = 0; c < k; c++) {
            if (is_safe(g, colors, node, c)) {
                colors[node] = c;
                if (backtrack(node + 1)) return true;
                colors[node] = -1;
            }
        }
        return false;
    };

    bool found = backtrack(0);
    double elapsed = (MPI_Wtime() - start) * 1000.0;

    seq_times[test_idx] = elapsed;
    printf("Sequential:   %.2f ms %s\n", elapsed, found ? "(found)" : "(no solution)");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, n_ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);

    if (rank == 0) {
        printf("Graph N-Coloring - MPI Implementation\n");
        printf("======================================\n");
        printf("Running with %d MPI ranks\n", n_ranks);
    }

    // Run sequential baselines (only on rank 0)
    if (rank == 0) {
        run_sequential_baseline("petersen graph", Graph::petersen(), 3, 0);
        run_sequential_baseline("random small", Graph::random(20, 0.3), 4, 1);
        run_sequential_baseline("random medium", Graph::random(25, 0.4), 5, 2);
        run_sequential_baseline("random dense", Graph::random(22, 0.6), 6, 3);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Run MPI tests
    run_test("petersen graph", Graph::petersen(), 3, rank, 0);
    run_test("random small", Graph::random(20, 0.3), 4, rank, 1);
    run_test("random medium", Graph::random(25, 0.4), 5, rank, 2);
    run_test("random dense", Graph::random(22, 0.6), 6, rank, 3);

    // Detailed output for one test
    if (rank == 0) {
        printf("\n--- detailed output for petersen ---\n");
    }

    Graph g = Graph::petersen();
    g = broadcast_graph(g, rank);
    auto result = solve_mpi(g, 3);

    if (rank == 0 && result) {
        result->print();
        printf("valid: %s\n", result->valid(g) ? "yes" : "no");
    }

    MPI_Finalize();
    return 0;
}
