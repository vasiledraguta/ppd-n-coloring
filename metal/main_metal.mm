#include "metal_coloring.hpp"
#include <cstdio>
#include <chrono>
#include <functional>

using Clock = std::chrono::high_resolution_clock;

template<typename F>
double benchmark(F&& f) {
    auto start = Clock::now();
    f();
    auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::optional<Coloring> solve_sequential(const Graph& g, int k) {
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

    if (backtrack(0)) {
        return Coloring{colors, k};
    }
    return std::nullopt;
}

void run_test(const std::string& name, const Graph& g, int k) {
    printf("\n=== %s (n=%d, k=%d) ===\n", name.c_str(), g.n, k);

    // Sequential baseline
    std::optional<Coloring> seq_result;
    double seq_time = benchmark([&] {
        seq_result = solve_sequential(g, k);
    });
    printf("Sequential:   %.2f ms %s\n", seq_time,
           seq_result ? "(found)" : "(no solution)");

    // Metal GPU
    std::optional<Coloring> metal_result;
    double metal_time = benchmark([&] {
        metal_result = solve_metal(g, k);
    });

    double speedup = (seq_time > 0) ? seq_time / metal_time : 0;
    printf("Metal GPU:    %.2f ms (speedup: %.2fx)\n", metal_time, speedup);

    if (metal_result) {
        printf("Solution found: %s\n", metal_result->valid(g) ? "valid" : "INVALID");
    } else {
        printf("No solution found\n");
    }

    // Verify results match
    if (seq_result.has_value() != metal_result.has_value()) {
        printf("WARNING: Sequential and Metal results differ!\n");
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        printf("Graph N-Coloring - Metal GPU Implementation\n");
        printf("============================================\n");

        // Check Metal availability
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device) {
            printf("GPU: %s\n", [[device name] UTF8String]);
        } else {
            printf("ERROR: Metal is not supported on this device\n");
            return 1;
        }

        run_test("petersen graph", Graph::petersen(), 3);
        run_test("random small", Graph::random(20, 0.3), 4);
        run_test("random medium", Graph::random(25, 0.4), 5);
        run_test("random dense", Graph::random(22, 0.6), 6);

        // Detailed output for one test
        printf("\n--- detailed output for petersen ---\n");
        auto g = Graph::petersen();
        auto result = solve_metal(g, 3);
        if (result) {
            result->print();
            printf("valid: %s\n", result->valid(g) ? "yes" : "no");
        }

        return 0;
    }
}
