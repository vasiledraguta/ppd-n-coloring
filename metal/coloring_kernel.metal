#include <metal_stdlib>
using namespace metal;

#define MAX_NODES 64
#define MAX_STACK_DEPTH 64

struct StackFrame {
    int node;
    int next_color;
};

// Check if color assignment is safe using CSR format
inline bool is_safe_csr(
    thread int* colors,
    constant int* row_offsets,
    constant int* col_indices,
    int node,
    int color)
{
    int start = row_offsets[node];
    int end = row_offsets[node + 1];

    for (int i = start; i < end; i++) {
        int neighbor = col_indices[i];
        if (colors[neighbor] == color) {
            return false;
        }
    }
    return true;
}

kernel void solve_coloring_batch(
    // Graph in CSR format
    constant int* row_offsets [[buffer(0)]],
    constant int* col_indices [[buffer(1)]],
    constant int& n_nodes [[buffer(2)]],
    constant int& k_colors [[buffer(3)]],
    constant int& num_tasks [[buffer(4)]],

    // Input tasks: flattened array of (start_node, colors[0..n-1]) per task
    // Layout: [task0_start, task0_colors..., task1_start, task1_colors..., ...]
    constant int* tasks [[buffer(5)]],

    // Output: atomic flag for early termination and result storage
    device atomic_int* found_flag [[buffer(6)]],
    device int* result_colors [[buffer(7)]],

    // Thread ID
    uint tid [[thread_position_in_grid]])
{
    // Bounds check
    if ((int)tid >= num_tasks) return;

    // Early termination check
    if (atomic_load_explicit(found_flag, memory_order_relaxed) == 1) {
        return;
    }

    // Task size = 1 (start_node) + n_nodes (colors)
    int task_size = 1 + n_nodes;
    int task_offset = tid * task_size;

    // Load this task's data
    int start_node = tasks[task_offset];
    int colors[MAX_NODES];
    for (int i = 0; i < n_nodes; i++) {
        colors[i] = tasks[task_offset + 1 + i];
    }

    // Iterative backtracking with explicit stack
    StackFrame stack[MAX_STACK_DEPTH];
    int stack_top = 0;
    stack[0] = {start_node, 0};

    while (stack_top >= 0) {
        // Periodic early termination check
        if ((stack_top & 0xFF) == 0) {
            if (atomic_load_explicit(found_flag, memory_order_relaxed) == 1) {
                return;
            }
        }

        StackFrame frame = stack[stack_top];

        // Base case: all nodes colored
        if (frame.node == n_nodes) {
            // Try to claim victory atomically
            int expected = 0;
            if (atomic_compare_exchange_weak_explicit(
                found_flag, &expected, 1,
                memory_order_relaxed, memory_order_relaxed))
            {
                // We won! Write the result
                for (int i = 0; i < n_nodes; i++) {
                    result_colors[i] = colors[i];
                }
            }
            return;
        }

        // Try colors starting from next_color
        bool found_valid = false;
        for (int c = frame.next_color; c < k_colors; c++) {
            if (is_safe_csr(colors, row_offsets, col_indices, frame.node, c)) {
                colors[frame.node] = c;
                stack[stack_top].next_color = c + 1;  // For backtracking

                // Push next node
                if (stack_top + 1 < MAX_STACK_DEPTH) {
                    stack[++stack_top] = {frame.node + 1, 0};
                    found_valid = true;
                    break;
                }
            }
        }

        if (!found_valid) {
            // Backtrack
            colors[frame.node] = -1;
            stack_top--;
        }
    }
}
