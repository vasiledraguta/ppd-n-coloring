#include <metal_stdlib>
using namespace metal;

#define MAX_NODES 64
#define MAX_STACK_DEPTH 64

struct StackFrame {
    int node;
    int next_color;
};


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
    
    constant int* row_offsets [[buffer(0)]],
    constant int* col_indices [[buffer(1)]],
    constant int& n_nodes [[buffer(2)]],
    constant int& k_colors [[buffer(3)]],
    constant int& num_tasks [[buffer(4)]],

    
    
    constant int* tasks [[buffer(5)]],

    
    device atomic_int* found_flag [[buffer(6)]],
    device int* result_colors [[buffer(7)]],

    
    uint tid [[thread_position_in_grid]])
{
    
    if ((int)tid >= num_tasks) return;

    
    if (atomic_load_explicit(found_flag, memory_order_relaxed) == 1) {
        return;
    }

    
    int task_size = 1 + n_nodes;
    int task_offset = tid * task_size;

    
    int start_node = tasks[task_offset];
    int colors[MAX_NODES];
    for (int i = 0; i < n_nodes; i++) {
        colors[i] = tasks[task_offset + 1 + i];
    }

    
    StackFrame stack[MAX_STACK_DEPTH];
    int stack_top = 0;
    stack[0] = {start_node, 0};

    while (stack_top >= 0) {
        
        if ((stack_top & 0xFF) == 0) {
            if (atomic_load_explicit(found_flag, memory_order_relaxed) == 1) {
                return;
            }
        }

        StackFrame frame = stack[stack_top];

        
        if (frame.node == n_nodes) {
            
            int expected = 0;
            if (atomic_compare_exchange_weak_explicit(
                found_flag, &expected, 1,
                memory_order_relaxed, memory_order_relaxed))
            {
                
                for (int i = 0; i < n_nodes; i++) {
                    result_colors[i] = colors[i];
                }
            }
            return;
        }

        
        bool found_valid = false;
        for (int c = frame.next_color; c < k_colors; c++) {
            if (is_safe_csr(colors, row_offsets, col_indices, frame.node, c)) {
                colors[frame.node] = c;
                stack[stack_top].next_color = c + 1;  

                
                if (stack_top + 1 < MAX_STACK_DEPTH) {
                    stack[++stack_top] = {frame.node + 1, 0};
                    found_valid = true;
                    break;
                }
            }
        }

        if (!found_valid) {
            
            colors[frame.node] = -1;
            stack_top--;
        }
    }
}
