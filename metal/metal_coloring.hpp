#pragma once
#include "graph_csr.hpp"
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#include <optional>
#include <queue>
#include <chrono>

class MetalColoring {
private:
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pipeline;
    id<MTLCommandQueue> commandQueue;

public:
    MetalColoring() {
        // Get default Metal device
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "Metal is not supported on this device\n");
            return;
        }

        // Load compiled Metal library
        NSError* error = nil;
        NSString* libraryPath = [[NSBundle mainBundle] pathForResource:@"coloring_kernel" ofType:@"metallib"];
        if (!libraryPath) {
            // Try current directory
            libraryPath = @"coloring_kernel.metallib";
        }
        library = [device newLibraryWithFile:libraryPath error:&error];
        if (!library) {
            fprintf(stderr, "Failed to load Metal library: %s\n",
                    [[error localizedDescription] UTF8String]);
            return;
        }

        // Get kernel function
        id<MTLFunction> kernel = [library newFunctionWithName:@"solve_coloring_batch"];
        if (!kernel) {
            fprintf(stderr, "Failed to find kernel function\n");
            return;
        }

        // Create compute pipeline
        pipeline = [device newComputePipelineStateWithFunction:kernel error:&error];
        if (!pipeline) {
            fprintf(stderr, "Failed to create pipeline: %s\n",
                    [[error localizedDescription] UTF8String]);
            return;
        }

        commandQueue = [device newCommandQueue];
    }

    bool isReady() const {
        return device != nil && pipeline != nil;
    }

    // Generate tasks using BFS expansion (same as threads/MPI)
    std::vector<std::pair<std::vector<int>, int>> generateTasks(const Graph& g, int k, int targetCount) {
        std::vector<std::pair<std::vector<int>, int>> tasks;
        std::queue<std::pair<std::vector<int>, int>> q;
        q.push({std::vector<int>(g.n, -1), 0});

        while (!q.empty() && (int)tasks.size() < targetCount) {
            auto [colors, node] = q.front();
            q.pop();

            if (node == g.n) {
                // Found solution during expansion
                tasks.push_back({colors, node});
                return tasks;
            }

            for (int c = 0; c < k; c++) {
                if (is_safe(g, colors, node, c)) {
                    auto new_colors = colors;
                    new_colors[node] = c;
                    if ((int)(tasks.size() + q.size()) < targetCount && node < g.n / 3) {
                        q.push({new_colors, node + 1});
                    } else {
                        tasks.push_back({new_colors, node + 1});
                    }
                }
            }
        }

        while (!q.empty()) {
            tasks.push_back(q.front());
            q.pop();
        }

        return tasks;
    }

    std::optional<Coloring> solve(const Graph& g, int k) {
        if (!isReady()) {
            fprintf(stderr, "Metal not initialized\n");
            return std::nullopt;
        }

        if (g.n == 0) return Coloring{{}, k};

        // Convert graph to CSR
        GraphCSR csr = GraphCSR::from_graph(g);

        // Generate tasks
        int targetTasks = 1024;  // GPU works best with many parallel tasks
        auto tasks = generateTasks(g, k, targetTasks);

        if (tasks.empty()) return std::nullopt;

        // Check if we found solution during task generation
        if (!tasks.empty() && tasks[0].second == g.n) {
            return Coloring{tasks[0].first, k};
        }

        int numTasks = (int)tasks.size();
        int taskSize = 1 + g.n;  // start_node + colors

        // Flatten tasks into single buffer
        std::vector<int> flatTasks(numTasks * taskSize);
        for (int i = 0; i < numTasks; i++) {
            flatTasks[i * taskSize] = tasks[i].second;  // start_node
            for (int j = 0; j < g.n; j++) {
                flatTasks[i * taskSize + 1 + j] = tasks[i].first[j];
            }
        }

        // Create Metal buffers
        id<MTLBuffer> rowOffsetsBuffer = [device newBufferWithBytes:csr.row_offsets.data()
                                                             length:csr.row_offsets.size() * sizeof(int)
                                                            options:MTLResourceStorageModeShared];

        id<MTLBuffer> colIndicesBuffer = [device newBufferWithBytes:csr.col_indices.data()
                                                             length:csr.col_indices.size() * sizeof(int)
                                                            options:MTLResourceStorageModeShared];

        id<MTLBuffer> nNodesBuffer = [device newBufferWithBytes:&g.n
                                                         length:sizeof(int)
                                                        options:MTLResourceStorageModeShared];

        id<MTLBuffer> kColorsBuffer = [device newBufferWithBytes:&k
                                                          length:sizeof(int)
                                                         options:MTLResourceStorageModeShared];

        id<MTLBuffer> numTasksBuffer = [device newBufferWithBytes:&numTasks
                                                           length:sizeof(int)
                                                          options:MTLResourceStorageModeShared];

        id<MTLBuffer> tasksBuffer = [device newBufferWithBytes:flatTasks.data()
                                                        length:flatTasks.size() * sizeof(int)
                                                       options:MTLResourceStorageModeShared];

        int foundInit = 0;
        id<MTLBuffer> foundFlagBuffer = [device newBufferWithBytes:&foundInit
                                                            length:sizeof(int)
                                                           options:MTLResourceStorageModeShared];

        std::vector<int> resultInit(g.n, -1);
        id<MTLBuffer> resultBuffer = [device newBufferWithBytes:resultInit.data()
                                                         length:g.n * sizeof(int)
                                                        options:MTLResourceStorageModeShared];

        // Create command buffer and encoder
        id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:rowOffsetsBuffer offset:0 atIndex:0];
        [encoder setBuffer:colIndicesBuffer offset:0 atIndex:1];
        [encoder setBuffer:nNodesBuffer offset:0 atIndex:2];
        [encoder setBuffer:kColorsBuffer offset:0 atIndex:3];
        [encoder setBuffer:numTasksBuffer offset:0 atIndex:4];
        [encoder setBuffer:tasksBuffer offset:0 atIndex:5];
        [encoder setBuffer:foundFlagBuffer offset:0 atIndex:6];
        [encoder setBuffer:resultBuffer offset:0 atIndex:7];

        // Dispatch threads
        NSUInteger threadgroupSize = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize gridSize = MTLSizeMake(numTasks, 1, 1);
        MTLSize tgSize = MTLSizeMake(threadgroupSize, 1, 1);

        [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        // Read results
        int* foundPtr = (int*)[foundFlagBuffer contents];
        if (*foundPtr == 1) {
            int* resultPtr = (int*)[resultBuffer contents];
            std::vector<int> colors(resultPtr, resultPtr + g.n);
            return Coloring{colors, k};
        }

        return std::nullopt;
    }
};

inline std::optional<Coloring> solve_metal(const Graph& g, int k) {
    MetalColoring solver;
    return solver.solve(g, k);
}
