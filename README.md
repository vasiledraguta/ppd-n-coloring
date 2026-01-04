# Graph N-Coloring: Parallel Implementations

Parallel implementations of the graph N-coloring problem using backtracking:
- **Threads** (C++17 std::thread)
- **MPI** (Distributed, 4 ranks)
- **Metal** (Apple GPU compute)

## Project Structure

```
ppd-n-coloring/
├── threads/              # C++ threads implementation
│   ├── graph.hpp         # Graph data structure
│   ├── coloring.hpp      # Sequential solver
│   ├── parallel_coloring.hpp  # Parallel implementations
│   ├── main.cpp          # Benchmark driver
│   └── Makefile
├── mpi/                  # MPI distributed implementation
│   ├── mpi_coloring.hpp  # MPI solver with task distribution
│   ├── main_mpi.cpp      # MPI benchmark driver
│   └── Makefile
├── metal/                # Apple Metal GPU implementation
│   ├── graph_csr.hpp     # CSR graph format for GPU
│   ├── coloring_kernel.metal  # GPU compute shader
│   ├── metal_coloring.hpp # Host-side Metal code
│   ├── main_metal.mm     # Metal benchmark driver
│   └── Makefile
├── docs.tex              # LaTeX documentation
├── Makefile              # Root build system
├── test_all.sh           # Test runner script
└── README.md
```

## Requirements

- **Threads**: g++ or clang++ with C++17 support
- **MPI**: Open MPI (`brew install open-mpi`)
- **Metal**: macOS with Xcode and Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`)

## Build

### Build all implementations:
```bash
make all
```

### Build individual implementations:
```bash
make threads
make mpi
make metal
```

## Run

### Threads:
```bash
cd threads && ./graph_coloring
```

### MPI (4 ranks):
```bash
cd mpi && mpirun -np 4 --oversubscribe ./graph_coloring_mpi
```

### Metal GPU:
```bash
cd metal && ./graph_coloring_metal
```

### Run all tests:
```bash
./test_all.sh
```

## Performance (Apple M3 Pro)

| Test Case | Sequential | Threads (4) | MPI (4) | Metal |
|-----------|-----------|-------------|---------|-------|
| Petersen (n=10) | 0.00 ms | 0.22 ms | 0.08 ms | 5.92 ms |
| Random (n=20) | 0.00 ms | 0.33 ms | 0.04 ms | 14.65 ms |
| Random (n=25) | 458.65 ms | 72.77 ms (6.30x) | 182.94 ms (2.74x) | 549.06 ms |
| Dense (n=22) | 17.01 ms | 4.17 ms (4.08x) | 7.38 ms (2.56x) | 31.92 ms |

**Key observations:**
- Small graphs: Overhead dominates, parallel versions slower
- Large search spaces: Good speedup with threads (6.30x) and MPI (2.74x)
- Metal GPU: Sub-linear due to thread divergence in backtracking

## Algorithm

The solver uses backtracking to find a valid k-coloring:
1. BFS expansion generates independent subtrees (tasks)
2. Each task is processed in parallel
3. First solution found terminates all workers

## Authors

Cretu Cristian, Vasile Draguta - Group 933
