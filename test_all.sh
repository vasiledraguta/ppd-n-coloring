#!/bin/bash

set -e

echo "=========================================="
echo "Graph N-Coloring - Full Test Suite"
echo "=========================================="

echo ""
echo "=== Building all implementations ==="
make all

echo ""
echo "=== Testing Threads Implementation ==="
cd threads && ./graph_coloring && cd ..

echo ""
echo "=== Testing MPI Implementation (4 ranks) ==="
cd mpi && mpirun -np 4 --oversubscribe ./graph_coloring_mpi && cd ..

echo ""
echo "=== Testing Metal GPU Implementation ==="
cd metal && ./graph_coloring_metal && cd ..

echo ""
echo "=========================================="
echo "All tests completed successfully!"
echo "=========================================="
