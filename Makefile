.PHONY: all clean test threads mpi metal benchmark

all: threads mpi metal

threads:
	$(MAKE) -C threads

mpi:
	$(MAKE) -C mpi

metal:
	$(MAKE) -C metal

clean:
	$(MAKE) -C threads clean
	$(MAKE) -C mpi clean
	$(MAKE) -C metal clean

test: all
	./test_all.sh

benchmark: all
	@echo "=== Threads ==="
	@cd threads && ./graph_coloring
	@echo ""
	@echo "=== MPI (4 ranks) ==="
	@cd mpi && mpirun -np 4 --oversubscribe ./graph_coloring_mpi
	@echo ""
	@echo "=== Metal GPU ==="
	@cd metal && ./graph_coloring_metal
