CXX = mpic++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3

TARGET = graph_coloring_mpi

all: $(TARGET)

$(TARGET): main_mpi.cpp mpi_coloring.hpp
	$(CXX) $(CXXFLAGS) -o $@ main_mpi.cpp

run: $(TARGET)
	mpirun -np 4 --oversubscribe ./$(TARGET)

run2: $(TARGET)
	mpirun -np 2 --oversubscribe ./$(TARGET)

run8: $(TARGET)
	mpirun -np 8 --oversubscribe ./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run run2 run8 clean
