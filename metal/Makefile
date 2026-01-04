CXX = clang++
METAL = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -fobjc-arc
FRAMEWORKS = -framework Metal -framework Foundation

TARGET = graph_coloring_metal
KERNEL = coloring_kernel.metallib

all: $(TARGET)

$(TARGET): main_metal.mm metal_coloring.hpp graph_csr.hpp $(KERNEL)
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) -o $@ main_metal.mm

$(KERNEL): coloring_kernel.air
	$(METALLIB) -o $@ coloring_kernel.air

coloring_kernel.air: coloring_kernel.metal
	$(METAL) -std=metal3.0 -c -o $@ coloring_kernel.metal

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(KERNEL) coloring_kernel.air

.PHONY: all run clean
