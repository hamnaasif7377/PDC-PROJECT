CXX      = mpicxx
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
SRC      = src/main.cpp src/graph.cpp src/seq_bfs.cpp src/bfs_mpi.cpp

all: pdc_bfs

pdc_bfs: $(SRC) src/graph.hpp src/seq_bfs.hpp src/bfs_mpi.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

test_validator: src/test_validator.cpp src/graph.cpp src/seq_bfs.cpp src/bfs_mpi.cpp
	$(CXX) $(CXXFLAGS) -o $@ src/test_validator.cpp src/graph.cpp src/seq_bfs.cpp src/bfs_mpi.cpp

test: pdc_bfs test_validator
	./test_validator
	bash scripts/test_correctness.sh

clean:
	rm -f pdc_bfs test_validator
