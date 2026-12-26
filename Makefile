CXX ?= clang++
CXXFLAGS := -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -Isrc/cpp
X86FLAGS := -arch x86_64 -march=haswell
LIB := src/cpp/formats.cpp src/cpp/kernels_scalar.cpp src/cpp/kernels_neon.cpp src/cpp/kernels_avx2.cpp
HDR := $(wildcard src/cpp/*.hpp)
BIN := build/ternbench
TEST_BIN := build/test_kernels

.PHONY: setup build build-x86 lint typecheck test test-x86 check results demo sweep clean

setup:  ## Python environment and the native binaries
	uv sync
	$(MAKE) build

build: $(BIN) $(TEST_BIN)

$(BIN): src/cpp/main.cpp $(LIB) $(HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/cpp/main.cpp $(LIB) -o $@

$(TEST_BIN): tests/cpp/test_kernels.cpp $(LIB) $(HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/cpp/test_kernels.cpp $(LIB) -o $@

# AVX2 build for x86-64. On Apple Silicon it runs under Rosetta 2 for correctness only.
build-x86: build/ternbench_x86 build/test_kernels_x86

build/ternbench_x86: src/cpp/main.cpp $(LIB) $(HDR)
	@mkdir -p build
	$(CXX) $(X86FLAGS) $(CXXFLAGS) src/cpp/main.cpp $(LIB) -o $@

build/test_kernels_x86: tests/cpp/test_kernels.cpp $(LIB) $(HDR)
	@mkdir -p build
	$(CXX) $(X86FLAGS) $(CXXFLAGS) tests/cpp/test_kernels.cpp $(LIB) -o $@

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test: build
	./$(TEST_BIN)
	uv run pytest

test-x86: build-x86
	./build/test_kernels_x86
	./build/ternbench_x86 verify --cases 40 > /dev/null

check: lint typecheck test

results: build build-x86  ## rebuild every table from the raw rows in results/ (no timing)
	uv run ternkern accounting
	uv run ternkern verify
	uv run ternkern icount
	uv run ternkern report

sweep: build  ## timing runs; each chunk goes through the shared heavy queue
	uv run ternkern sweep

demo: build
	uv run ternkern demo

clean:
	rm -rf build
