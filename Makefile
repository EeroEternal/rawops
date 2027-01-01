FTLC ?= $(shell command -v ftlc || echo $(HOME)/.local/bin/ftlc)
NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_HOME ?= /usr/local/cuda
ARCH ?= sm_120

.PHONY: all host kernels ref clean

all: host kernels ref

host: build/host_bench_ftlc

build/host_bench_ftlc: src/host_bench.cpp src/sm120_dispatch.hpp
	@mkdir -p build
	$(FTLC) -std=c++23 -O3 -fdlopen -Wall -Wextra $< -o $@

build/host_bench_gxx: src/host_bench.cpp src/sm120_dispatch.hpp
	@mkdir -p build
	g++ -std=c++23 -O3 -Wall -Wextra $< -ldl -o $@

kernels: build/kernels.cubin

build/kernels.cubin: src/gemm_kernels.cu
	@mkdir -p build
	$(NVCC) -O3 -arch=$(ARCH) --cubin -Xptxas=-v $< -o $@

ref: build/libcublas_ref.so

build/libcublas_ref.so: src/cublas_ref.c
	@mkdir -p build
	gcc -O3 -shared -fPIC -I$(CUDA_HOME)/include $< -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcublas -lcublasLt -lcudart -o $@

clean:
	rm -rf build/*
