FTLC ?= $(shell command -v ftlc || echo $(HOME)/.local/bin/ftlc)
NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_HOME ?= /usr/local/cuda
ARCH ?= sm_120a

.PHONY: all host kernels ref lib_sm120 test_sm120 clean

all: host kernels ref lib_sm120 test_sm120

host: build/host_bench_ftlc

build/host_bench_ftlc: src/host_bench.cpp src/sm120_dispatch.hpp
	@mkdir -p build
	$(FTLC) -std=c++23 -O3 -fdlopen -Wall -Wextra $< -o $@

build/host_bench_gxx: src/host_bench.cpp src/sm120_dispatch.hpp
	@mkdir -p build
	g++ -std=c++23 -O3 -Wall -Wextra $< -ldl -o $@

kernels: build/kernels.cubin

build/kernels.cubin: src/gemm_kernels.cu src/mxfp8_kernels.cuh
	@mkdir -p build
	$(NVCC) -O3 -std=c++20 -arch=$(ARCH) --cubin -Xptxas=-v src/gemm_kernels.cu -o $@

build/kernels_cubin_embed.c: build/kernels.cubin
	@mkdir -p build
	python3 -c 'import pathlib; d=pathlib.Path("$<").read_bytes(); cols=",".join(str(b) for b in d); pathlib.Path("$@").write_text(f"#include <stddef.h>\nconst unsigned char rawops_sm120_cubin_data[]={{{cols}}};\nconst size_t rawops_sm120_cubin_size={len(d)}u;\n")'

lib_sm120: build/librawops_sm120.so

build/librawops_sm120.so: src/rawops_sm120_api.cpp src/sm120_dispatch.hpp include/rawops/rawops_sm120.h build/kernels_cubin_embed.c
	@mkdir -p build
	gcc -O2 -fPIC -c build/kernels_cubin_embed.c -o build/kernels_cubin_embed.o
	g++ -std=c++20 -O3 -shared -fPIC -Wall -Wextra -Iinclude -Isrc $< build/kernels_cubin_embed.o -ldl -lpthread -o $@

test_sm120: build/test_rawops_sm120

build/test_rawops_sm120: src/test_rawops_sm120.cpp include/rawops/rawops_sm120.h build/librawops_sm120.so
	@mkdir -p build
	g++ -std=c++20 -O3 -Wall -Wextra -Iinclude $< -Lbuild -Wl,-rpath,'$$ORIGIN' -lrawops_sm120 -ldl -lpthread -o $@

ref: build/libcublas_ref.so

build/libcublas_ref.so: src/cublas_ref.c
	@mkdir -p build
	gcc -O3 -shared -fPIC -I$(CUDA_HOME)/include $< -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcublas -lcublasLt -lcudart -o $@

clean:
	rm -rf build/*
