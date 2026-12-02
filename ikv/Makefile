CXX := g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Iinclude
LIB_DIR := ../llama.cpp-rocm
LDFLAGS := -L$(LIB_DIR) -Wl,-rpath,'$$ORIGIN/../llama.cpp-rocm' -lllama -lggml -lggml-base

all: ikv

ikv: ikv.cpp ikv_state.hpp
	$(CXX) $(CXXFLAGS) ikv.cpp -o ikv $(LDFLAGS)

clean:
	rm -f ikv
