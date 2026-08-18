# Naive correctness build: no optimization on purpose.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O0 -Wall -Wextra

.PHONY: test clean

test_conv2d: test_conv2d.cpp conv2d.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_conv2d.cpp

test: test_conv2d
	./test_conv2d

clean:
	rm -f test_conv2d test_conv2d.exe
