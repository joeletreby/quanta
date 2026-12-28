# ARCH=native is fastest on this machine. For a build to share, try ARCH=x86-64-v3 (AVX2).
ARCH ?= native
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
NET = net/quanta.nnue

all: quanta-cpp quanta-rust
quanta-cpp: $(wildcard cpp/*) $(NET)
	$(CXX) $(CXXFLAGS) -march=$(ARCH) -DNET_FILE='"$(NET)"' cpp/*.cpp -o $@ -pthread
quanta-rust: $(wildcard rust/src/*) $(NET)
	cd rust && RUSTFLAGS="-C target-cpu=$(ARCH)" cargo build --release && cp target/release/quanta ../quanta-rust
train: trainer/train.cpp cpp/position.cpp
	$(CXX) $(CXXFLAGS) -march=$(ARCH) -ffast-math $^ -o $@ -pthread

# The two versions must search exactly the same positions.
test: all
	./quanta-cpp test
	cd rust && cargo test --release
	@a=$$(./quanta-cpp bench 13 | cut -d' ' -f1); b=$$(./quanta-rust bench 13 | cut -d' ' -f1); \
	  echo "bench: C++ $$a, Rust $$b"; test "$$a" = "$$b"
clean:
	rm -rf quanta-cpp quanta-rust train rust/target
.PHONY: all test clean
