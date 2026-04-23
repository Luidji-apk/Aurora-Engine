#!/data/data/com.termux/files/usr/bin/bash
set -e

# Aurora Engine v2.0 Build Script
# Optimized for Termux/Android (ARM64)

echo ">>> Building Aurora Engine v2.0 <<<"

# Create output directory
mkdir -p bin

# Compiler flags
CXX="clang++"
FLAGS="-O3 -std=c++17 -pthread -march=armv8.2-a+dotprod+i8mm"

# 1. Build Main Engine (Aurora)
echo "[1/4] Building Core Engine (aurora-chat)..."
$CXX $FLAGS aurora-chat.cpp -o bin/aurora-chat

# 2. Build Model Generator and Optimizer
echo "[2/5] Building Model Tools..."
$CXX $FLAGS tools/generate_hybrid.cpp -o bin/gen_hybrid
$CXX $FLAGS tools/optimize_i8mm.cpp -o bin/optimize_i8mm

# 3. Build Test Tools
echo "[3/4] Building Test Tools..."
$CXX $FLAGS tools/truth_test.cpp -o bin/truth_test
$CXX $FLAGS tools/test_local_model.cpp -o bin/test_local

# 4. Build Legacy Main (Optional)
echo "[4/4] Building Legacy Main..."
$CXX $FLAGS src/main.cpp -o bin/aurora

# 5. Setup
echo "[5/5] Setting permissions..."
chmod +x bin/*

echo ">>> Build Complete! <<<"
echo "Run './bin/aurora-chat <model_file>' to start."
