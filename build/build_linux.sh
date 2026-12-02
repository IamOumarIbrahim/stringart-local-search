#!/bin/sh
# Builds every program into linux/. Same flags as the Windows build (.github/workflows/build.yml).
# -march=x86-64-v3: any x86-64 CPU with AVX2 and FMA (Intel since 2013, AMD since 2015).
set -e
cd "$(dirname "$0")/.."
F="-O3 -march=x86-64-v3 -std=c++17 -static"
mkdir -p linux
for f in src/algorithms/*.cpp; do echo "building $(basename "$f" .cpp)"; g++ $F -o "linux/$(basename "$f" .cpp)" "$f"; done
echo "building eq1_birsak, eq1_baseline, eq1_marks, stringart"
g++ $F -Wno-unknown-pragmas -o linux/eq1_birsak src/eq1_birsak.cpp  # renderer (serial)
g++ $F -o linux/eq1_baseline src/eq1_baseline.cpp
g++ $F -o linux/eq1_marks src/eq1_marks.cpp
g++ -O2 -std=c++17 -static -pthread -o linux/stringart src/stringart.cpp
echo "built into linux/"
