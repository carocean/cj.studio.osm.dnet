#!/bin/bash
# 编 dnet（c37 起须二单元：dnet_vm.c 以 fast-math 单编，主体照常）
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fopenmp-simd -ffast-math -fPIC -c dnet_vm.c -o dnet_vm.o
gcc -O3 -march=native -shared -fPIC -o libdnet_new.so dnet.c dnet_vm.o -lm -lmvec
mv libdnet_new.so libdnet.so
echo "已编 libdnet.so"
