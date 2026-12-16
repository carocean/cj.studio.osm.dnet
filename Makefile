CC = gcc
DNET_ARCH ?= -march=native
CFLAGS ?= -O3 -ffp-contract=off -ffast-math -fopenmp-simd
.PHONY: all check clean
all: libdnet.so libcnet.so
libdnet.so: dnet.c dnet_vm.o
	$(CC) -O3 $(DNET_ARCH) -shared -fPIC -o $@ $^ -lm -lmvec
dnet_vm.o: dnet_vm.c
	$(CC) -O3 $(DNET_ARCH) -fopenmp-simd -ffast-math -fPIC -c -o $@ $<
libcnet.so: cnet.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -lm
check: all
	python -c 'import dnet, cnet, vis, scipy; print("C/Python import smoke test passed")'
clean:
	rm -f libdnet.so libcnet.so dnet_vm.o
