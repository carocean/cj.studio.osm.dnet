CC = gcc
CFLAGS ?= -O3 -ffp-contract=off -ffast-math -fopenmp-simd
.PHONY: all check clean
all: libdnet.so libcnet.so
libdnet.so: dnet.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -lm
libcnet.so: cnet.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -lm
check: all
	python -c 'import dnet, cnet, vis, scipy; print("C/Python import smoke test passed")'
clean:
	rm -f libdnet.so libcnet.so
