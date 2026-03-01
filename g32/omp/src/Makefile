CC = gcc-14
CFLAGS = -O2 -fopenmp

all: docs-omp

docs: docs.c
	$(CC) $(CFLAGS) -o docs-omp docs-omp.c

clean:
	rm -f docs-omp
