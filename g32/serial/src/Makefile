CC = gcc-14
CFLAGS = -O2 -fopenmp

all: docs

docs: docs.c
	$(CC) $(CFLAGS) -o docs docs.c

clean:
	rm -f docs
