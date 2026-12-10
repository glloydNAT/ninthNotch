CC ?= cc
CFLAGS = -std=c11 -O3 -Wall -Wextra -Werror -Iinclude -Isrc
LDFLAGS = -lm

LIB_OBJS = src/bitstream.o src/tokenizer.o src/entropy.o src/codec.o src/benchmark.o
CLI_OBJS = src/main.o

.PHONY: all test clean

all: libnnc.a nnc-c

src/%.o: src/%.c include/nnc.h src/nnc_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

libnnc.a: $(LIB_OBJS)
	ar rcs $@ $^

nnc-c: $(CLI_OBJS) libnnc.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

nnc_test: tests/test_nnc.c libnnc.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test: nnc_test
	./nnc_test

clean:
	rm -f $(LIB_OBJS) $(CLI_OBJS) libnnc.a nnc-c nnc_test
