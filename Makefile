CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Werror
NATIVE ?= -march=native
.PHONY: all
all: build/decode build/mix.so

build:
	mkdir -p build

build/mix.so: csrc/mixer.c csrc/bank.h | build
	$(CC) $(CFLAGS) $(NATIVE) -ffp-contract=off -shared -fPIC $< -o $@

build/decode: csrc/decode.c csrc/honex.c csrc/honex.h csrc/state.h | build
	$(CC) $(CFLAGS) $(NATIVE) csrc/decode.c csrc/honex.c -lm -o $@

build/speed: studies/speed.c studies/controls/rope.h csrc/honex.c csrc/honex.h csrc/state.h | build
	$(CC) $(CFLAGS) $(NATIVE) -ffp-contract=off -Icsrc studies/speed.c csrc/honex.c -lm -o $@

build/dyck: studies/dyck.c csrc/honex.c csrc/honex.h csrc/state.h | build
	$(CC) $(CFLAGS) $(NATIVE) -Icsrc studies/dyck.c csrc/honex.c -lm -o $@

build/state_speed: studies/state_speed.c csrc/honex.c csrc/honex.h csrc/state.h csrc/bank.h | build
	$(CC) $(CFLAGS) $(NATIVE) -Icsrc studies/state_speed.c csrc/honex.c -lm -o $@
