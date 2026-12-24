# Redgum, dual gfx1201 reference worker
CXX := clang++
SDK ?= /opt/rocm
HIP := $(SDK)/lib/llvm/bin/clang++
BIN := build/bin
export TMPDIR := $(abspath build)
COMMON := -O3 -Wall -Wextra -Werror
HIPFLAGS := --rocm-path=$(SDK) --offload-arch=gfx1201 -std=c++20
HOSTFLAGS := -std=c++20 -march=znver2 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -Isrc \
             -DFLASH_PACK_SCALES=1 -DFLASH_MAPPED_UPLOAD=1 -DFLASH_PAIR_ROWS=1 -DFLASH_CLAMP=1 \
             -DFLASH_SPARK=1 -D__HIP_PLATFORM_AMD__=1 -isystem $(SDK)/include
HEADERS := vision/encoder.h $(wildcard src/*.hpp src/*.h src/*.inc tests/*.hpp)
OBJECTS := $(BIN)/spark_device.o $(BIN)/prefill.o $(BIN)/upload.o $(BIN)/vision.o

.PHONY: all
all: $(BIN)/worker build/fixtures/order

$(BIN):
	mkdir -p $@

$(BIN)/vision.o: vision/encoder.hip vision/encoder.h Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -c $< -o $@

$(BIN)/upload.o: src/upload.hip $(HEADERS) Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) $(COMMON) --no-offload-compress -c $< -o $@

$(BIN)/%.o: src/%.hip $(HEADERS) $(wildcard src/*.hip) Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -DFLASH_PACK_SCALES=1 -c $< -o $@

$(BIN)/worker: src/worker.cpp $(OBJECTS) $(HEADERS) Makefile | $(BIN)
	$(CXX) $(HOSTFLAGS) $< $(OBJECTS) -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

build/fixtures/order: profiles/expert-order.txt
	mkdir -p build/fixtures
	cp $< $@

# Offline builds need no GPU. Run the numerical test explicitly on a gfx1201.
$(BIN)/q5_six: tests/q5_six.cpp $(OBJECTS) $(HEADERS) Makefile | $(BIN)
	$(CXX) $(HOSTFLAGS) $< $(OBJECTS) -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

.PHONY: check-q5
check-q5: $(BIN)/q5_six
	$(BIN)/q5_six

$(BIN)/vision_encoder: tests/vision_encoder.cpp $(BIN)/vision.o | $(BIN)
	$(CXX) $(HOSTFLAGS) $< $(BIN)/vision.o -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

$(BIN)/check_models: tools/check_models.cpp src/model.hpp src/native_dense.hpp src/engram_storage.hpp src/context_size.h Makefile | $(BIN)
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -Isrc $< -o $@

$(BIN)/native_dense: tests/native_dense.cpp $(OBJECTS) $(HEADERS) Makefile | $(BIN)
	$(CXX) $(HOSTFLAGS) $< $(OBJECTS) -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

.PHONY: check-native
check-native: $(BIN)/native_dense
	$(BIN)/native_dense

$(BIN)/native_head: tests/native_head.cpp $(OBJECTS) $(HEADERS) Makefile | $(BIN)
	$(CXX) $(HOSTFLAGS) $< $(OBJECTS) -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

$(BIN)/native_draft: tests/native_draft.hip $(HEADERS) $(wildcard src/*.hip) $(BIN)/prefill.o $(BIN)/upload.o Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -DFLASH_PACK_SCALES=1 -Isrc $< $(BIN)/prefill.o $(BIN)/upload.o -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

$(BIN)/native_index $(BIN)/native_prompt: $(BIN)/native_%: tests/native_%.hip $(HEADERS) $(wildcard src/*.hip) $(BIN)/prefill.o $(BIN)/upload.o Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -DFLASH_PACK_SCALES=1 -Isrc $< $(BIN)/prefill.o $(BIN)/upload.o -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

$(BIN)/native_attention: tests/native_attention.hip $(HEADERS) $(wildcard src/*.hip) $(BIN)/prefill.o $(BIN)/upload.o Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -DFLASH_PACK_SCALES=1 -Isrc $< $(BIN)/prefill.o $(BIN)/upload.o -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@

$(BIN)/native_spark: tests/native_spark.hip $(HEADERS) $(wildcard src/*.hip) $(BIN)/prefill.o $(BIN)/upload.o Makefile | $(BIN)
	$(HIP) $(HIPFLAGS) -ffp-contract=off $(COMMON) --no-offload-compress -DFLASH_PACK_SCALES=1 -Isrc $< $(BIN)/prefill.o $(BIN)/upload.o -L$(SDK)/lib -Wl,-rpath,$(SDK)/lib -lamdhip64 -o $@
