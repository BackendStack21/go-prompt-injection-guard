# piguard (Go) — build helpers
#
# The tokenizer bindings (github.com/daulet/tokenizers) link against a native
# static library, and ONNX Runtime is loaded as a shared library at runtime.
# This Makefile fetches the tokenizer static lib and builds both binaries.

GOOS   ?= $(shell go env GOOS)
GOARCH ?= $(shell go env GOARCH)

# daulet/tokenizers release asset for the current platform. Pinned to the
# version of the Go module in go.mod for reproducible builds.
TOKENIZERS_VERSION ?= v1.27.0
LIB_DIR := lib
TOKENIZERS_LIB := $(LIB_DIR)/libtokenizers.a
TOKENIZERS_URL := https://github.com/daulet/tokenizers/releases/download/$(TOKENIZERS_VERSION)/libtokenizers.$(GOOS)-$(GOARCH).tar.gz

# Expected SHA-256 of the extracted libtokenizers.a, keyed by platform and
# version. Verification guards against a tampered or corrupted download. Add an
# entry when building on a new platform (the build prints the actual digest).
SHA256_linux-amd64_v1.27.0  := e6862b31745bb7d07980fcee70e49cd3b4318097609180f5d2d3fb394f305d50
SHA256_darwin-arm64_v1.27.0 := c91ae814afb8fe4f000099972208f60c3aa2d13899a7cd5a31fee2e9e2efbac7
EXPECTED_SHA256 := $(SHA256_$(GOOS)-$(GOARCH)_$(TOKENIZERS_VERSION))

# ONNX Runtime shared library, needed to run the test suite end to end.
# Must be >= the API version required by github.com/yalue/onnxruntime_go.
ORT_VERSION ?= 1.26.0
ifeq ($(GOOS),darwin)
ORT_PKG     := onnxruntime-osx-arm64-$(ORT_VERSION)
ORT_LIBNAME := libonnxruntime.$(ORT_VERSION).dylib
ORT_DEST    := $(LIB_DIR)/libonnxruntime.dylib
else ifeq ($(GOARCH),arm64)
ORT_PKG     := onnxruntime-linux-aarch64-$(ORT_VERSION)
ORT_LIBNAME := libonnxruntime.so.$(ORT_VERSION)
ORT_DEST    := $(LIB_DIR)/libonnxruntime.so
else
ORT_PKG     := onnxruntime-linux-x64-$(ORT_VERSION)
ORT_LIBNAME := libonnxruntime.so.$(ORT_VERSION)
ORT_DEST    := $(LIB_DIR)/libonnxruntime.so
endif
ORT_URL := https://github.com/microsoft/onnxruntime/releases/download/v$(ORT_VERSION)/$(ORT_PKG).tgz

# Expected SHA-256 of the extracted ONNX Runtime library, keyed by platform and
# version (add an entry when building on a new platform; the build prints it).
ORT_SHA256_linux-amd64_1.26.0  := 5bd5bedf736fc501692435d0ec4f6e8b2bdf48cd30af8e6d00d61b3ddc9a7ab8
ORT_SHA256_darwin-arm64_1.26.0 := 30afadcfc3c704f7671f8430d6252956651c1972373901d2be629da2e6a4d8ee
ORT_EXPECTED_SHA256 := $(ORT_SHA256_$(GOOS)-$(GOARCH)_$(ORT_VERSION))

MODULE   := $(shell go list -m)
COVERPKG := $(MODULE),$(MODULE)/cmd/piguard,$(MODULE)/cmd/piguard-server

export CGO_LDFLAGS := -L$(CURDIR)/$(LIB_DIR)

.PHONY: all build test vet cover clean libtokenizers libonnxruntime

all: build

# Download the prebuilt tokenizers static library for this platform.
libtokenizers: $(TOKENIZERS_LIB)

$(TOKENIZERS_LIB):
	@mkdir -p $(LIB_DIR)
	@echo "Downloading libtokenizers $(TOKENIZERS_VERSION) ($(GOOS)-$(GOARCH))..."
	@curl -fsSL -o $(LIB_DIR)/libtokenizers.tar.gz "$(TOKENIZERS_URL)"
	@tar -xzf $(LIB_DIR)/libtokenizers.tar.gz -C $(LIB_DIR)
	@rm -f $(LIB_DIR)/libtokenizers.tar.gz
	@actual=$$(sha256sum $(TOKENIZERS_LIB) | cut -d' ' -f1); \
	if [ -z "$(EXPECTED_SHA256)" ]; then \
		echo "WARNING: no known checksum for $(GOOS)-$(GOARCH) $(TOKENIZERS_VERSION); got $$actual"; \
		echo "         add 'SHA256_$(GOOS)-$(GOARCH)_$(TOKENIZERS_VERSION) := '$$actual' to the Makefile to verify."; \
	elif [ "$$actual" != "$(EXPECTED_SHA256)" ]; then \
		echo "ERROR: checksum mismatch for $(TOKENIZERS_LIB)"; \
		echo "  expected $(EXPECTED_SHA256)"; \
		echo "  got      $$actual"; \
		rm -f $(TOKENIZERS_LIB); \
		exit 1; \
	else \
		echo "Checksum OK ($$actual)"; \
	fi

# Download the ONNX Runtime shared library for this platform.
libonnxruntime: $(ORT_DEST)

$(ORT_DEST):
	@mkdir -p $(LIB_DIR)
	@echo "Downloading ONNX Runtime $(ORT_VERSION) ($(ORT_PKG))..."
	@curl -fsSL -o $(LIB_DIR)/ort.tgz "$(ORT_URL)"
	@tar -xzf $(LIB_DIR)/ort.tgz -C $(LIB_DIR)
	@cp $(LIB_DIR)/$(ORT_PKG)/lib/$(ORT_LIBNAME) $(ORT_DEST)
	@rm -rf $(LIB_DIR)/ort.tgz $(LIB_DIR)/$(ORT_PKG)
	@actual=$$(sha256sum $(ORT_DEST) | cut -d' ' -f1); \
	if [ -z "$(ORT_EXPECTED_SHA256)" ]; then \
		echo "WARNING: no known checksum for ONNX Runtime $(GOOS)-$(GOARCH) $(ORT_VERSION); got $$actual"; \
		echo "         add 'ORT_SHA256_$(GOOS)-$(GOARCH)_$(ORT_VERSION) := '$$actual' to the Makefile to verify."; \
	elif [ "$$actual" != "$(ORT_EXPECTED_SHA256)" ]; then \
		echo "ERROR: checksum mismatch for $(ORT_DEST)"; \
		echo "  expected $(ORT_EXPECTED_SHA256)"; \
		echo "  got      $$actual"; \
		rm -f $(ORT_DEST); \
		exit 1; \
	else \
		echo "ONNX Runtime checksum OK ($$actual)"; \
	fi

VERSION ?= dev
LDFLAGS := -X main.version=$(VERSION)

build: libtokenizers
	@mkdir -p bin
	go build -ldflags "$(LDFLAGS)" -o bin/piguard ./cmd/piguard
	go build -ldflags "$(LDFLAGS)" -o bin/piguard-server ./cmd/piguard-server

# Run the full suite (inference tests need the ONNX Runtime library).
test: libtokenizers libonnxruntime
	go test ./...

vet: libtokenizers
	go vet ./...

# Report production-code coverage across all test binaries.
cover: libtokenizers libonnxruntime
	go test -coverpkg=$(COVERPKG) -coverprofile=coverage.out ./...
	@go tool cover -func=coverage.out | tail -1

clean:
	rm -rf bin $(LIB_DIR) coverage.out
