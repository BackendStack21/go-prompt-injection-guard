// Package testutil provides shared helpers for locating test fixtures (the toy
// ONNX model, tokenizer, and ONNX Runtime shared library) across test packages.
package testutil

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// repoRoot derives the module root from this source file's location
// (<root>/internal/testutil/testutil.go).
func repoRoot() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Dir(filepath.Dir(filepath.Dir(file)))
}

// ONNXLib returns the path to an ONNX Runtime shared library, preferring
// ORT_DYLIB_PATH and falling back to ./lib/libonnxruntime.so. It returns ""
// when none is available.
func ONNXLib() string {
	if p := os.Getenv("ORT_DYLIB_PATH"); p != "" {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	for _, name := range []string{"libonnxruntime.so", "libonnxruntime.dylib"} {
		p := filepath.Join(repoRoot(), "lib", name)
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// TestdataDir returns the absolute path to the testdata fixtures directory.
func TestdataDir() string {
	return filepath.Join(repoRoot(), "testdata")
}

// SetupORT points piguard at the bundled ONNX Runtime by setting ORT_DYLIB_PATH
// before any model is loaded. Call it from TestMain. It is a no-op (returning
// false) when no runtime is available, so inference tests can skip.
func SetupORT() bool {
	lib := ONNXLib()
	if lib == "" {
		return false
	}
	_ = os.Setenv("ORT_DYLIB_PATH", lib)
	return true
}

// CopyModelTo copies the toy model.onnx and tokenizer.json fixtures into dst,
// creating it if necessary.
func CopyModelTo(t *testing.T, dst string) {
	t.Helper()
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"model.onnx", "tokenizer.json"} {
		copyFile(t, filepath.Join(TestdataDir(), name), filepath.Join(dst, name))
	}
}

func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
}
