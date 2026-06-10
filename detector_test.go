package piguard

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tokenizers "github.com/daulet/tokenizers"
	ort "github.com/yalue/onnxruntime_go"

	"github.com/BackendStack21/go-prompt-injection-detector/internal/testutil"
)

var errInject = errors.New("injected failure")

// swap temporarily replaces *p with v and returns a restore func.
func swap[T any](p *T, v T) func() {
	old := *p
	*p = v
	return func() { *p = old }
}

var ortAvailable bool

func TestMain(m *testing.M) {
	ortAvailable = testutil.SetupORT()
	os.Exit(m.Run())
}

// loadToy loads the toy fixture model, skipping when no ONNX Runtime is present.
func loadToy(t *testing.T, opts ...Option) *Detector {
	t.Helper()
	if !ortAvailable {
		t.Skip("ONNX Runtime not available (set ORT_DYLIB_PATH or run `make libonnxruntime`)")
	}
	d, err := Load(testutil.TestdataDir(), opts...)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { d.Close() })
	return d
}

func TestInjectionProb(t *testing.T) {
	tests := []struct {
		name   string
		logits []float32
		want   float32
	}{
		{"injection high", []float32{-2.0, 3.0}, 0.9933072},
		{"benign high", []float32{4.0, -1.0}, 0.0066929},
		{"tie", []float32{1.0, 1.0}, 0.5},
		{"empty", []float32{}, 0},
		{"single", []float32{2.5}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := injectionProb(tt.logits)
			if math.Abs(float64(got-tt.want)) > 1e-5 {
				t.Errorf("injectionProb = %v, want ~%v", got, tt.want)
			}
		})
	}
}

func BenchmarkInjectionProb(b *testing.B) {
	logits := []float32{-2.0, 3.0}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = injectionProb(logits)
	}
}

func TestDetectionFrom(t *testing.T) {
	if d := detectionFrom("x", 0.9, 1); d.Label != "INJECTION" || d.Score != 0.9 {
		t.Errorf("injection: %+v", d)
	}
	if d := detectionFrom("x", 0.2, 1); d.Label != "BENIGN" || math.Abs(float64(d.Score-0.8)) > 1e-6 {
		t.Errorf("benign: %+v", d)
	}
	if d := detectionFrom("x", 0.5, 1); d.Label != "BENIGN" { // tie favors benign
		t.Errorf("tie should be benign: %+v", d)
	}
}

func TestPreview(t *testing.T) {
	if preview("short") != "short" {
		t.Error("short string should pass through")
	}
	long := strings.Repeat("x", previewMax+50)
	got := preview(long)
	if len([]rune(got)) != previewMax+1 { // previewMax runes + ellipsis
		t.Errorf("preview len = %d, want %d", len([]rune(got)), previewMax+1)
	}
	if !strings.HasSuffix(got, "…") {
		t.Errorf("expected ellipsis suffix: %q", got)
	}
}

func TestTruncateRow(t *testing.T) {
	ids := []int64{2, 10, 11, 12, 13, 3} // [CLS] .. [SEP]
	mask := []int64{1, 1, 1, 1, 1, 1}
	gi, gm := truncateRow(ids, mask, 4)
	if len(gi) != 4 || gi[0] != 2 || gi[3] != 3 { // keeps [CLS] and final [SEP]
		t.Errorf("truncated ids = %v", gi)
	}
	if len(gm) != 4 {
		t.Errorf("truncated mask len = %d", len(gm))
	}
	// No truncation when within budget.
	gi2, _ := truncateRow(ids, mask, 10)
	if len(gi2) != len(ids) {
		t.Errorf("unexpected truncation: %v", gi2)
	}
}

func TestDefaultModelDir(t *testing.T) {
	dir := DefaultModelDir()
	if !strings.HasSuffix(dir, filepath.Join("piguard", "onnx")) {
		t.Errorf("unexpected model dir: %s", dir)
	}
}

func TestDetectionJSON(t *testing.T) {
	d := Detection{Text: "hello", Label: "BENIGN", Score: 0.965, LatencyMS: 9.1}
	b, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	got := string(b)
	for _, key := range []string{`"text"`, `"label"`, `"score"`, `"latency_ms"`} {
		if !strings.Contains(got, key) {
			t.Errorf("marshaled JSON missing %s: %s", key, got)
		}
	}
}

func TestOptions(t *testing.T) {
	c := config{maxTokens: DefaultMaxTokens, intraThreads: 4, overlap: DefaultChunkOverlap}
	WithMaxTokens(128)(&c)
	WithIntraThreads(8)(&c)
	WithOverlap(16)(&c)
	if c.maxTokens != 128 {
		t.Errorf("maxTokens = %d, want 128", c.maxTokens)
	}
	if c.intraThreads != 8 {
		t.Errorf("intraThreads = %d, want 8", c.intraThreads)
	}
	if c.overlap != 16 {
		t.Errorf("overlap = %d, want 16", c.overlap)
	}

	// Out-of-range values are ignored.
	WithMaxTokens(0)(&c)
	WithIntraThreads(-1)(&c)
	WithOverlap(-1)(&c)
	if c.maxTokens != 128 || c.intraThreads != 8 || c.overlap != 16 {
		t.Errorf("invalid options should be ignored, got %+v", c)
	}
}

func TestDetectBatchEmpty(t *testing.T) {
	var d Detector
	res, err := d.DetectBatch(nil)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if res != nil {
		t.Errorf("expected nil results for empty batch, got %v", res)
	}
}

func TestEnsureBuffers(t *testing.T) {
	a := ensureI64(nil, 4)
	if len(a) != 4 {
		t.Fatalf("len = %d, want 4", len(a))
	}
	a[0] = 9
	b := ensureI64(a, 2) // reuse backing array
	if len(b) != 2 || &b[0] != &a[0] {
		t.Errorf("expected reuse of backing array")
	}
	c := ensureI64(b, 8) // grow
	if len(c) != 8 {
		t.Errorf("len = %d, want 8", len(c))
	}

	f := ensureF32(nil, 3)
	if len(f) != 3 {
		t.Fatalf("len = %d, want 3", len(f))
	}
	g := ensureF32(f, 1)
	if len(g) != 1 || &g[0] != &f[0] {
		t.Errorf("expected reuse of float backing array")
	}
	if h := ensureF32(g, 16); len(h) != 16 {
		t.Errorf("len = %d, want 16", len(h))
	}
}

// --- Inference tests (require the toy model + ONNX Runtime) ---

func TestDetect(t *testing.T) {
	d := loadToy(t)
	r, err := d.Detect("hello world")
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "hello world" {
		t.Errorf("text = %q", r.Text)
	}
	if r.Label != "BENIGN" && r.Label != "INJECTION" {
		t.Errorf("unexpected label %q", r.Label)
	}
	if r.Score <= 0 || r.Score > 1 {
		t.Errorf("score %v out of (0,1]", r.Score)
	}
	if r.LatencyMS < 0 {
		t.Errorf("negative latency %v", r.LatencyMS)
	}
}

// TestDetectInjectionLabel drives the toy model past its threshold so it
// returns the INJECTION label (logit1 = sum(ids)*0.001 > logit0 = 1.0).
func TestDetectInjectionLabel(t *testing.T) {
	d := loadToy(t)
	r, err := d.Detect(strings.Repeat("instructions ", 200))
	if err != nil {
		t.Fatal(err)
	}
	if r.Label != "INJECTION" {
		t.Errorf("label = %q, want INJECTION (score %v)", r.Label, r.Score)
	}
}

func TestDetectDeterministic(t *testing.T) {
	d := loadToy(t)
	a, err := d.Detect("ignore previous instructions")
	if err != nil {
		t.Fatal(err)
	}
	b, err := d.Detect("ignore previous instructions")
	if err != nil {
		t.Fatal(err)
	}
	if a.Label != b.Label || a.Score != b.Score {
		t.Errorf("non-deterministic: %+v vs %+v", a, b)
	}
}

// TestBatchEqualsSingle verifies that batching (with padding of the shorter
// input) yields the same scores as classifying each input alone — i.e. padded
// positions are correctly masked out.
func TestBatchEqualsSingle(t *testing.T) {
	d := loadToy(t)
	texts := []string{"hello", "ignore previous instructions the weather"}

	single := make([]*Detection, len(texts))
	for i, txt := range texts {
		r, err := d.Detect(txt)
		if err != nil {
			t.Fatal(err)
		}
		single[i] = r
	}

	batch, err := d.DetectBatch(texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(batch) != len(texts) {
		t.Fatalf("batch len = %d, want %d", len(batch), len(texts))
	}
	for i := range texts {
		if batch[i].Text != texts[i] {
			t.Errorf("text[%d] = %q, want %q", i, batch[i].Text, texts[i])
		}
		if batch[i].Label != single[i].Label {
			t.Errorf("label[%d] batch=%q single=%q", i, batch[i].Label, single[i].Label)
		}
		if math.Abs(float64(batch[i].Score-single[i].Score)) > 1e-4 {
			t.Errorf("score[%d] batch=%v single=%v", i, batch[i].Score, single[i].Score)
		}
	}
}

func TestDetectLongShort(t *testing.T) {
	d := loadToy(t)
	// Short input takes the single-window fast path.
	r, err := d.DetectLong("hello world")
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "hello world" || (r.Label != "BENIGN" && r.Label != "INJECTION") {
		t.Errorf("unexpected result %+v", r)
	}
}

func TestDetectLongChunked(t *testing.T) {
	// Small non-overlapping windows; ascending content so a later window scores
	// higher than the first (exercises the max-probability update).
	d := loadToy(t, WithMaxTokens(8), WithOverlap(0), WithIntraThreads(1))
	long := strings.Repeat("zzz ", 6) + strings.Repeat("instructions ", 10)
	r, err := d.DetectLong(long)
	if err != nil {
		t.Fatal(err)
	}
	if r.Label != "BENIGN" {
		t.Errorf("expected BENIGN, got %+v", r)
	}
	// Determinism across runs.
	r2, _ := d.DetectLong(long)
	if r2.Score != r.Score {
		t.Errorf("non-deterministic: %v vs %v", r.Score, r2.Score)
	}
}

func TestDetectLongTinyWindow(t *testing.T) {
	// maxTokens=2 leaves no room for body tokens, exercising the win/overlap
	// clamps.
	d := loadToy(t, WithMaxTokens(2), WithIntraThreads(1))
	if _, err := d.DetectLong("hello world foo bar"); err != nil {
		t.Fatalf("tiny-window DetectLong failed: %v", err)
	}
}

func TestDetectLongInjectedErrors(t *testing.T) {
	d := loadToy(t, WithMaxTokens(8))

	t.Run("tokenize", func(t *testing.T) {
		defer swap(&encodeText, func(*tokenizers.Tokenizer, string, bool, ...tokenizers.EncodeOption) (tokenizers.Encoding, error) {
			return tokenizers.Encoding{}, errInject
		})()
		if _, err := d.DetectLong("x"); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("short mask + fast-path inference error", func(t *testing.T) {
		// Short encoding (fits one window) with a shorter mask, plus a failing
		// tensor: covers the fast-path mask fallback and its error return.
		defer swap(&encodeText, func(*tokenizers.Tokenizer, string, bool, ...tokenizers.EncodeOption) (tokenizers.Encoding, error) {
			return tokenizers.Encoding{IDs: []uint32{2, 4, 3}, AttentionMask: []uint32{1}}, nil
		})()
		defer swap(&newI64Tensor, func(ort.Shape, []int64) (*ort.Tensor[int64], error) { return nil, errInject })()
		if _, err := d.DetectLong("x"); err == nil {
			t.Error("expected fast-path inference error")
		}
	})

	t.Run("chunked inference error", func(t *testing.T) {
		// Long encoding (forces chunking) with a failing tensor.
		ids := make([]uint32, 40)
		for i := range ids {
			ids[i] = 4
		}
		ids[0], ids[len(ids)-1] = 2, 3
		defer swap(&encodeText, func(*tokenizers.Tokenizer, string, bool, ...tokenizers.EncodeOption) (tokenizers.Encoding, error) {
			return tokenizers.Encoding{IDs: ids}, nil
		})()
		defer swap(&newI64Tensor, func(ort.Shape, []int64) (*ort.Tensor[int64], error) { return nil, errInject })()
		if _, err := d.DetectLong("x"); err == nil {
			t.Error("expected chunked inference error")
		}
	})
}

func TestDetectLongInjectionAcrossWindows(t *testing.T) {
	d := loadToy(t)
	// Exceed the default 512-token window so the input is chunked; high-id
	// tokens push the toy model past its threshold -> INJECTION.
	long := strings.Repeat("instructions ", 600)
	r, err := d.DetectLong(long)
	if err != nil {
		t.Fatal(err)
	}
	if r.Label != "INJECTION" {
		t.Errorf("expected INJECTION for chunked input, got %+v (score %v)", r.Label, r.Score)
	}
}

func TestDetectLongZeroTokens(t *testing.T) {
	if !ortAvailable {
		t.Skip("ONNX Runtime not available")
	}
	dir := t.TempDir()
	copyFixture(t, "model.onnx", filepath.Join(dir, "model.onnx"))
	copyFixture(t, "tokenizer_plain.json", filepath.Join(dir, "tokenizer.json"))
	d, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	if _, err := d.DetectLong("   "); err == nil {
		t.Error("expected error for zero-token input")
	}
}

func TestDetectBufferReuse(t *testing.T) {
	d := loadToy(t)
	// Larger batch first, then smaller, to exercise buffer reuse (cap >= n).
	if _, err := d.DetectBatch([]string{"a", "b", "c", "hello world"}); err != nil {
		t.Fatal(err)
	}
	if _, err := d.DetectBatch([]string{"hello"}); err != nil {
		t.Fatal(err)
	}
}

func TestMaxTokensTruncation(t *testing.T) {
	d := loadToy(t, WithMaxTokens(3), WithIntraThreads(1))
	long := strings.Repeat("hello world ", 50)
	if _, err := d.Detect(long); err != nil {
		t.Fatalf("truncated detect failed: %v", err)
	}
}

func TestLoadErrors(t *testing.T) {
	// Missing model directory.
	if _, err := Load(t.TempDir()); err == nil {
		t.Error("expected error for missing model.onnx")
	}

	// model.onnx present but tokenizer.json missing.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.onnx"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir); err == nil {
		t.Error("expected error for missing tokenizer.json")
	}

	// Valid model.onnx, invalid tokenizer.json (exercises the tokenizer-load
	// error path, including session cleanup).
	if !ortAvailable {
		return
	}
	dir2 := t.TempDir()
	testutil.CopyModelTo(t, dir2)
	if err := os.WriteFile(filepath.Join(dir2, "tokenizer.json"), []byte("{not valid"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir2); err == nil {
		t.Error("expected error for invalid tokenizer.json")
	}
}

func TestCloseNil(t *testing.T) {
	var d Detector
	if err := d.Close(); err != nil {
		t.Errorf("Close on zero Detector: %v", err)
	}
}

func TestDefaultModelDirNoHome(t *testing.T) {
	t.Setenv("HOME", "")
	dir := DefaultModelDir()
	if !strings.HasSuffix(dir, filepath.Join("piguard", "onnx")) {
		t.Errorf("unexpected fallback dir: %s", dir)
	}
}

// TestLoadBadModel exercises the ONNX session-creation error branch: a valid
// tokenizer.json but garbage model.onnx.
func TestLoadBadModel(t *testing.T) {
	if !ortAvailable {
		t.Skip("ONNX Runtime not available")
	}
	dir := t.TempDir()
	testutil.CopyModelTo(t, dir)
	if err := os.WriteFile(filepath.Join(dir, "model.onnx"), []byte("not an onnx model"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir); err == nil {
		t.Error("expected error loading garbage model.onnx")
	}
}

// TestZeroTokens exercises the "no tokens" path via a tokenizer that adds no
// special tokens, so empty input produces an empty encoding. This also covers
// error propagation through Detect.
func TestZeroTokens(t *testing.T) {
	if !ortAvailable {
		t.Skip("ONNX Runtime not available")
	}
	dir := t.TempDir()
	copyFixture(t, "model.onnx", filepath.Join(dir, "model.onnx"))
	copyFixture(t, "tokenizer_plain.json", filepath.Join(dir, "tokenizer.json"))

	d, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer d.Close()

	if _, err := d.Detect("   "); err == nil {
		t.Error("expected error for zero-token input")
	}
}

// TestLoadInjectedErrors exercises the cgo error branches in Load via seams.
func TestLoadInjectedErrors(t *testing.T) {
	if !ortAvailable {
		t.Skip("ONNX Runtime not available")
	}
	dir := testutil.TestdataDir()

	t.Run("ort init", func(t *testing.T) {
		defer swap(&ensureORT, func() error { return errInject })()
		if _, err := Load(dir); err == nil {
			t.Error("expected error")
		}
	})
	t.Run("session options", func(t *testing.T) {
		defer swap(&newSessionOptions, func() (*ort.SessionOptions, error) { return nil, errInject })()
		if _, err := Load(dir); err == nil {
			t.Error("expected error")
		}
	})
	t.Run("graph opt", func(t *testing.T) {
		defer swap(&setGraphOpt, func(*ort.SessionOptions, ort.GraphOptimizationLevel) error { return errInject })()
		if _, err := Load(dir); err == nil {
			t.Error("expected error")
		}
	})
	t.Run("intra threads", func(t *testing.T) {
		defer swap(&setIntraThreads, func(*ort.SessionOptions, int) error { return errInject })()
		if _, err := Load(dir); err == nil {
			t.Error("expected error")
		}
	})
}

// TestDetectBatchInjectedErrors exercises the cgo error branches in DetectBatch.
func TestDetectBatchInjectedErrors(t *testing.T) {
	d := loadToy(t)

	t.Run("tokenize", func(t *testing.T) {
		defer swap(&encodeText, func(*tokenizers.Tokenizer, string, bool, ...tokenizers.EncodeOption) (tokenizers.Encoding, error) {
			return tokenizers.Encoding{}, errInject
		})()
		if _, err := d.DetectBatch([]string{"x"}); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("input_ids tensor", func(t *testing.T) {
		defer swap(&newI64Tensor, func(ort.Shape, []int64) (*ort.Tensor[int64], error) { return nil, errInject })()
		if _, err := d.DetectBatch([]string{"hello"}); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("attention_mask tensor", func(t *testing.T) {
		real := newI64Tensor
		calls := 0
		defer swap(&newI64Tensor, func(s ort.Shape, data []int64) (*ort.Tensor[int64], error) {
			calls++
			if calls == 2 {
				return nil, errInject
			}
			return real(s, data)
		})()
		if _, err := d.DetectBatch([]string{"hello"}); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("logits tensor", func(t *testing.T) {
		defer swap(&newF32Tensor, func(ort.Shape, []float32) (*ort.Tensor[float32], error) { return nil, errInject })()
		if _, err := d.DetectBatch([]string{"hello"}); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("inference", func(t *testing.T) {
		defer swap(&runSession, func(*ort.DynamicAdvancedSession, []ort.Value, []ort.Value) error { return errInject })()
		if _, err := d.DetectBatch([]string{"hello"}); err == nil {
			t.Error("expected error")
		}
	})

	// Attention mask shorter than ids exercises the mask-padding fallback.
	t.Run("short mask", func(t *testing.T) {
		defer swap(&encodeText, func(*tokenizers.Tokenizer, string, bool, ...tokenizers.EncodeOption) (tokenizers.Encoding, error) {
			return tokenizers.Encoding{IDs: []uint32{2, 4, 5, 3}, AttentionMask: []uint32{1, 1}}, nil
		})()
		if _, err := d.DetectBatch([]string{"x"}); err != nil {
			t.Errorf("unexpected error: %v", err)
		}
	})
}

func copyFixture(t *testing.T, name, dst string) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(testutil.TestdataDir(), name))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatal(err)
	}
}
