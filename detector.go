// Package piguard provides fast local prompt injection detection.
//
// It wraps the PIGuard ONNX model (DeBERTa-v3-base, ACL 2025) for binary
// classification of text into BENIGN or INJECTION. Inference runs through
// ONNX Runtime and the HuggingFace tokenizers library — no Python at runtime.
package piguard

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	tokenizers "github.com/daulet/tokenizers"
	ort "github.com/yalue/onnxruntime_go"
)

// ModelID is the HuggingFace model identifier used for tokenizer download.
const ModelID = "leolee99/PIGuard"

// SocketPath is the default Unix socket path for the daemon.
const SocketPath = "/tmp/piguard.sock"

// DefaultMaxTokens is the token window the model was trained on
// (DeBERTa-v3-base). Inputs are truncated to this many tokens, which bounds
// per-query cost and keeps inputs in distribution.
const DefaultMaxTokens = 512

// DefaultChunkOverlap is the number of tokens consecutive DetectLong windows
// overlap by default.
const DefaultChunkOverlap = 64

// DefaultLongBatchSize is the maximum number of windows classified in a single
// ONNX call during DetectLong. Capping this bounds the peak activation-memory
// cost of a large document scan regardless of how many windows it produces.
const DefaultLongBatchSize = 32

// padTokenID is the DeBERTa-v3 [PAD] token id, used to pad batched sequences.
// Padded positions are masked out, so the value only needs to be in range.
const padTokenID = 0

// Detection is the classification result for a single text.
type Detection struct {
	Text      string  `json:"text"`
	Label     string  `json:"label"`
	Score     float32 `json:"score"`
	LatencyMS float64 `json:"latency_ms"`
}

// Detector is an ONNX-backed prompt injection detector. It loads the model
// once and reuses it for all subsequent queries.
//
// A Detector is not safe for concurrent use; serialize calls to Detect /
// DetectBatch or guard the Detector with a mutex. For high-throughput serving
// see the micro-batching server in cmd/piguard-server.
type Detector struct {
	session       *ort.DynamicAdvancedSession
	tokenizer     *tokenizers.Tokenizer
	maxTokens     int
	overlap       int
	longBatchSize int

	// Scratch buffers reused across (serialized) calls to avoid per-batch
	// allocation. ort.NewTensor wraps these slices zero-copy, so they must not
	// be touched while a tensor over them is live — which never overlaps,
	// because calls are serialized and tensors are destroyed before the next.
	idsBuf  []int64
	maskBuf []int64
	outBuf  []float32
}

// config holds Detector load options.
type config struct {
	maxTokens     int
	intraThreads  int
	overlap       int
	longBatchSize int
}

// Option configures a Detector at load time.
type Option func(*config)

// WithMaxTokens sets the maximum number of tokens per window (default 512).
// Single-shot Detect/DetectBatch truncate longer inputs to this many tokens;
// DetectLong splits longer inputs into windows of this size.
func WithMaxTokens(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.maxTokens = n
		}
	}
}

// WithIntraThreads sets the number of intra-op threads ONNX Runtime uses per
// inference (default 4). For batched, CPU-bound throughput, set this to the
// number of available cores.
func WithIntraThreads(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.intraThreads = n
		}
	}
}

// WithOverlap sets how many tokens consecutive DetectLong windows overlap
// (default 64), so an injection straddling a window boundary is still seen.
func WithOverlap(n int) Option {
	return func(c *config) {
		if n >= 0 {
			c.overlap = n
		}
	}
}

// WithLongBatchSize sets the maximum number of windows classified in a single
// ONNX call during DetectLong (default 32). Smaller values reduce peak memory
// for very large documents; larger values may improve throughput if the GPU or
// CPU can handle wider batches.
func WithLongBatchSize(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.longBatchSize = n
		}
	}
}

var (
	ortInitOnce sync.Once
	ortInitErr  error
)

// Indirection points for the underlying ONNX Runtime / tokenizer calls. They
// are kept as variables (defaulting to the real functions) so tests can inject
// failures into the otherwise-unreachable cgo error paths.
var (
	ensureORT         = initORT
	newSessionOptions = ort.NewSessionOptions
	setGraphOpt       = (*ort.SessionOptions).SetGraphOptimizationLevel
	setIntraThreads   = (*ort.SessionOptions).SetIntraOpNumThreads
	encodeText        = (*tokenizers.Tokenizer).EncodeWithOptionsErr
	newI64Tensor      = ort.NewTensor[int64]
	newF32Tensor      = ort.NewTensor[float32]
	runSession        = (*ort.DynamicAdvancedSession).Run
)

// initORT initializes the ONNX Runtime environment exactly once.
//
// The ONNX Runtime shared library is located via the ORT_DYLIB_PATH
// environment variable when set; otherwise the platform default
// ("onnxruntime.so" / "onnxruntime.dll") is used.
func initORT() error {
	ortInitOnce.Do(func() {
		if p := os.Getenv("ORT_DYLIB_PATH"); p != "" {
			ort.SetSharedLibraryPath(p)
		}
		ortInitErr = ort.InitializeEnvironment()
	})
	return ortInitErr
}

// Load builds a Detector from a directory containing model.onnx and
// tokenizer.json. It returns an error if either file is missing or cannot be
// loaded.
func Load(modelDir string, opts ...Option) (*Detector, error) {
	cfg := config{maxTokens: DefaultMaxTokens, intraThreads: 4, overlap: DefaultChunkOverlap, longBatchSize: DefaultLongBatchSize}
	for _, o := range opts {
		o(&cfg)
	}

	onnxPath := filepath.Join(modelDir, "model.onnx")
	if _, err := os.Stat(onnxPath); err != nil {
		return nil, fmt.Errorf("ONNX model not found at %s\nRun: python scripts/export_onnx.py", onnxPath)
	}

	tokenizerPath := filepath.Join(modelDir, "tokenizer.json")
	tokenizerData, err := os.ReadFile(tokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.json not found at %s", tokenizerPath)
	}

	if err := ensureORT(); err != nil {
		return nil, fmt.Errorf("onnxruntime init: %w", err)
	}

	sessOpts, err := newSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("session options: %w", err)
	}
	defer sessOpts.Destroy()
	if err := setGraphOpt(sessOpts, ort.GraphOptimizationLevelEnableAll); err != nil {
		return nil, fmt.Errorf("optimization level: %w", err)
	}
	if err := setIntraThreads(sessOpts, cfg.intraThreads); err != nil {
		return nil, fmt.Errorf("intra threads: %w", err)
	}

	session, err := ort.NewDynamicAdvancedSession(
		onnxPath,
		[]string{"input_ids", "attention_mask"},
		[]string{"logits"},
		sessOpts,
	)
	if err != nil {
		return nil, fmt.Errorf("load ONNX: %w", err)
	}

	// Truncation is applied per-window in code (see truncateRow / DetectLong),
	// so the tokenizer itself returns the full token sequence.
	tokenizer, err := tokenizers.FromBytes(tokenizerData)
	if err != nil {
		_ = session.Destroy()
		return nil, fmt.Errorf("tokenizer: %w", err)
	}

	return &Detector{
		session:       session,
		tokenizer:     tokenizer,
		maxTokens:     cfg.maxTokens,
		overlap:       cfg.overlap,
		longBatchSize: cfg.longBatchSize,
	}, nil
}

// Close releases the resources held by the Detector.
func (d *Detector) Close() error {
	if d.tokenizer != nil {
		_ = d.tokenizer.Close()
	}
	if d.session != nil {
		return d.session.Destroy()
	}
	return nil
}

// Detect classifies a single text as BENIGN or INJECTION.
func (d *Detector) Detect(text string) (*Detection, error) {
	results, err := d.DetectBatch([]string{text})
	if err != nil {
		return nil, err
	}
	return results[0], nil
}

// DetectBatch classifies many texts in a single ONNX inference. Sequences are
// padded to the longest in the batch (padded positions are masked out), which
// amortizes per-call overhead and keeps the CPU busy — the primitive behind
// high-throughput serving. Inputs longer than the token window are truncated;
// use DetectLong to scan inputs larger than the window in full.
//
// The reported LatencyMS for each result is the batch wall time amortized
// across the batch (elapsed / len(texts)).
func (d *Detector) DetectBatch(texts []string) ([]*Detection, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	start := time.Now()
	batch := len(texts)

	idsRows := make([][]int64, batch)
	maskRows := make([][]int64, batch)
	for i, text := range texts {
		enc, err := encodeText(d.tokenizer, text, true, tokenizers.WithReturnAttentionMask())
		if err != nil {
			return nil, fmt.Errorf("tokenization: %w", err)
		}
		if len(enc.IDs) == 0 {
			return nil, fmt.Errorf("tokenization produced no tokens for input %d", i)
		}
		ids := make([]int64, len(enc.IDs))
		mask := make([]int64, len(enc.IDs))
		for j := range enc.IDs {
			ids[j] = int64(enc.IDs[j])
			if j < len(enc.AttentionMask) {
				mask[j] = int64(enc.AttentionMask[j])
			} else {
				mask[j] = 1
			}
		}
		idsRows[i], maskRows[i] = truncateRow(ids, mask, d.maxTokens)
	}

	probs, err := d.classifyRows(idsRows, maskRows)
	if err != nil {
		return nil, err
	}

	perItemMS := float64(time.Since(start).Microseconds()) / 1000.0 / float64(batch)
	results := make([]*Detection, batch)
	for i := range texts {
		results[i] = detectionFrom(texts[i], probs[i], perItemMS)
	}
	return results, nil
}

// DetectLong classifies arbitrarily long text in full. It splits the token
// sequence into overlapping windows of at most maxTokens, classifies every
// window in a single batched inference, and returns the most suspicious
// window's verdict (the maximum injection probability). This avoids the silent
// truncation of Detect/DetectBatch — appropriate for scanning large tool or
// document outputs for indirect prompt injection.
//
// The returned Detection.Text is a bounded preview of the input, not the whole
// document, so a large input is not copied back to the caller.
func (d *Detector) DetectLong(text string) (*Detection, error) {
	start := time.Now()

	enc, err := encodeText(d.tokenizer, text, true, tokenizers.WithReturnAttentionMask())
	if err != nil {
		return nil, fmt.Errorf("tokenization: %w", err)
	}
	ids := enc.IDs
	if len(ids) == 0 {
		return nil, fmt.Errorf("tokenization produced no tokens")
	}

	// Fits in a single window — classify directly.
	if len(ids) <= d.maxTokens {
		row := make([]int64, len(ids))
		mask := make([]int64, len(ids))
		for j := range ids {
			row[j] = int64(ids[j])
			if j < len(enc.AttentionMask) {
				mask[j] = int64(enc.AttentionMask[j])
			} else {
				mask[j] = 1
			}
		}
		probs, err := d.classifyRows([][]int64{row}, [][]int64{mask})
		if err != nil {
			return nil, err
		}
		return detectionFrom(preview(text), probs[0], elapsedMS(start)), nil
	}

	// Window the body tokens (between the leading/trailing special tokens),
	// re-wrapping each window with the original special tokens.
	cls := int64(ids[0])
	sep := int64(ids[len(ids)-1])
	body := ids[1 : len(ids)-1]

	win := d.maxTokens - 2
	if win < 1 {
		win = 1
	}
	overlap := d.overlap
	if overlap >= win {
		overlap = win / 2
	}
	// stride is >= 1: the clamp above guarantees overlap <= win-1.
	stride := win - overlap

	var idsRows, maskRows [][]int64
	for s := 0; s < len(body); s += stride {
		e := s + win
		if e > len(body) {
			e = len(body)
		}
		row := make([]int64, 0, e-s+2)
		row = append(row, cls)
		for _, t := range body[s:e] {
			row = append(row, int64(t))
		}
		row = append(row, sep)
		mask := make([]int64, len(row))
		for i := range mask {
			mask[i] = 1
		}
		idsRows = append(idsRows, row)
		maskRows = append(maskRows, mask)
		if e == len(body) {
			break
		}
	}

	// Classify windows in sub-batches to bound peak activation memory.
	bsz := d.longBatchSize
	if bsz <= 0 {
		bsz = DefaultLongBatchSize
	}
	var maxProb float32
	for start2 := 0; start2 < len(idsRows); start2 += bsz {
		end := start2 + bsz
		if end > len(idsRows) {
			end = len(idsRows)
		}
		probs, err := d.classifyRows(idsRows[start2:end], maskRows[start2:end])
		if err != nil {
			return nil, err
		}
		for _, p := range probs {
			if p > maxProb {
				maxProb = p
			}
		}
	}
	return detectionFrom(preview(text), maxProb, elapsedMS(start)), nil
}

// previewMax bounds the echoed text in a DetectLong result so a large document
// is not copied back to the caller.
const previewMax = 200

// preview returns s unchanged when short, otherwise the first previewMax runes
// followed by an ellipsis.
func preview(s string) string {
	r := []rune(s)
	if len(r) <= previewMax {
		return s
	}
	return string(r[:previewMax]) + "…"
}

// classifyRows runs inference on pre-tokenized rows (each already within the
// token window, including special tokens) and returns P(injection) per row.
func (d *Detector) classifyRows(idsRows, maskRows [][]int64) ([]float32, error) {
	batch := len(idsRows)
	maxLen := 0
	for _, r := range idsRows {
		if len(r) > maxLen {
			maxLen = len(r)
		}
	}

	// Fill reused [batch, maxLen] padded buffers (padded positions masked out).
	size := batch * maxLen
	d.idsBuf = ensureI64(d.idsBuf, size)
	d.maskBuf = ensureI64(d.maskBuf, size)
	idsVec, maskVec := d.idsBuf, d.maskBuf
	for i := 0; i < batch; i++ {
		base := i * maxLen
		ids, mask := idsRows[i], maskRows[i]
		for j := 0; j < maxLen; j++ {
			if j < len(ids) {
				idsVec[base+j] = ids[j]
				maskVec[base+j] = mask[j]
			} else {
				idsVec[base+j] = padTokenID
				maskVec[base+j] = 0
			}
		}
	}

	shape := ort.NewShape(int64(batch), int64(maxLen))
	inputIDs, err := newI64Tensor(shape, idsVec)
	if err != nil {
		return nil, fmt.Errorf("input_ids tensor: %w", err)
	}
	defer inputIDs.Destroy()

	attention, err := newI64Tensor(shape, maskVec)
	if err != nil {
		return nil, fmt.Errorf("attention_mask tensor: %w", err)
	}
	defer attention.Destroy()

	// PIGuard is a binary classifier: logits shape is [batch, 2]. The output
	// tensor wraps a reused buffer that Run fills in place.
	d.outBuf = ensureF32(d.outBuf, batch*2)
	logitsTensor, err := newF32Tensor(ort.NewShape(int64(batch), 2), d.outBuf)
	if err != nil {
		return nil, fmt.Errorf("logits tensor: %w", err)
	}
	defer logitsTensor.Destroy()

	if err := runSession(d.session,
		[]ort.Value{inputIDs, attention},
		[]ort.Value{logitsTensor},
	); err != nil {
		return nil, fmt.Errorf("inference: %w", err)
	}

	probs := make([]float32, batch)
	for i := 0; i < batch; i++ {
		probs[i] = injectionProb(d.outBuf[i*2 : i*2+2])
	}
	return probs, nil
}

// truncateRow shortens a tokenized row to at most max tokens while preserving
// the leading and trailing special tokens (e.g. [CLS] … [SEP]).
func truncateRow(ids, mask []int64, max int) ([]int64, []int64) {
	if len(ids) <= max {
		return ids, mask
	}
	tIds := make([]int64, max)
	tMask := make([]int64, max)
	copy(tIds, ids[:max-1])
	copy(tMask, mask[:max-1])
	tIds[max-1] = ids[len(ids)-1]
	tMask[max-1] = mask[len(mask)-1]
	return tIds, tMask
}

// detectionFrom builds a Detection from an injection probability.
func detectionFrom(text string, injProb float32, ms float64) *Detection {
	// id2label: 0 = benign, 1 = injection. Ties (0.5) favor benign.
	label, score := "BENIGN", 1-injProb
	if injProb > 0.5 {
		label, score = "INJECTION", injProb
	}
	return &Detection{Text: text, Label: label, Score: score, LatencyMS: ms}
}

func elapsedMS(start time.Time) float64 {
	return float64(time.Since(start).Microseconds()) / 1000.0
}

// ensureI64 returns a slice of length n, reusing b's backing array when large
// enough.
func ensureI64(b []int64, n int) []int64 {
	if cap(b) >= n {
		return b[:n]
	}
	return make([]int64, n)
}

// ensureF32 returns a slice of length n, reusing b's backing array when large
// enough.
func ensureF32(b []float32, n int) []float32 {
	if cap(b) >= n {
		return b[:n]
	}
	return make([]float32, n)
}

// injectionProb returns P(label = injection) from the two-class logits, using
// the numerically stable softmax of the binary case.
func injectionProb(logits []float32) float32 {
	if len(logits) < 2 {
		return 0
	}
	benign, injection := logits[0], logits[1]
	m := benign
	if injection > m {
		m = injection
	}
	eb := float32(math.Exp(float64(benign - m)))
	ei := float32(math.Exp(float64(injection - m)))
	return ei / (eb + ei)
}

// DefaultModelDir resolves the default model directory (~/.cache/piguard/onnx).
func DefaultModelDir() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		home = "."
	}
	return filepath.Join(home, ".cache", "piguard", "onnx")
}
