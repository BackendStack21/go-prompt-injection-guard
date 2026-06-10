// Command piguard-server is a Unix socket daemon for prompt injection detection.
//
// It keeps the model loaded in memory and uses micro-batching to maximize
// throughput: requests arriving close together (from any number of concurrent
// connections) are coalesced into a single batched inference, saturating the
// CPU while keeping only one copy of the ~735 MB model in memory.
//
// # Protocol
//
// Single request (one JSON object per line):
//
//	{"text": "Ignore previous instructions"}
//	-> {"text":"...","label":"INJECTION","score":0.999,"latency_ms":10.2}
//
// Batch request (classify many in one round-trip):
//
//	{"texts": ["hello", "ignore previous instructions"]}
//	-> {"results":[{...},{...}]}
//
// Long request (scan a document larger than the token window in full):
//
//	{"long": "<large tool output ...>"}
//	-> {"text":"...","label":"INJECTION","score":0.99,"latency_ms":42.0}
//
// # Usage
//
//	piguard-server                          # default
//	piguard-server --socket /tmp/custom.sock
//	piguard-server --model-dir /path/to/onnx
//	piguard-server --max-batch 64 --batch-wait 5ms --intra-threads 8
//	echo '{"text":"hello"}' | nc -U /tmp/piguard.sock
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	piguard "github.com/BackendStack21/go-prompt-injection-detector"
)


// version is stamped at build time via -ldflags "-X main.version=<tag>".
var version = "dev"

// connID is a monotonic connection counter.
var connID atomic.Uint64

const (
	// maxRequestBytes caps a single newline-delimited request, bounding the
	// memory a client can force the server to buffer.
	maxRequestBytes = 1 << 20 // 1 MiB
	// idleTimeout closes a connection that stops sending data, so a stalled
	// client cannot hold resources indefinitely.
	idleTimeout = 30 * time.Second
	// writeTimeout bounds how long a response write may block on a stuck reader.
	writeTimeout = 10 * time.Second
)

// request is an incoming JSON request: a single text, a batch, or a long
// document to scan window-by-window.
type request struct {
	Text  string   `json:"text"`
	Texts []string `json:"texts"`
	Long  string   `json:"long"`
}

// batchResponse is returned for a batch request.
type batchResponse struct {
	Results []*piguard.Detection `json:"results"`
}

// job is a single classification handed to the batcher.
type job struct {
	text string
	resp chan jobResult
}

type jobResult struct {
	det *piguard.Detection
	err error
}

// classifier is the inference dependency of the batcher (satisfied by
// *piguard.Detector); narrowed to an interface so the coalescing logic can be
// tested without loading the model.
type classifier interface {
	DetectBatch(texts []string) ([]*piguard.Detection, error)
	DetectLong(text string) (*piguard.Detection, error)
}

// batcher coalesces incoming jobs into batched inference calls. All inference
// runs on the single batcher goroutine, so the (non-concurrent) Detector is
// only ever touched from one goroutine. Long-document scans run on the same
// goroutine (between batches), keeping that guarantee.
type batcher struct {
	detector classifier
	jobs     chan job
	longJobs chan job
	maxBatch int
	maxWait  time.Duration
}

func newBatcher(d classifier, maxBatch int, maxWait time.Duration) *batcher {
	return &batcher{
		detector: d,
		jobs:     make(chan job, maxBatch*4),
		longJobs: make(chan job, maxBatch),
		maxBatch: maxBatch,
		maxWait:  maxWait,
	}
}

// enqueue submits a text for single-window classification.
func (b *batcher) enqueue(text string) chan jobResult {
	r := make(chan jobResult, 1)
	b.jobs <- job{text: text, resp: r}
	return r
}

// enqueueLong submits a document for full window-by-window scanning.
func (b *batcher) enqueueLong(text string) chan jobResult {
	r := make(chan jobResult, 1)
	b.longJobs <- job{text: text, resp: r}
	return r
}

// run is the single consumer of both job channels. Single-text jobs are
// coalesced into one DetectBatch; long jobs are scanned one at a time.
func (b *batcher) run() {
	for {
		select {
		case first, ok := <-b.jobs:
			if !ok {
				return
			}
			b.handleBatch(first)
		case lj := <-b.longJobs:
			det, err := b.detector.DetectLong(lj.text)
			lj.resp <- jobResult{det: det, err: err}
		}
	}
}

// handleBatch collects up to maxBatch single-text jobs (waiting at most
// maxWait) starting with first, and classifies them together.
func (b *batcher) handleBatch(first job) {
	pending := []job{first}
	timer := time.NewTimer(b.maxWait)
collect:
	for len(pending) < b.maxBatch {
		select {
		case j := <-b.jobs:
			pending = append(pending, j)
		case <-timer.C:
			break collect
		}
	}
	timer.Stop()

	texts := make([]string, len(pending))
	for i, j := range pending {
		texts[i] = j.text
	}

	dets, err := b.detector.DetectBatch(texts)
	for i, j := range pending {
		if err != nil {
			j.resp <- jobResult{err: err}
		} else {
			j.resp <- jobResult{det: dets[i]}
		}
	}


}

func handleConnection(conn net.Conn, b *batcher, id uint64, verbose bool) {
	defer conn.Close()
	if verbose {
		log.Printf("[debug] conn_id=%d connection accepted", id)
	}

	scanner := bufio.NewScanner(conn)
	scanner.Buffer(make([]byte, 0, 64*1024), maxRequestBytes)
	var reqCount uint64

	for {
		// Per-request idle timeout: a client that stops sending data releases
		// the connection instead of holding it open indefinitely.
		if err := conn.SetReadDeadline(time.Now().Add(idleTimeout)); err != nil {
			break
		}
		if !scanner.Scan() {
			break
		}

		trimmed := strings.TrimSpace(scanner.Text())
		if trimmed == "" {
			continue
		}
		reqCount++

		response := classify(trimmed, b)

		if err := conn.SetWriteDeadline(time.Now().Add(writeTimeout)); err != nil {
			break
		}
		if _, werr := fmt.Fprintln(conn, response); werr != nil {
			if verbose {
				log.Printf("[debug] conn_id=%d write error, closing", id)
			}
			break
		}
	}

	// A line exceeding maxRequestBytes (bufio.ErrTooLong) or an idle/read
	// timeout ends the loop; both are expected and logged at debug level.
	if err := scanner.Err(); err != nil && verbose {
		log.Printf("[debug] conn_id=%d read ended: %v", id, err)
	}
	if verbose {
		log.Printf("[debug] conn_id=%d connection closed (requests=%d)", id, reqCount)
	}
}

// classify parses one request line and returns the JSON response line.
func classify(line string, b *batcher) string {
	var req request
	if err := json.Unmarshal([]byte(line), &req); err != nil {
		log.Printf("[warn] invalid JSON request: %v", err)
		return errorJSON(fmt.Sprintf("invalid JSON: %v", err))
	}

	// Batch form: {"texts": [...]}.
	if req.Texts != nil {
		chans := make([]chan jobResult, len(req.Texts))
		for i, t := range req.Texts {
			chans[i] = b.enqueue(t)
		}
		results := make([]*piguard.Detection, len(req.Texts))
		for i, ch := range chans {
			res := <-ch
			if res.err != nil {
				log.Printf("[error] inference failed: %v", res.err)
				return errorJSON(res.err.Error())
			}
			results[i] = res.det
		}
		out, _ := json.Marshal(batchResponse{Results: results})
		return string(out)
	}

	// Long form: {"long": "..."} — scan the whole document window-by-window.
	if req.Long != "" {
		res := <-b.enqueueLong(req.Long)
		if res.err != nil {
			log.Printf("[error] long scan failed: %v", res.err)
			return errorJSON(res.err.Error())
		}
		out, _ := json.Marshal(res.det)
		return string(out)
	}

	// Single form: {"text": "..."}.
	res := <-b.enqueue(req.Text)
	if res.err != nil {
		log.Printf("[error] inference failed text=%q err=%v", truncate(req.Text, 80), res.err)
		return errorJSON(res.err.Error())
	}
	out, _ := json.Marshal(res.det)
	return string(out)
}

func errorJSON(msg string) string {
	b, _ := json.Marshal(map[string]string{"error": msg})
	return string(b)
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n])
	}
	return s
}

// exit is os.Exit, overridable in tests.
var exit = os.Exit

// options holds parsed command-line configuration.
type options struct {
	socket       string
	modelDir     string
	maxBatch     int
	batchWait    time.Duration
	intraThreads int
	maxTokens    int
	verbose      bool
}

// parseFlags parses args into options, returning an error on bad flags.
func parseFlags(args []string) (options, error) {
	fs := flag.NewFlagSet("piguard-server", flag.ContinueOnError)
	var o options
	fs.StringVar(&o.socket, "socket", piguard.SocketPath, "Path to the Unix socket")
	fs.StringVar(&o.modelDir, "model-dir", "", "Path to model directory (default ~/.cache/piguard/onnx)")
	fs.IntVar(&o.maxBatch, "max-batch", 32, "Maximum requests coalesced into one inference")
	fs.DurationVar(&o.batchWait, "batch-wait", 5*time.Millisecond, "Max time to wait filling a batch")
	fs.IntVar(&o.intraThreads, "intra-threads", runtime.NumCPU(), "ONNX intra-op threads per inference")
	fs.IntVar(&o.maxTokens, "max-tokens", piguard.DefaultMaxTokens, "Truncate inputs to this many tokens")
	fs.BoolVar(&o.verbose, "verbose", false, "Log per-connection debug events (default: info+error only)")
	if err := fs.Parse(args); err != nil {
		return options{}, err
	}
	if o.modelDir == "" {
		o.modelDir = piguard.DefaultModelDir()
	}
	return o, nil
}

// buildServer loads the model and starts the batcher goroutine.
func buildServer(o options) (*batcher, *piguard.Detector, error) {
	detector, err := piguard.Load(o.modelDir,
		piguard.WithIntraThreads(o.intraThreads),
		piguard.WithMaxTokens(o.maxTokens),
	)
	if err != nil {
		return nil, nil, fmt.Errorf("load model: %w", err)
	}
	b := newBatcher(detector, o.maxBatch, o.batchWait)
	go b.run()
	return b, detector, nil
}

// listenSocket removes any stale socket file and binds a fresh Unix listener.
// It refuses to start if a live daemon is already listening at path, to
// prevent accidentally stealing another instance's socket.
func listenSocket(path string) (net.Listener, error) {
	if _, err := os.Stat(path); err == nil {
		// Probe the socket: if something answers, a live daemon owns it.
		if c, err := net.DialTimeout("unix", path, 100*time.Millisecond); err == nil {
			c.Close()
			return nil, fmt.Errorf("socket %s is already in use by a running daemon", path)
		}
		if err := os.Remove(path); err != nil {
			return nil, fmt.Errorf("remove stale socket %s: %w", path, err)
		}
	}
	return net.Listen("unix", path)
}

// shutdown closes the listener, removes the socket, and exits.
func shutdown(path string, ln net.Listener) {
	log.Printf("[info] shutting down")
	_ = ln.Close()
	_ = os.Remove(path)
	exit(0)
}

// installSignalHandler cleans up and exits on Ctrl+C / SIGTERM.
func installSignalHandler(path string, ln net.Listener) {
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sig
		shutdown(path, ln)
	}()
}

// serve accepts connections until the listener is closed, handling each
// concurrently. All inference is funneled through the batcher, so the Detector
// is only used by one goroutine.
func serve(ln net.Listener, b *batcher, verbose bool) {
	for {
		conn, err := ln.Accept()
		if err != nil {
			log.Printf("[error] failed to accept connection: %v", err)
			return
		}
		id := connID.Add(1)
		go handleConnection(conn, b, id, verbose)
	}
}

// run wires everything together. When ready is non-nil the bound listener is
// sent on it (for tests) before the blocking accept loop begins.
func run(args []string, ready chan<- net.Listener) error {
	o, err := parseFlags(args)
	if err != nil {
		return err
	}

	loadStart := time.Now()
	b, detector, err := buildServer(o)
	if err != nil {
		return err
	}
	defer detector.Close()

	ln, err := listenSocket(o.socket)
	if err != nil {
		return fmt.Errorf("bind %s: %w", o.socket, err)
	}
	installSignalHandler(o.socket, ln)

	log.Printf("[info] server ready socket=%s model_dir=%s load_ms=%d max_batch=%d batch_wait=%s intra_threads=%d",
		o.socket, o.modelDir, time.Since(loadStart).Milliseconds(), o.maxBatch, o.batchWait.String(), o.intraThreads)

	if ready != nil {
		ready <- ln
	}
	serve(ln, b, o.verbose)
	return nil
}

func main() {
	args := os.Args[1:]
	if len(args) == 1 && (args[0] == "--version" || args[0] == "-version" || args[0] == "version") {
		fmt.Println(version)
		return
	}
	if err := run(args, nil); err != nil {
		log.Println(err)
		exit(1)
	}
}
