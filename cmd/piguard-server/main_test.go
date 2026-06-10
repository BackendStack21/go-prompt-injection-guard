package main

import (
	"bufio"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	piguard "github.com/BackendStack21/go-prompt-injection-detector"
	"github.com/BackendStack21/go-prompt-injection-detector/internal/testutil"
)

var ortAvailable bool

func TestMain(m *testing.M) {
	ortAvailable = testutil.SetupORT()
	os.Exit(m.Run())
}

// newTestBatcher returns a batcher backed by a fake classifier, plus the fake.
func newTestBatcher(t *testing.T) (*batcher, *fakeClassifier) {
	t.Helper()
	fc := &fakeClassifier{}
	b := newBatcher(fc, 8, 5*time.Millisecond)
	go b.run()
	return b, fc
}

// fakeClassifier records the batch sizes it is called with and echoes each
// input back as a Detection.
type fakeClassifier struct {
	mu     sync.Mutex
	calls  int32
	maxSaw int
	fail   bool
}

func (f *fakeClassifier) DetectBatch(texts []string) ([]*piguard.Detection, error) {
	atomic.AddInt32(&f.calls, 1)
	f.mu.Lock()
	if len(texts) > f.maxSaw {
		f.maxSaw = len(texts)
	}
	f.mu.Unlock()

	if f.fail {
		return nil, errFake
	}
	out := make([]*piguard.Detection, len(texts))
	for i, t := range texts {
		out[i] = &piguard.Detection{Text: t, Label: "BENIGN", Score: 1}
	}
	return out, nil
}

func (f *fakeClassifier) DetectLong(text string) (*piguard.Detection, error) {
	if f.fail {
		return nil, errFake
	}
	return &piguard.Detection{Text: text, Label: "INJECTION", Score: 0.99}, nil
}

var errFake = &fakeError{}

type fakeError struct{}

func (e *fakeError) Error() string { return "boom" }

func TestBatcherCoalesces(t *testing.T) {
	fc := &fakeClassifier{}
	// Wide window so concurrently-submitted jobs land in one batch.
	b := newBatcher(fc, 16, 50*time.Millisecond)
	go b.run()

	const n = 10
	var wg sync.WaitGroup
	results := make([]*piguard.Detection, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i] = (<-b.enqueue("text")).det
		}(i)
	}
	wg.Wait()

	for i, r := range results {
		if r == nil || r.Text != "text" {
			t.Fatalf("result %d not delivered: %+v", i, r)
		}
	}
	if fc.maxSaw < 2 {
		t.Errorf("expected at least one coalesced batch >1, max batch seen = %d", fc.maxSaw)
	}
	if got := atomic.LoadInt32(&fc.calls); int(got) >= n {
		t.Errorf("expected fewer DetectBatch calls than requests due to batching, got %d for %d requests", got, n)
	}
}

func TestBatcherSingleResultOrder(t *testing.T) {
	fc := &fakeClassifier{}
	b := newBatcher(fc, 8, 5*time.Millisecond)
	go b.run()

	for _, want := range []string{"a", "b", "c"} {
		res := <-b.enqueue(want)
		if res.err != nil {
			t.Fatalf("unexpected error: %v", res.err)
		}
		if res.det.Text != want {
			t.Errorf("got %q, want %q", res.det.Text, want)
		}
	}
}

func TestBatcherErrorFanOut(t *testing.T) {
	fc := &fakeClassifier{fail: true}
	b := newBatcher(fc, 8, 20*time.Millisecond)
	go b.run()

	var wg sync.WaitGroup
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res := <-b.enqueue("x")
			if res.err == nil {
				t.Errorf("expected error to fan out to job")
			}
		}()
	}
	wg.Wait()
}

func swapExit(f func(int)) func() {
	old := exit
	exit = f
	return func() { exit = old }
}

func TestErrorJSONAndTruncate(t *testing.T) {
	if !strings.Contains(errorJSON("boom"), "error") {
		t.Error("errorJSON missing error field")
	}
	if truncate("hello", 80) != "hello" {
		t.Error("short truncate changed string")
	}
	if got := truncate(strings.Repeat("x", 100), 80); len([]rune(got)) != 80 {
		t.Errorf("truncate len = %d, want 80", len([]rune(got)))
	}
}

func TestClassify(t *testing.T) {
	b, _ := newTestBatcher(t)

	if out := classify(`{"text":"hi"}`, b); !strings.Contains(out, "BENIGN") {
		t.Errorf("single = %q", out)
	}
	if out := classify(`{"texts":["a","b"]}`, b); !strings.Contains(out, `"results"`) {
		t.Errorf("batch = %q", out)
	}
	if out := classify("not json", b); !strings.Contains(out, "invalid JSON") {
		t.Errorf("invalid = %q", out)
	}

	if out := classify(`{"long":"a big document"}`, b); !strings.Contains(out, "INJECTION") {
		t.Errorf("long = %q", out)
	}

	// Error fan-out from the classifier.
	fb := newBatcher(&fakeClassifier{fail: true}, 8, 5*time.Millisecond)
	go fb.run()
	if out := classify(`{"text":"x"}`, fb); !strings.Contains(out, "error") {
		t.Errorf("single error = %q", out)
	}
	if out := classify(`{"texts":["x"]}`, fb); !strings.Contains(out, "error") {
		t.Errorf("batch error = %q", out)
	}
	if out := classify(`{"long":"x"}`, fb); !strings.Contains(out, "error") {
		t.Errorf("long error = %q", out)
	}
}

func TestBatcherShutdown(t *testing.T) {
	b := newBatcher(&fakeClassifier{}, 4, time.Millisecond)
	done := make(chan struct{})
	go func() { b.run(); close(done) }()
	close(b.jobs)
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("run did not return when jobs channel closed")
	}
}

func TestBatcherLongJob(t *testing.T) {
	b, _ := newTestBatcher(t)
	res := <-b.enqueueLong("a long document")
	if res.err != nil {
		t.Fatalf("unexpected error: %v", res.err)
	}
	if res.det.Label != "INJECTION" {
		t.Errorf("got %+v", res.det)
	}
}

func TestHandleConnection(t *testing.T) {
	b, _ := newTestBatcher(t)

	t.Run("single and empty line", func(t *testing.T) {
		c1, c2 := net.Pipe()
		go handleConnection(c1, b, 1, false)
		defer c2.Close()
		// Leading blank line is skipped; then a real request is answered.
		go io.WriteString(c2, "\n"+`{"text":"hi"}`+"\n")
		line, err := bufio.NewReader(c2).ReadString('\n')
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(line, "BENIGN") {
			t.Errorf("response = %q", line)
		}
	})

	t.Run("batch", func(t *testing.T) {
		c1, c2 := net.Pipe()
		go handleConnection(c1, b, 2, false)
		defer c2.Close()
		go io.WriteString(c2, `{"texts":["a","b"]}`+"\n")
		line, err := bufio.NewReader(c2).ReadString('\n')
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(line, `"results"`) {
			t.Errorf("response = %q", line)
		}
	})

	t.Run("read error", func(t *testing.T) {
		c1, c2 := net.Pipe()
		done := make(chan struct{})
		go func() { handleConnection(errConn{c1}, b, 3, false); close(done) }()
		_ = c2
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("handleConnection did not return on read error")
		}
		c2.Close()
	})

	t.Run("write error", func(t *testing.T) {
		c1, c2 := net.Pipe()
		done := make(chan struct{})
		go func() { handleConnection(writeErrConn{c1}, b, 4, false); close(done) }()
		go io.WriteString(c2, `{"text":"hi"}`+"\n")
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("handleConnection did not return on write error")
		}
		c2.Close()
	})
}

// writeErrConn reads normally but fails every Write, exercising the
// response-write error path.
type writeErrConn struct{ net.Conn }

func (writeErrConn) Write([]byte) (int, error) { return 0, errors.New("write boom") }

// errConn forces Read to fail, exercising the scanner-error path.
type errConn struct{ net.Conn }

func (errConn) Read([]byte) (int, error) { return 0, errors.New("read boom") }

// wdErrConn forces SetWriteDeadline to fail while reads still work.
type wdErrConn struct{ net.Conn }

func (wdErrConn) SetWriteDeadline(time.Time) error { return errors.New("deadline boom") }

func TestHandleConnectionWriteDeadlineError(t *testing.T) {
	b, _ := newTestBatcher(t)
	c1, c2 := net.Pipe()
	done := make(chan struct{})
	go func() { handleConnection(wdErrConn{c1}, b, 6, false); close(done) }()
	go io.WriteString(c2, `{"text":"hi"}`+"\n")
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("handleConnection did not return on write-deadline error")
	}
	c2.Close()
}

func TestServe(t *testing.T) {
	b, _ := newTestBatcher(t)
	sock := filepath.Join(t.TempDir(), "s.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	go serve(ln, b, false)

	c, err := net.Dial("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	go io.WriteString(c, `{"text":"hi"}`+"\n")
	line, err := bufio.NewReader(c).ReadString('\n')
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(line, "BENIGN") {
		t.Errorf("response = %q", line)
	}
	c.Close()
	ln.Close() // Accept now errors -> serve returns.
	time.Sleep(20 * time.Millisecond)
}

func TestParseFlags(t *testing.T) {
	o, err := parseFlags(nil)
	if err != nil {
		t.Fatal(err)
	}
	if o.socket != piguard.SocketPath || o.maxBatch != 32 || o.modelDir == "" {
		t.Errorf("defaults wrong: %+v", o)
	}

	o, err = parseFlags([]string{"--socket", "/x.sock", "--max-batch", "4", "--model-dir", "/m", "--batch-wait", "1ms"})
	if err != nil {
		t.Fatal(err)
	}
	if o.socket != "/x.sock" || o.maxBatch != 4 || o.modelDir != "/m" || o.batchWait != time.Millisecond {
		t.Errorf("parsed wrong: %+v", o)
	}

	if _, err := parseFlags([]string{"--nope"}); err == nil {
		t.Error("expected error for bad flag")
	}
}

func TestBuildServer(t *testing.T) {
	t.Run("error", func(t *testing.T) {
		if _, _, err := buildServer(options{modelDir: t.TempDir(), maxBatch: 4, batchWait: time.Millisecond, intraThreads: 1, maxTokens: 8}); err == nil {
			t.Error("expected load error")
		}
	})
	t.Run("success", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		dir := t.TempDir()
		testutil.CopyModelTo(t, dir)
		b, det, err := buildServer(options{modelDir: dir, maxBatch: 4, batchWait: time.Millisecond, intraThreads: 1, maxTokens: 8})
		if err != nil {
			t.Fatal(err)
		}
		defer det.Close()
		if b == nil {
			t.Error("nil batcher")
		}
	})
}

func TestListenSocket(t *testing.T) {
	t.Run("fresh and stale", func(t *testing.T) {
		sock := filepath.Join(t.TempDir(), "s.sock")
		// Pre-create a stale file to exercise the removal branch.
		if err := os.WriteFile(sock, []byte("stale"), 0o644); err != nil {
			t.Fatal(err)
		}
		ln, err := listenSocket(sock)
		if err != nil {
			t.Fatal(err)
		}
		ln.Close()
	})
	t.Run("listen error", func(t *testing.T) {
		if _, err := listenSocket(filepath.Join(t.TempDir(), "no-such-dir", "s.sock")); err == nil {
			t.Error("expected listen error")
		}
	})
	t.Run("stale remove error", func(t *testing.T) {
		// A non-empty directory at the socket path makes os.Remove fail.
		sock := filepath.Join(t.TempDir(), "s.sock")
		if err := os.MkdirAll(filepath.Join(sock, "child"), 0o755); err != nil {
			t.Fatal(err)
		}
		if _, err := listenSocket(sock); err == nil {
			t.Error("expected remove error")
		}
	})
	t.Run("live socket rejected", func(t *testing.T) {
		// A real listening socket at the path should be rejected.
		// Use os.MkdirTemp with a short prefix to stay under macOS's
		// 104-char Unix domain socket path limit.
		dir, err := os.MkdirTemp("", "pg")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { os.RemoveAll(dir) })
		sock := filepath.Join(dir, "s.sock")
		live, err := net.Listen("unix", sock)
		if err != nil {
			t.Fatal(err)
		}
		defer live.Close()
		if _, err := listenSocket(sock); err == nil {
			t.Error("expected error when live daemon is present")
		}
	})
}

func TestMainError(t *testing.T) {
	var code int
	defer swapExit(func(c int) { code = c })()
	oldArgs := os.Args
	os.Args = []string{"piguard-server", "--nope"}
	defer func() { os.Args = oldArgs }()
	main()
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
}

func TestShutdown(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "s.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	var code int
	defer swapExit(func(c int) { code = c })()
	shutdown(sock, ln)
	if code != 0 {
		t.Errorf("exit code = %d, want 0", code)
	}
}

func TestInstallSignalHandler(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "s.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan int, 1)
	defer swapExit(func(c int) { done <- c })()
	installSignalHandler(sock, ln)
	if err := syscall.Kill(syscall.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case c := <-done:
		if c != 0 {
			t.Errorf("exit code = %d", c)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("signal handler did not fire")
	}
}

func TestRun(t *testing.T) {
	t.Run("flag error", func(t *testing.T) {
		if err := run([]string{"--nope"}, nil); err == nil {
			t.Error("expected flag error")
		}
	})
	t.Run("build error", func(t *testing.T) {
		if err := run([]string{"--model-dir", t.TempDir()}, nil); err == nil {
			t.Error("expected build error")
		}
	})
	t.Run("listen error", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		dir := t.TempDir()
		testutil.CopyModelTo(t, dir)
		err := run([]string{
			"--model-dir", dir, "--intra-threads", "1",
			"--socket", filepath.Join(t.TempDir(), "no-such-dir", "s.sock"),
		}, nil)
		if err == nil {
			t.Error("expected listen error")
		}
	})
	t.Run("success", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		dir := t.TempDir()
		testutil.CopyModelTo(t, dir)
		sock := filepath.Join(t.TempDir(), "r.sock")
		ready := make(chan net.Listener, 1)
		errc := make(chan error, 1)
		go func() {
			errc <- run([]string{"--model-dir", dir, "--intra-threads", "1", "--socket", sock}, ready)
		}()
		// Fail fast if run() errors before binding instead of deadlocking.
		var ln net.Listener
		select {
		case ln = <-ready:
		case err := <-errc:
			t.Fatalf("run returned before ready: %v", err)
		case <-time.After(30 * time.Second):
			t.Fatal("timed out waiting for server to bind")
		}

		c, err := net.Dial("unix", sock)
		if err != nil {
			t.Fatal(err)
		}
		go io.WriteString(c, `{"text":"hi"}`+"\n")
		line, err := bufio.NewReader(c).ReadString('\n')
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(line, "BENIGN") && !strings.Contains(line, "INJECTION") {
			t.Errorf("response = %q", line)
		}
		c.Close()
		ln.Close() // serve returns -> run returns nil
		if err := <-errc; err != nil {
			t.Errorf("run returned %v", err)
		}
	})
}
