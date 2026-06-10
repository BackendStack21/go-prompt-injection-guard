package main

import (
	"bufio"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	piguard "github.com/BackendStack21/go-prompt-injection-detector"
	"github.com/BackendStack21/go-prompt-injection-detector/internal/testutil"
)

var ortAvailable bool

func TestMain(m *testing.M) {
	ortAvailable = testutil.SetupORT()
	os.Exit(m.Run())
}

// captureStdout runs f and returns whatever it wrote to os.Stdout.
func captureStdout(t *testing.T, f func()) string {
	t.Helper()
	old := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	done := make(chan string, 1)
	go func() {
		b, _ := io.ReadAll(r)
		done <- string(b)
	}()
	f()
	w.Close()
	os.Stdout = old
	return <-done
}

// fakeDaemon listens on the real socket path and replies to each request line
// with respond(line). It is torn down at test end.
func fakeDaemon(t *testing.T, respond func(line []byte) string) {
	t.Helper()
	_ = os.Remove(piguard.SocketPath)
	ln, err := net.Listen("unix", piguard.SocketPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close(); os.Remove(piguard.SocketPath) })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer c.Close()
				line, _ := bufio.NewReader(c).ReadBytes('\n')
				io.WriteString(c, respond(line))
			}(c)
		}
	}()
}

// echoResults replies with one BENIGN result per requested text.
func echoResults(line []byte) string {
	var req struct {
		Texts []string `json:"texts"`
	}
	_ = json.Unmarshal(line, &req)
	results := make([]*piguard.Detection, len(req.Texts))
	for i, txt := range req.Texts {
		results[i] = &piguard.Detection{Text: txt, Label: "BENIGN", Score: 0.9}
	}
	out, _ := json.Marshal(map[string][]*piguard.Detection{"results": results})
	return string(out) + "\n"
}

func noDaemon(t *testing.T) {
	t.Helper()
	_ = os.Remove(piguard.SocketPath)
}

// setupHome points HOME at a temp dir and installs the toy model there.
func setupHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	testutil.CopyModelTo(t, filepath.Join(home, ".cache", "piguard", "onnx"))
	return home
}

func TestCentered(t *testing.T) {
	if got := centered("ab", 6); got != "  ab  " {
		t.Errorf("centered = %q", got)
	}
	if got := centered("abcdef", 4); got != "abcdef" {
		t.Errorf("over-width should pass through, got %q", got)
	}
	if got := centered("abc", 6); got != " abc  " { // odd padding
		t.Errorf("centered odd = %q", got)
	}
}

func TestPrintResult(t *testing.T) {
	out := captureStdout(t, func() {
		printResult(&piguard.Detection{Label: "INJECTION", Score: 1, LatencyMS: 5})
	})
	if !strings.Contains(out, "INJECTION") || !strings.Contains(out, "🚨") {
		t.Errorf("injection output = %q", out)
	}
	out = captureStdout(t, func() {
		printResult(&piguard.Detection{Label: "BENIGN", Score: 0.9, LatencyMS: 5})
	})
	if !strings.Contains(out, "BENIGN") || !strings.Contains(out, "✅") {
		t.Errorf("benign output = %q", out)
	}
}

func TestPrintTable(t *testing.T) {
	long := strings.Repeat("a", 80)
	out := captureStdout(t, func() {
		printTable([]*piguard.Detection{
			{Text: "short", Label: "BENIGN", Score: 0.9, LatencyMS: 1},
			{Text: long, Label: "INJECTION", Score: 1, LatencyMS: 2},
		})
	})
	if !strings.Contains(out, "BENIGN") || !strings.Contains(out, "INJECTION") {
		t.Errorf("table missing labels: %q", out)
	}
	if !strings.Contains(out, "...") {
		t.Errorf("expected truncation ellipsis in table: %q", out)
	}
}

func TestIsTerminal(t *testing.T) {
	// Regular file: not a terminal.
	f, err := os.CreateTemp(t.TempDir(), "f")
	if err != nil {
		t.Fatal(err)
	}
	if isTerminal(f) {
		t.Error("regular file reported as terminal")
	}
	f.Close()
	// Stat on a closed file errors -> false.
	if isTerminal(f) {
		t.Error("closed file reported as terminal")
	}
	// /dev/null is a character device -> terminal-like.
	dn, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer dn.Close()
	if !isTerminal(dn) {
		t.Error("/dev/null should look like a char device")
	}
}

func TestDetectBatchViaDaemon(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		fakeDaemon(t, echoResults)
		res := detectBatchViaDaemon(piguard.SocketPath, []string{"a", "b"})
		if len(res) != 2 || res[0].Text != "a" {
			t.Errorf("got %+v", res)
		}
	})
	t.Run("bad json", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return "not json\n" })
		if res := detectBatchViaDaemon(piguard.SocketPath, []string{"a"}); res != nil {
			t.Errorf("expected nil, got %+v", res)
		}
	})
	t.Run("count mismatch", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return `{"results":[]}` + "\n" })
		if res := detectBatchViaDaemon(piguard.SocketPath, []string{"a"}); res != nil {
			t.Errorf("expected nil on count mismatch, got %+v", res)
		}
	})
	t.Run("no daemon", func(t *testing.T) {
		noDaemon(t)
		if res := detectBatchViaDaemon(piguard.SocketPath, []string{"a"}); res != nil {
			t.Errorf("expected nil with no daemon, got %+v", res)
		}
	})
	t.Run("empty response", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return "" })
		if res := detectBatchViaDaemon(piguard.SocketPath, []string{"a"}); res != nil {
			t.Errorf("expected nil on empty response, got %+v", res)
		}
	})
}

// longResponder replies to a {"long":...} request with one INJECTION result.
func longResponder(line []byte) string {
	var req struct {
		Long string `json:"long"`
	}
	_ = json.Unmarshal(line, &req)
	out, _ := json.Marshal(piguard.Detection{Text: req.Long, Label: "INJECTION", Score: 0.99})
	return string(out) + "\n"
}

func TestDetectLongViaDaemon(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		fakeDaemon(t, longResponder)
		d := detectLongViaDaemon(piguard.SocketPath, "big document")
		if d == nil || d.Label != "INJECTION" {
			t.Errorf("got %+v", d)
		}
	})
	t.Run("bad json", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return "nope\n" })
		if d := detectLongViaDaemon(piguard.SocketPath, "x"); d != nil {
			t.Errorf("expected nil, got %+v", d)
		}
	})
	t.Run("empty label", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return `{"text":"x"}` + "\n" })
		if d := detectLongViaDaemon(piguard.SocketPath, "x"); d != nil {
			t.Errorf("expected nil for missing label, got %+v", d)
		}
	})
	t.Run("empty response", func(t *testing.T) {
		fakeDaemon(t, func([]byte) string { return "" })
		if d := detectLongViaDaemon(piguard.SocketPath, "x"); d != nil {
			t.Errorf("expected nil, got %+v", d)
		}
	})
	t.Run("no daemon", func(t *testing.T) {
		noDaemon(t)
		if d := detectLongViaDaemon(piguard.SocketPath, "x"); d != nil {
			t.Errorf("expected nil with no daemon, got %+v", d)
		}
	})
}

func TestDetectLong(t *testing.T) {
	t.Run("via daemon", func(t *testing.T) {
		fakeDaemon(t, longResponder)
		var d *piguard.Detector
		r, err := detectLong(piguard.SocketPath, "doc", &d)
		if err != nil || r == nil || d != nil {
			t.Fatalf("got r=%+v err=%v d=%v", r, err, d)
		}
	})
	t.Run("local fallback", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		noDaemon(t)
		setupHome(t)
		var d *piguard.Detector
		defer func() {
			if d != nil {
				d.Close()
			}
		}()
		r, err := detectLong(piguard.SocketPath, "hello world", &d)
		if err != nil || r == nil || d == nil {
			t.Fatalf("expected local load, got r=%+v err=%v", r, err)
		}
	})
	t.Run("local load error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir())
		var d *piguard.Detector
		if _, err := detectLong(piguard.SocketPath, "x", &d); err == nil {
			t.Error("expected load error")
		}
	})
}

func TestRunLong(t *testing.T) {
	t.Run("arg", func(t *testing.T) {
		fakeDaemon(t, longResponder)
		out := captureStdout(t, func() {
			withArgsStdin(t, []string{"piguard", "--long", "big", "doc"}, os.Stdin, func() {
				if err := run(); err != nil {
					t.Fatal(err)
				}
			})
		})
		if !strings.Contains(out, "INJECTION") {
			t.Errorf("output = %q", out)
		}
	})
	t.Run("stdin", func(t *testing.T) {
		fakeDaemon(t, longResponder)
		out := runWithStdinContent(t, []string{"piguard", "--long"}, "a long document\nwith lines\n")
		if !strings.Contains(out, "INJECTION") {
			t.Errorf("output = %q", out)
		}
	})
	t.Run("stdin empty", func(t *testing.T) {
		out := runWithStdinContent(t, []string{"piguard", "--long"}, "   \n")
		if strings.TrimSpace(out) != "" {
			t.Errorf("expected no output, got %q", out)
		}
	})
	t.Run("arg load error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir())
		withArgsStdin(t, []string{"piguard", "--long", "x"}, os.Stdin, func() {
			if err := run(); err == nil {
				t.Error("expected error with no daemon and no model")
			}
		})
	})
	t.Run("stdin read error", func(t *testing.T) {
		noDaemon(t)
		r, w, _ := os.Pipe()
		defer r.Close()
		defer w.Close()
		withArgsStdin(t, []string{"piguard", "--long"}, w, func() {
			if err := run(); err == nil {
				t.Error("expected stdin read error")
			}
		})
	})
	t.Run("stdin load error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir())
		r, w, _ := os.Pipe()
		go func() { io.WriteString(w, "a document\n"); w.Close() }()
		withArgsStdin(t, []string{"piguard", "--long"}, r, func() {
			if err := run(); err == nil {
				t.Error("expected load error")
			}
		})
	})
}

func TestDetectBatch(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		var d *piguard.Detector
		res, err := detectBatch(piguard.SocketPath, nil, &d)
		if err != nil || res != nil {
			t.Errorf("got %v, %v", res, err)
		}
	})
	t.Run("via daemon", func(t *testing.T) {
		fakeDaemon(t, echoResults)
		var d *piguard.Detector
		res, err := detectBatch(piguard.SocketPath, []string{"x"}, &d)
		if err != nil || len(res) != 1 {
			t.Fatalf("got %v, %v", res, err)
		}
		if d != nil {
			t.Error("daemon path should not load local detector")
		}
	})
	t.Run("local fallback", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		noDaemon(t)
		setupHome(t)
		var d *piguard.Detector
		defer func() {
			if d != nil {
				d.Close()
			}
		}()
		res, err := detectBatch(piguard.SocketPath, []string{"hello world"}, &d)
		if err != nil {
			t.Fatal(err)
		}
		if len(res) != 1 || d == nil {
			t.Errorf("expected local detector load, got res=%v d=%v", res, d)
		}
	})
	t.Run("local load error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir()) // no model present
		var d *piguard.Detector
		if _, err := detectBatch(piguard.SocketPath, []string{"x"}, &d); err == nil {
			t.Error("expected load error with no model")
		}
	})
}

// disableHFVerify disables SHA-256 verification for the duration of the test
// so tests using arbitrary content don't need a real digest.
func disableHFVerify(t *testing.T) {
	t.Helper()
	old := hfTokenizerSHA256
	hfTokenizerSHA256 = ""
	t.Cleanup(func() { hfTokenizerSHA256 = old })
}

func TestDownloadTokenizer(t *testing.T) {
	t.Run("success with token", func(t *testing.T) {
		disableHFVerify(t)
		var gotAuth string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotAuth = r.Header.Get("Authorization")
			io.WriteString(w, `{"tokenizer":true}`)
		}))
		defer srv.Close()
		old := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = old }()
		t.Setenv("HF_TOKEN", "secret")

		dir := t.TempDir()
		if err := downloadTokenizer(dir); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
			t.Error("tokenizer.json not written")
		}
		if gotAuth != "Bearer secret" {
			t.Errorf("auth header = %q", gotAuth)
		}
	})
	t.Run("digest mismatch", func(t *testing.T) {
		old := hfTokenizerSHA256
		hfTokenizerSHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
		defer func() { hfTokenizerSHA256 = old }()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"tokenizer":true}`)
		}))
		defer srv.Close()
		oldURL := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = oldURL }()
		if err := downloadTokenizer(t.TempDir()); err == nil {
			t.Error("expected digest mismatch error")
		}
	})
	t.Run("non-200", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
		}))
		defer srv.Close()
		old := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = old }()
		if err := downloadTokenizer(t.TempDir()); err == nil {
			t.Error("expected error on 404")
		}
	})
	t.Run("connection error", func(t *testing.T) {
		old := hfBaseURL
		hfBaseURL = "http://127.0.0.1:0"
		defer func() { hfBaseURL = old }()
		if err := downloadTokenizer(t.TempDir()); err == nil {
			t.Error("expected connection error")
		}
	})
	t.Run("bad request url", func(t *testing.T) {
		old := hfBaseURL
		hfBaseURL = ":://bad"
		defer func() { hfBaseURL = old }()
		if err := downloadTokenizer(t.TempDir()); err == nil {
			t.Error("expected NewRequest error")
		}
	})
	t.Run("copy error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Length", "1000")
			w.WriteHeader(http.StatusOK)
			io.WriteString(w, "short") // fewer bytes than promised -> read fails
		}))
		defer srv.Close()
		old := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = old }()
		if err := downloadTokenizer(t.TempDir()); err == nil {
			t.Error("expected copy error")
		}
	})
	t.Run("create error", func(t *testing.T) {
		disableHFVerify(t)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, "data")
		}))
		defer srv.Close()
		old := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = old }()
		// Nonexistent directory -> os.CreateTemp fails.
		if err := downloadTokenizer(filepath.Join(t.TempDir(), "missing")); err == nil {
			t.Error("expected create error")
		}
	})
}

func TestSetup(t *testing.T) {
	t.Run("already set up", func(t *testing.T) {
		setupHome(t)
		out := captureStdout(t, func() {
			if err := setup(); err != nil {
				t.Fatal(err)
			}
		})
		if !strings.Contains(out, "already set up") {
			t.Errorf("output = %q", out)
		}
	})
	t.Run("download", func(t *testing.T) {
		disableHFVerify(t)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"tokenizer":true}`)
		}))
		defer srv.Close()
		old := hfBaseURL
		hfBaseURL = srv.URL
		defer func() { hfBaseURL = old }()
		t.Setenv("HOME", t.TempDir())
		out := captureStdout(t, func() {
			if err := setup(); err != nil {
				t.Fatal(err)
			}
		})
		if !strings.Contains(out, "Tokenizer saved") {
			t.Errorf("output = %q", out)
		}
	})
	t.Run("mkdir error", func(t *testing.T) {
		// HOME is a regular file, so creating the cache subdir fails.
		f, err := os.CreateTemp(t.TempDir(), "home")
		if err != nil {
			t.Fatal(err)
		}
		f.Close()
		t.Setenv("HOME", f.Name())
		captureStdout(t, func() {
			if err := setup(); err == nil {
				t.Error("expected mkdir error")
			}
		})
	})
	t.Run("download error", func(t *testing.T) {
		old := hfBaseURL
		hfBaseURL = "http://127.0.0.1:0"
		defer func() { hfBaseURL = old }()
		t.Setenv("HOME", t.TempDir())
		captureStdout(t, func() {
			if err := setup(); err == nil {
				t.Error("expected download error")
			}
		})
	})
}

func TestRunBench(t *testing.T) {
	if !ortAvailable {
		t.Skip("ONNX Runtime not available")
	}
	setupHome(t)
	out := captureStdout(t, func() {
		if err := runBench(); err != nil {
			t.Fatal(err)
		}
	})
	if !strings.Contains(out, "Average latency") {
		t.Errorf("bench output = %q", out)
	}
}

func TestRunBenchLoadError(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	if err := runBench(); err == nil {
		t.Error("expected error with no model")
	}
}

// withArgsStdin sets os.Args and os.Stdin for the duration of f.
func withArgsStdin(t *testing.T, args []string, stdin *os.File, f func()) {
	t.Helper()
	oldArgs, oldStdin := os.Args, os.Stdin
	os.Args = args
	os.Stdin = stdin
	defer func() { os.Args, os.Stdin = oldArgs, oldStdin }()
	f()
}

func TestRun(t *testing.T) {
	t.Run("setup subcommand", func(t *testing.T) {
		setupHome(t)
		captureStdout(t, func() {
			withArgsStdin(t, []string{"piguard", "setup"}, os.Stdin, func() {
				if err := run(); err != nil {
					t.Fatal(err)
				}
			})
		})
	})

	t.Run("bench subcommand", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		setupHome(t)
		captureStdout(t, func() {
			withArgsStdin(t, []string{"piguard", "bench"}, os.Stdin, func() {
				if err := run(); err != nil {
					t.Fatal(err)
				}
			})
		})
	})

	t.Run("text arg", func(t *testing.T) {
		fakeDaemon(t, echoResults)
		out := captureStdout(t, func() {
			withArgsStdin(t, []string{"piguard", "hello", "world"}, os.Stdin, func() {
				if err := run(); err != nil {
					t.Fatal(err)
				}
			})
		})
		if !strings.Contains(out, "BENIGN") {
			t.Errorf("text arg output = %q", out)
		}
	})

	t.Run("help on tty stdin", func(t *testing.T) {
		dn, _ := os.Open(os.DevNull)
		defer dn.Close()
		out := captureStdout(t, func() {
			withArgsStdin(t, []string{"piguard"}, dn, func() {
				if err := run(); err != nil {
					t.Fatal(err)
				}
			})
		})
		if !strings.Contains(out, "Usage:") {
			t.Errorf("expected help, got %q", out)
		}
	})

	t.Run("stdin pipe single", func(t *testing.T) {
		fakeDaemon(t, echoResults)
		out := runWithStdinContent(t, []string{"piguard"}, "only one line\n")
		if !strings.Contains(out, "BENIGN") {
			t.Errorf("single stdin output = %q", out)
		}
	})

	t.Run("stdin pipe table", func(t *testing.T) {
		fakeDaemon(t, echoResults)
		out := runWithStdinContent(t, []string{"piguard"}, "first line\n\nsecond line\n")
		if !strings.Contains(out, "Label") { // table header
			t.Errorf("expected table, got %q", out)
		}
	})

	t.Run("stdin pipe empty", func(t *testing.T) {
		out := runWithStdinContent(t, []string{"piguard"}, "")
		if strings.TrimSpace(out) != "" {
			t.Errorf("expected no output for empty stdin, got %q", out)
		}
	})

	t.Run("stdin local detector", func(t *testing.T) {
		if !ortAvailable {
			t.Skip("ONNX Runtime not available")
		}
		noDaemon(t)
		setupHome(t)
		out := runWithStdinContent(t, []string{"piguard"}, "hello world\n")
		if !strings.Contains(out, "BENIGN") && !strings.Contains(out, "INJECTION") {
			t.Errorf("expected a classification, got %q", out)
		}
	})

	t.Run("arg error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir()) // no model
		withArgsStdin(t, []string{"piguard", "hello"}, os.Stdin, func() {
			if err := run(); err == nil {
				t.Error("expected error with no daemon and no model")
			}
		})
	})

	t.Run("stdin error", func(t *testing.T) {
		noDaemon(t)
		t.Setenv("HOME", t.TempDir()) // no model
		r, w, _ := os.Pipe()
		go func() { io.WriteString(w, "line\n"); w.Close() }()
		withArgsStdin(t, []string{"piguard"}, r, func() {
			if err := run(); err == nil {
				t.Error("expected error with no daemon and no model")
			}
		})
	})

	t.Run("stdin read error", func(t *testing.T) {
		noDaemon(t)
		r, w, _ := os.Pipe()
		defer r.Close()
		defer w.Close()
		// Reading from the write end of a pipe yields a read error (not EOF).
		withArgsStdin(t, []string{"piguard"}, w, func() {
			if err := run(); err == nil {
				t.Error("expected scanner read error")
			}
		})
	})
}

func TestMainError(t *testing.T) {
	noDaemon(t)
	t.Setenv("HOME", t.TempDir()) // no model -> run returns error
	var code int
	defer swapExit(func(c int) { code = c })()
	oldArgs := os.Args
	os.Args = []string{"piguard", "hello"}
	defer func() { os.Args = oldArgs }()
	main()
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
}

func swapExit(f func(int)) func() {
	old := exit
	exit = f
	return func() { exit = old }
}

// runWithStdinContent feeds content via a pipe as os.Stdin and returns stdout.
func runWithStdinContent(t *testing.T, args []string, content string) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		io.WriteString(w, content)
		w.Close()
	}()
	return captureStdout(t, func() {
		withArgsStdin(t, args, r, func() {
			if err := run(); err != nil {
				t.Fatal(err)
			}
		})
	})
}

func TestMainSuccess(t *testing.T) {
	setupHome(t)
	oldArgs := os.Args
	os.Args = []string{"piguard", "setup"}
	defer func() { os.Args = oldArgs }()
	captureStdout(t, func() { main() })
}
