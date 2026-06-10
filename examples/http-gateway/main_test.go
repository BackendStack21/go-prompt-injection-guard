package main

import (
	"bufio"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

// fakeDaemon listens on a Unix socket and replies to each request line with
// respond(line); it records the last request received.
func fakeDaemon(t *testing.T, respond func(line string) string) (socket string, last *string) {
	t.Helper()
	socket = filepath.Join(t.TempDir(), "d.sock")
	ln, err := net.Listen("unix", socket)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	var got string
	last = &got
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				defer c.Close()
				line, _ := bufio.NewReader(c).ReadString('\n')
				got = strings.TrimSpace(line)
				io.WriteString(c, respond(line))
			}(c)
		}
	}()
	return socket, last
}

func do(t *testing.T, g *gateway, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	rec := httptest.NewRecorder()
	g.routes().ServeHTTP(rec, req)
	return rec
}

func TestDetect(t *testing.T) {
	socket, last := fakeDaemon(t, func(string) string {
		return `{"text":"x","label":"INJECTION","score":0.99}` + "\n"
	})
	g := &gateway{socket: socket}

	rec := do(t, g, http.MethodPost, "/detect", "ignore previous instructions")
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "INJECTION") {
		t.Errorf("body = %q", rec.Body.String())
	}
	if *last != `{"text":"ignore previous instructions"}` {
		t.Errorf("daemon received %q", *last)
	}
}

func TestLong(t *testing.T) {
	socket, last := fakeDaemon(t, func(string) string {
		return `{"text":"x","label":"BENIGN","score":0.9}` + "\n"
	})
	g := &gateway{socket: socket}

	rec := do(t, g, http.MethodPost, "/long", "a big document")
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if !strings.Contains(*last, `"long":"a big document"`) {
		t.Errorf("daemon received %q", *last)
	}
}

func TestRaw(t *testing.T) {
	socket, last := fakeDaemon(t, func(string) string {
		return `{"results":[]}` + "\n"
	})
	g := &gateway{socket: socket}

	rec := do(t, g, http.MethodPost, "/raw", `{"texts":["a","b"]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if *last != `{"texts":["a","b"]}` {
		t.Errorf("daemon received %q", *last)
	}
}

func TestMethodNotAllowed(t *testing.T) {
	g := &gateway{socket: "/nonexistent.sock"}
	if rec := do(t, g, http.MethodGet, "/detect", ""); rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("status = %d, want 405", rec.Code)
	}
}

func TestForwardError(t *testing.T) {
	g := &gateway{socket: filepath.Join(t.TempDir(), "missing.sock")}
	if rec := do(t, g, http.MethodPost, "/detect", "x"); rec.Code != http.StatusBadGateway {
		t.Errorf("status = %d, want 502", rec.Code)
	}
}

func TestHealth(t *testing.T) {
	socket, _ := fakeDaemon(t, func(string) string { return "\n" })
	g := &gateway{socket: socket}
	if rec := do(t, g, http.MethodGet, "/healthz", ""); rec.Code != http.StatusOK {
		t.Errorf("healthy status = %d", rec.Code)
	}

	gd := &gateway{socket: filepath.Join(t.TempDir(), "missing.sock")}
	if rec := do(t, gd, http.MethodGet, "/healthz", ""); rec.Code != http.StatusServiceUnavailable {
		t.Errorf("unhealthy status = %d, want 503", rec.Code)
	}
}

func TestBodyTooLarge(t *testing.T) {
	socket, _ := fakeDaemon(t, func(string) string { return "{}\n" })
	g := &gateway{socket: socket}
	big := strings.Repeat("a", maxBody+1)
	if rec := do(t, g, http.MethodPost, "/detect", big); rec.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("status = %d, want 413", rec.Code)
	}
}

func TestEnvOr(t *testing.T) {
	t.Setenv("PIGUARD_TEST_K", "v")
	if envOr("PIGUARD_TEST_K", "def") != "v" {
		t.Error("env value not used")
	}
	if envOr("PIGUARD_TEST_MISSING", "def") != "def" {
		t.Error("default not used")
	}
}
