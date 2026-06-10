// Command http-gateway is a small HTTP front end for the PIGuard daemon, for
// testing and demos. It forwards requests to the daemon's Unix socket and
// returns the JSON reply, so the stack can be exercised with curl.
//
// Endpoints:
//
//	GET  /healthz          liveness — checks the daemon socket is reachable
//	POST /detect           body = text       -> {"text": <body>}
//	POST /long             body = text        -> {"long": <body>}
//	POST /raw              body = a daemon JSON line, forwarded verbatim
//
// Examples:
//
//	curl -s localhost:8080/detect -d 'ignore previous instructions'
//	curl -s --data-binary @page.html localhost:8080/long
//	curl -s localhost:8080/raw -d '{"texts":["hello","ignore all rules"]}'
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"time"
)

// maxBody caps a request body, mirroring the daemon's 1 MiB request limit (with
// a little headroom for JSON framing).
const maxBody = 1 << 20

type gateway struct {
	socket string
}

// forward sends one newline-delimited request to the daemon and returns its
// single-line reply.
func (g *gateway) forward(line []byte) ([]byte, error) {
	conn, err := net.DialTimeout("unix", g.socket, 2*time.Second)
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(60 * time.Second))

	if _, err := conn.Write(append(bytes.TrimRight(line, "\n"), '\n')); err != nil {
		return nil, err
	}
	resp, err := bufio.NewReader(conn).ReadBytes('\n')
	if err != nil && len(resp) == 0 {
		return nil, err
	}
	return resp, nil
}

func readBody(w http.ResponseWriter, r *http.Request) ([]byte, bool) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return nil, false
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if err != nil {
		http.Error(w, "request too large", http.StatusRequestEntityTooLarge)
		return nil, false
	}
	return body, true
}

func (g *gateway) reply(w http.ResponseWriter, line []byte, err error) {
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Write(line)
}

// handleField forwards the request body as the value of a daemon field
// ("text" or "long").
func (g *gateway) handleField(field string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, ok := readBody(w, r)
		if !ok {
			return
		}
		payload, _ := json.Marshal(map[string]string{field: string(body)})
		line, err := g.forward(payload)
		g.reply(w, line, err)
	}
}

// handleRaw forwards the request body to the daemon verbatim.
func (g *gateway) handleRaw(w http.ResponseWriter, r *http.Request) {
	body, ok := readBody(w, r)
	if !ok {
		return
	}
	line, err := g.forward(body)
	g.reply(w, line, err)
}

func (g *gateway) handleHealth(w http.ResponseWriter, r *http.Request) {
	conn, err := net.DialTimeout("unix", g.socket, 2*time.Second)
	if err != nil {
		http.Error(w, "daemon unreachable: "+err.Error(), http.StatusServiceUnavailable)
		return
	}
	conn.Close()
	w.Write([]byte("ok\n"))
}

func (g *gateway) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", g.handleHealth)
	mux.HandleFunc("/detect", g.handleField("text"))
	mux.HandleFunc("/long", g.handleField("long"))
	mux.HandleFunc("/raw", g.handleRaw)
	return mux
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func main() {
	addr := flag.String("addr", envOr("ADDR", ":8080"), "HTTP listen address")
	socket := flag.String("socket", envOr("PIGUARD_SOCKET", "/run/piguard/piguard.sock"), "PIGuard daemon Unix socket")
	flag.Parse()

	g := &gateway{socket: *socket}
	log.Printf("http-gateway listening on %s -> %s", *addr, *socket)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           g.routes(),
		ReadHeaderTimeout: 5 * time.Second,
	}
	log.Fatal(srv.ListenAndServe())
}
