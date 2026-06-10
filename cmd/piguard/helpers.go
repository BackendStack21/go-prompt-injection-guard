package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	piguard "github.com/BackendStack21/go-prompt-injection-detector"
)

// tokenizerCommit is the HuggingFace commit SHA the tokenizer.json is fetched
// from. Pinning the commit prevents silent drift if the model repo is updated.
const tokenizerCommit = "dd78b24e330193a22d2293ac66922dd4f982f563"

// tokenizerSHA256 is the expected SHA-256 of the downloaded tokenizer.json.
// The build fails if the digest doesn't match, catching any tampering or
// accidental content change at the pinned revision.
const tokenizerSHA256 = "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964"

// isTerminal reports whether f is attached to a character device (a TTY),
// matching the Rust CLI's atty check on stdin.
func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return info.Mode()&os.ModeCharDevice != 0
}

// hfBaseURL is the HuggingFace host; overridable in tests.
var hfBaseURL = "https://huggingface.co"

// hfCommit is the model commit to resolve; overridable in tests.
var hfCommit = tokenizerCommit

// hfTokenizerSHA256 is the expected digest; overridable in tests (set to ""
// to skip verification).
var hfTokenizerSHA256 = tokenizerSHA256

// downloadTokenizer fetches tokenizer.json for the PIGuard model from
// HuggingFace into modelDir, pinned to tokenizerCommit and verified against
// tokenizerSHA256.
func downloadTokenizer(modelDir string) error {
	url := fmt.Sprintf("%s/%s/resolve/%s/tokenizer.json", hfBaseURL, piguard.ModelID, hfCommit)

	client := &http.Client{Timeout: 5 * time.Minute}
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	if token := os.Getenv("HF_TOKEN"); token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}

	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unexpected status %s for %s", resp.Status, url)
	}

	dest := filepath.Join(modelDir, "tokenizer.json")
	tmp, err := os.CreateTemp(modelDir, "tokenizer.*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer func() {
		tmp.Close()
		os.Remove(tmpName) // no-op once rename succeeds
	}()

	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(tmp, h), resp.Body); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}

	if hfTokenizerSHA256 != "" {
		if got := hex.EncodeToString(h.Sum(nil)); got != hfTokenizerSHA256 {
			return fmt.Errorf("tokenizer.json digest mismatch: expected %s, got %s", hfTokenizerSHA256, got)
		}
	}

	return os.Rename(tmpName, dest)
}
