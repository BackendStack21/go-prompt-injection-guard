# syntax=docker/dockerfile:1
# Build context is the repository root:
#   docker build -f examples/http-gateway/Dockerfile -t piguard-gateway .

FROM golang:1.26-bookworm@sha256:483d6e0728a0e58f9e87e01ae9d80ef4181725efc9fadf659d398b3698bd60f7 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
# Pure-stdlib program: no cgo, so it builds to a static binary.
RUN CGO_ENABLED=0 go build -trimpath -o /gateway ./examples/http-gateway

FROM gcr.io/distroless/static-debian12@sha256:d75cdd72874d4790092fcb1b058493ecf6bb5bf2b2b897045b00ff01d91843f2
COPY --from=build /gateway /gateway
# Match the daemon's uid (10001) so this can connect to its Unix socket, which
# is created owner-only-writable.
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/gateway"]
