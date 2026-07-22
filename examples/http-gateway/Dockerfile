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

FROM gcr.io/distroless/static-debian12@sha256:a9fcaedd4c9b59e12dd65d954f0b5044f19b0647a8a3712e77205df9e7b102cd
COPY --from=build /gateway /gateway
# Match the daemon's uid (10001) so this can connect to its Unix socket, which
# is created owner-only-writable.
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/gateway"]
