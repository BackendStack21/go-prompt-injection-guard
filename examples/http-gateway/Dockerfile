# syntax=docker/dockerfile:1
# Build context is the repository root:
#   docker build -f examples/http-gateway/Dockerfile -t piguard-gateway .

FROM golang:1.24-bookworm@sha256:1a6d4452c65dea36aac2e2d606b01b4a029ec90cc1ae53890540ce6173ea77ac AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
# Pure-stdlib program: no cgo, so it builds to a static binary.
RUN CGO_ENABLED=0 go build -trimpath -o /gateway ./examples/http-gateway

FROM gcr.io/distroless/static-debian12@sha256:9c346e4be81b5ca7ff31a0d89eaeade58b0f95cfd3baed1f36083ddb47ca3160
COPY --from=build /gateway /gateway
# Match the daemon's uid (10001) so this can connect to its Unix socket, which
# is created owner-only-writable.
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/gateway"]
