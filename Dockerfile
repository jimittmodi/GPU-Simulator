# syntax=docker/dockerfile:1.7
# One static multi-call binary, packaged as three images:
#   gpusim         controller, node agent, workload emulator and the fake
#                  toolkit / device-plugin / GFD / MIG-manager / validator operands
#   driver         fake NVIDIA driver container (tag <version>-<os>, as the GPU Operator expects)
#   dcgm-exporter  fake DCGM exporter (the operator relies on the image ENTRYPOINT)
FROM --platform=$BUILDPLATFORM golang:1.26-alpine AS build
ARG TARGETOS TARGETARCH VERSION=dev
WORKDIR /src
COPY go.mod go.sum ./
RUN --mount=type=cache,target=/go/pkg/mod go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN --mount=type=cache,target=/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH \
    go build -trimpath -ldflags "-s -w -X main.version=${VERSION}" -o /out/gpusim ./cmd/gpusim

FROM alpine:3.22 AS gpusim
RUN apk add --no-cache bash coreutils grep util-linux ca-certificates curl jq
COPY --from=build /out/gpusim /usr/bin/gpusim
RUN set -e; for n in nvidia-smi nvidia-driver driver-manager nvidia-toolkit nvidia-ctk-installer \
      nvidia-container-runtime nvidia-container-runtime.cdi nvidia-container-runtime.legacy nvidia-ctk \
      nvidia-cdi-hook nvidia-container-runtime-hook nvidia-validator vectorAdd nvidia-device-plugin \
      config-manager gpu-feature-discovery nvidia-mig-manager dcgm-exporter; do ln -s gpusim /usr/bin/$n; done; \
    mkdir -p /usr/local/nvidia/toolkit /run/nvidia; \
    ln -s /usr/bin/vectorAdd /usr/bin/cuda-sample-vectorAdd
LABEL org.opencontainers.image.title="gpusim" \
      org.opencontainers.image.description="Simulated NVIDIA H100/H200/B200/B300 GPUs for Kubernetes"
# Like NVIDIA's operand images: request all GPUs when run with the nvidia
# runtime class. CDI edits from the device plugin replace this for GPU pods.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
CMD ["gpusim"]

FROM gpusim AS driver
ARG DRIVER_VERSION=595.91.07
ENV GPUSIM_DRIVER_VERSION=${DRIVER_VERSION}
CMD ["nvidia-driver", "init"]

FROM gpusim AS dcgm-exporter
ENTRYPOINT ["/usr/bin/dcgm-exporter"]
