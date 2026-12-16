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

# libnvidia-ml.so: gpusim's NVML, so NVIDIA's real operand images (device plugin,
# GFD, ...) work on simulated GPUs. Built against glibc 2.28 (loads in Debian 12,
# Ubuntu and UBI images) for the target architecture.
FROM --platform=$TARGETPLATFORM almalinux:8 AS nvml
RUN dnf install -y -q gcc && dnf clean all
WORKDIR /src
COPY nvml ./
RUN mkdir -p /out && gcc -std=gnu11 -O2 -fPIC -shared -Wall -Wextra -Wno-unused-parameter -DNVML_NO_UNVERSIONED_FUNC_DEFS \
      -Iinclude -Wl,-soname,libnvidia-ml.so.1 -o /out/libnvidia-ml.so gpusim_nvml.c stubs_gen.c -ldl -lpthread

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
ARG TARGETARCH
ENV GPUSIM_DRIVER_VERSION=${DRIVER_VERSION}
# NVML in the driver root, where NVIDIA's operands and CDI tooling look for it
COPY --from=nvml /out/libnvidia-ml.so /tmp/libnvidia-ml.so
RUN set -e; case "$TARGETARCH" in arm64) t=aarch64-linux-gnu;; *) t=x86_64-linux-gnu;; esac; \
    mkdir -p /usr/lib/$t; mv /tmp/libnvidia-ml.so /usr/lib/$t/libnvidia-ml.so.${DRIVER_VERSION}; \
    ln -s libnvidia-ml.so.${DRIVER_VERSION} /usr/lib/$t/libnvidia-ml.so.1; \
    ln -s libnvidia-ml.so.1 /usr/lib/$t/libnvidia-ml.so
CMD ["nvidia-driver", "init"]

FROM gpusim AS dcgm-exporter
ENTRYPOINT ["/usr/bin/dcgm-exporter"]
