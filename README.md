# gpusim: simulated NVIDIA H100 / H200 / B200 / B300 GPUs for Kubernetes

gpusim makes ordinary Kubernetes nodes (kind, k3d, any VM) look like
NVIDIA GPU nodes. You install **NVIDIA's real GPU Operator** on top, and it
deploys, validates and manages the simulated GPUs exactly as it would real
ones. The idea is the same as Run:ai's *fake-gpu-operator*, but gpusim runs
*underneath* the genuine operator instead of replacing it.

- **GPU Operator flow.** NFD discovers an NVIDIA PCI device. The operator then rolls out the
  driver, container toolkit, validators, device plugin, GFD, MIG manager and
  DCGM exporter. ClusterPolicy reaches `ready`, and nodes get the usual
  `nvidia.com/*` labels and `nvidia.com/gpu` capacity.
- **GPU tools.** `nvidia-smi` is injected into every GPU container by the (fake)
  NVIDIA runtime, even into stock images such as `nvcr.io/nvidia/cuda`. It shows only the
  devices the container was allocated, and real memory, utilisation, power,
  temperature and processes. DCGM exporter metrics are labelled per pod.
- **Inference servers and training jobs.** Pods running vLLM, SGLang, TGI, NIM,
  Triton/TensorRT-LLM, KServe, Ollama, PyTorch/torchrun/DeepSpeed, gpu-burn or
  CUDA samples are transparently swapped for an emulator. The emulator *plans* memory the
  way the engine would (weights, KV cache, activations, optimizer state), prints
  realistic logs, fails realistically (CUDA OOM, TP > GPUs, NVFP4 on Hopper…),
  serves the engine's HTTP API and reports simulated GPU usage. No model runs.
- **MIG** (single and mixed strategy) via the operator's `nvidia.com/mig.config` label
  and its own `default-mig-parted-config`, with the real profiles of each GPU.
- **Time-slicing and MPS** via the documented device-plugin ConfigMap.
- **Fractional GPUs** in both styles: Run:ai (`gpu-fraction`, `gpu-memory`
  annotations) and HAMi (`nvidia.com/gpumem`, `nvidia.com/gpumem-percentage`,
  `nvidia.com/gpucores`).

| GPU  | Memory      | TDP    | SMs | CC   | MIG profiles                 | Min. driver |
|------|-------------|--------|-----|------|------------------------------|-------------|
| H100 | 80 GB HBM3  | 700 W  | 132 | 9.0  | 1g.10gb … 7g.80gb            | 525         |
| H200 | 141 GB HBM3e| 700 W  | 132 | 9.0  | 1g.18gb … 7g.141gb           | 550         |
| B200 | 180 GB HBM3e| 1000 W | 148 | 10.0 | 1g.23gb … 7g.180gb           | 570         |
| B300 | 270 GB HBM3e| 1100 W | 160 | 10.3 | 1g.34gb … 7g.269gb           | 580         |

## Quick start (kind)

Needs Docker (with buildx), kind, kubectl and helm. Go is not needed: everything builds in Docker.
`make up` checks these first and, on macOS, installs or repairs what is missing with Homebrew
and colima (`make doctor` only checks; `make deps` only fixes; `SKIP_DEPS=1` skips the step).
It also catches the usual problems: a terminal that macOS blocks from the project folder,
a leftover Docker Desktop credential helper, a missing buildx plugin, too little CPU or memory,
and inotify limits too low for a multi-node kind cluster. Size colima with
`make up COLIMA_CPU=6 COLIMA_MEMORY=16`.

```bash
make up          # prerequisites + kind cluster (4 GPU nodes: H100, H200, B200, B300) + images + gpusim + GPU Operator
kubectl get clusterpolicy                      # STATUS: ready
kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.count
kubectl -n gpusim port-forward svc/gpusim-controller 8080   # dashboard: http://localhost:8080
```

`make up` runs these steps, which you can also run one at a time:

```bash
make deps         # check prerequisites, install/repair what is missing
make cluster      # kind create cluster --config hack/kind-config.yaml
make kind-load    # build images (gpusim, driver:<ver>-<os>, dcgm-exporter) and load them
make install      # helm install gpusim + nvidia/gpu-operator -f deploy/gpu-operator-values.yaml
```

### Any other cluster

1. Build and push the images: `make push REGISTRY=registry.example.com/gpusim`. The default
   `docker.io/gpusim` is a placeholder namespace, so build the images yourself.
2. Install the chart: `helm install gpusim charts/gpusim -n gpusim --create-namespace --set image.repository=registry.example.com/gpusim/gpusim`.
3. Mark nodes as GPU nodes:
   `kubectl label node <n> gpusim.io/gpu-type=B200 gpusim.io/gpu-count=8`.
4. Install the GPU Operator with `deploy/gpu-operator-values.yaml`, pointing every
   `*.repository` at your registry (see `make install`).

The driver image tag must match the node OS the way the operator computes it
(`<version>-<os>`, for example `595.91.07-ubuntu24.04`). `make images` tags several OSes
and driver versions. Selecting a driver older than the GPU's minimum makes the
driver pod fail the way the real one does.

## Try it

| Example | What you see |
|---|---|
| `examples/basic/nvidia-smi.yaml` | Stock CUDA image with 2 GPUs: `nvidia-smi`, `-L`, `topo -m` |
| `examples/basic/cuda-vectoradd.yaml` | The cuda-sample image prints `Test PASSED` |
| `examples/basic/gpu-burn.yaml` | 8×B200 at 100%, ~1000 W, 75 °C+ in nvidia-smi and DCGM |
| `examples/inference/vllm-llama3-8b.yaml` | vLLM logs, KV-cache sizing, an OpenAI API on :8000, ~72 GB used |
| `examples/inference/vllm-llama3-70b-tp4.yaml` | Tensor parallel across 4 H100s |
| `examples/inference/vllm-oom.yaml` | 70B on one H100 → `torch.OutOfMemoryError`, CrashLoopBackOff |
| `examples/inference/sglang-deepseek-r1.yaml` | DeepSeek-R1 FP8 on 8×H200 (fails on 8×H100) |
| `examples/inference/{tgi,nim,triton,ollama,kserve}*.yaml` | Other engines and their APIs |
| `examples/inference/loadgen.yaml` | Traffic → utilisation, KV-cache and `vllm:*` metrics rise |
| `examples/training/torchrun-fsdp.yaml` | FSDP on 8 GPUs: loss curve, checkpoints, job completes |
| `examples/training/lora-oom.yaml` | Full fine-tune OOM on 80 GB (fits on B200/B300) |
| `examples/training/pytorchjob-multinode.yaml` | Kubeflow PyTorchJob, ZeRO-3, 2 nodes |
| `examples/mig/` | MIG single/mixed, reconfiguration, in-use failure |
| `examples/sharing/` | Time-slicing (`-SHARED` products, replicas) |
| `examples/fractions/` | `gpu-fraction: 0.5`, `gpu-memory`, HAMi `gpumem`/`gpucores` |

```bash
kubectl apply -f examples/inference/vllm-llama3-8b.yaml
kubectl logs -f deploy/llama3-8b
kubectl port-forward svc/llama3-8b 8000 &
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"hi"}]}'
kubectl exec deploy/llama3-8b -- nvidia-smi
```

### Controlling the simulation

| Pod annotation | Effect |
|---|---|
| `gpusim.io/simulate: "true"` / `"false"` | Force or skip emulation of the container image |
| `gpusim.io/model: Qwen/Qwen2.5-32B` | Model when it is not in the args (Triton, Ollama, NIM env…) |
| `gpusim.io/engine: vllm` | Engine when the image is not recognised |
| `gpusim.io/synthetic-rps: auto` / `"12"` | Background traffic for inference servers |
| `gpusim.io/duration: "300"` | Wall-clock length of a simulated training run |
| `gpusim.io/memory: 20Gi` or `"60%"`, `gpusim.io/utilization: "70"` | Usage for any other GPU pod |

| `gpusim.io/workload-image: keep` / `replace` | Run the emulator inside the original image, or in the small gpusim image |

Chart values (`charts/gpusim/values.yaml`) set cluster-wide defaults: `webhook.simulateWorkloads`
(`known` / `annotated` / `off`), `webhook.workloadImage` (`replace` / `keep`),
`controller.timeScale`, `controller.syntheticRPS`, `controller.maxTrainSeconds`.

### Original inference images (`workloadImage: keep`)

By default an emulated workload runs in the small gpusim image, so nothing large is
pulled. With `keep`, the pod keeps its real image (`vllm/vllm-openai`, `nvcr.io/nim/...`,
`ollama/ollama`, ...). An init container copies the static gpusim binary into an
`emptyDir`, and the container's command becomes `/gpusim/gpusim workload`. The pod is
then scheduled, pulled and started like the real thing, with the image's OS, user and
env, while gpusim serves the API and reports GPU usage.

```bash
helm upgrade gpusim charts/gpusim -n gpusim --reuse-values --set webhook.workloadImage=keep
```

Expect real pull sizes (vLLM is about 10 GB) and real registry rules: NIM images need an
NGC API key as an image pull secret (`nvcr.io`, user `$oauthtoken`).

## NVIDIA operand images

`make install` runs NVIDIA's own **device plugin and GPU Feature Discovery**
(`nvcr.io/nvidia/k8s-device-plugin:v0.20.2`) on top of the simulated GPUs. The other
operands use gpusim images. `OPERANDS=sim make install` switches back to all-gpusim
operands, and `REAL_OPERANDS="devicePlugin"` picks individual ones (values in `deploy/real/`).

What makes NVIDIA's binaries work without a GPU:

- **`libnvidia-ml.so`** ([nvml/](nvml/)): a C implementation of the NVML API (436
  symbols, 111 implemented) that reads the GPUs, MIG layout and XID events the node agent
  publishes in `/run/nvidia/gpusim/nvml.state`. It is installed in the driver root at
  `/usr/lib/<arch>-linux-gnu/libnvidia-ml.so.<driver version>`, like a real driver.
- **A realistic driver root**: `nvidia-smi`, the library and `/dev/nvidia*`,
  `/dev/nvidia-caps/*` nodes, so the device plugin generates complete CDI specs for each
  GPU and MIG device.
- **`nvidia-cdi-hook`** (gpusim's): those CDI specs call it as an OCI hook. It creates the
  `libnvidia-ml.so.1` links, as the real hook does, and adds the simulator state.
- **Simulated sysfs/procfs** for operand pods: PCI devices (`/sys/bus/pci/devices/*`),
  DMI board name and `/proc/driver/nvidia-caps/mig-minors`, which GFD and the device
  plugin read for `gpu.mode`, `gpu.machine` and MIG devices.

Unimplemented NVML calls return `NVML_ERROR_NOT_SUPPORTED` and are logged once as
`gpusim-nvml: <function> is not simulated`. Set `GPUSIM_NVML_DEBUG=1` for a trace.
Rebuild the library alone with `make nvml` (output in `.build/`).

Still simulated: the driver (it can't load a kernel module), the container toolkit (its
OCI hook carries the simulation into containers), the MIG manager, the validators (the
CUDA check runs a kernel) and the DCGM exporter.

## How it works

```
               ┌──────────────────────── real NVIDIA GPU Operator ───────────────────────┐
               │ NFD · ClusterPolicy · operator reconciler · RuntimeClass nvidia          │
               └───────┬──────────────────────────────────────────────────────────────────┘
                       │ deploys operand DaemonSets (device plugin + GFD: NVIDIA's images
                       │ on gpusim's libnvidia-ml.so; the rest: gpusim images):
 node ─────────────────▼──────────────────────────────────────────────────────────────────
  gpusim-agent        fabricates GPUs (/run/nvidia/gpusim), /dev/nvidia*, labels pci-10de
  driver              fake kernel module (/sys/module/nvidia), driver root at /run/nvidia/driver
  container-toolkit   installs nvidia runtime into containerd → injects nvidia-smi + state
  device-plugin       kubelet device plugin + CDI specs; time-slicing, MPS, MIG strategies
  gfd / mig-manager   nvidia.com/* labels; MIG via nvidia.com/mig.config (mig-parted config)
  dcgm-exporter       DCGM_FI_* metrics from the controller
  validators          driver/toolkit/cuda/plugin validations (the real operator gates on these)
 ──────────────────────────────────────────────────────────────────────────────────────────
  gpusim-controller   collects allocations (kubelet pod-resources) + workload reports,
                      computes per-GPU memory/util/power/temp/clocks, serves nvidia-smi,
                      DCGM and the dashboard; mutating webhook for fractions and emulation;
                      fractional-GPU allocator (reservation pods + scheduling gates)
```

The binary is a single static Go program (`cmd/gpusim`). It acts as `nvidia-smi`,
`nvidia-driver`, `nvidia-device-plugin` and so on, depending on the name it is run under.

## Limitations

- Nothing executes on a GPU: completions are placeholder text, and losses follow a curve.
- Memory sizes, throughput and failure modes come from analytic models of each
  engine. They are close enough to make capacity and scheduling decisions realistic, but they are not
  benchmarks.
- Fractions are not isolated. The memory limit is reflected in `nvidia-smi` and in the
  emulator's planning, not enforced.
- Tested with GPU Operator v26.7.3 on kind (Kubernetes 1.35, containerd 2.2).
  The toolkit fake edits containerd's config and reloads it, like the real toolkit,
  so it needs the same host access.
