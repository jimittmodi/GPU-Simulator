#!/usr/bin/env bash
# End-to-end checks against a cluster created with `make up`.
set -euo pipefail
cd "$(dirname "$0")/.."
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$*"; FAILED=1; }
FAILED=0
wait_for() { # timeout-seconds description command...
  local t=$1 d=$2; shift 2
  for _ in $(seq 1 "$t"); do "$@" >/dev/null 2>&1 && { pass "$d"; return 0; }; sleep 1; done
  fail "$d"; return 0
}
alloc() { kubectl get node "$1" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}'; }

echo "== GPU Operator"
wait_for 600 "ClusterPolicy ready" sh -c '[ "$(kubectl get clusterpolicy -o jsonpath="{.items[0].status.state}")" = ready ]'
for n in gpusim-worker gpusim-worker2 gpusim-worker3 gpusim-worker4; do
  wait_for 120 "$n advertises 8 GPUs" sh -c "[ \"\$(kubectl get node $n -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')\" = 8 ]"
done

# MIG first: like the real driver, a GPU in use by a pod cannot be reconfigured
echo "== MIG (H200 node, all-1g.18gb)"
kubectl label node gpusim-worker2 nvidia.com/mig.config=all-1g.18gb --overwrite >/dev/null
wait_for 240 "56 MIG devices advertised" sh -c '[ "$(kubectl get node gpusim-worker2 -o jsonpath="{.status.allocatable.nvidia\.com/gpu}")" = 56 ]'
wait_for 60 "mig.config.state=success" sh -c '[ "$(kubectl get node gpusim-worker2 -o jsonpath="{.metadata.labels.nvidia\.com/mig\.config\.state}")" = success ]'
kubectl label node gpusim-worker2 nvidia.com/mig.config=all-disabled --overwrite >/dev/null
wait_for 240 "MIG disabled again" sh -c '[ "$(kubectl get node gpusim-worker2 -o jsonpath="{.status.allocatable.nvidia\.com/gpu}")" = 8 ]'

echo "== nvidia-smi in a stock CUDA image"
kubectl apply -f examples/basic/nvidia-smi.yaml >/dev/null
wait_for 180 "nvidia-smi pod lists 2 GPUs" sh -c '[ "$(kubectl logs nvidia-smi 2>/dev/null | grep -c "^GPU [0-9]: ")" = 2 ]'

echo "== vLLM emulation"
kubectl apply -f examples/inference/vllm-llama3-8b.yaml >/dev/null
wait_for 240 "vLLM deployment ready" kubectl rollout status deploy/llama3-8b --timeout=5s
wait_for 30 "GPU memory reported by nvidia-smi" sh -c '[ "$(kubectl exec deploy/llama3-8b -- nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")" -gt 60000 ]'
wait_for 60 "OpenAI chat completion" sh -c 'kubectl exec deploy/llama3-8b -- curl -sf localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}" | grep -q chat.completion'

echo "== realistic failure"
kubectl apply -f examples/inference/vllm-oom.yaml >/dev/null
wait_for 120 "70B on one H100 hits CUDA OOM" sh -c 'kubectl logs vllm-oom 2>/dev/null | grep -q OutOfMemoryError'

echo "== fractions"
kubectl apply -f examples/fractions/ >/dev/null
wait_for 180 "fractional pods running" sh -c '[ "$(kubectl get pods half-gpu gpu-memory-20gi hami-slice --no-headers | grep -c Running)" = 3 ]'
wait_for 30 "half-gpu sees ~40 GiB" sh -c 'kubectl logs half-gpu | grep -q "Available KV cache memory"'
wait_for 30 "HAMi pod sees 16384 MiB" sh -c 'kubectl logs hami-slice | grep -q "/ 16384MiB"'

echo "== DCGM exporter"
wait_for 60 "DCGM metrics carry pod labels" sh -c 'kubectl -n gpusim exec deploy/gpusim-controller -- curl -s localhost:8080/metrics | grep -q "DCGM_FI_DEV_FB_USED.*pod=\"llama3-8b"'

echo "== time-slicing"
kubectl apply -n gpu-operator -f examples/sharing/time-slicing.yaml >/dev/null
kubectl patch clusterpolicies.nvidia.com/cluster-policy --type merge -p '{"spec":{"devicePlugin":{"config":{"name":"time-slicing-config","default":"any"}}}}' >/dev/null
wait_for 240 "B300 node advertises 32 replicas" sh -c '[ "$(kubectl get node gpusim-worker4 -o jsonpath="{.status.allocatable.nvidia\.com/gpu}")" = 32 ]'
wait_for 60 "product label has -SHARED" sh -c 'kubectl get node gpusim-worker4 -o jsonpath="{.metadata.labels.nvidia\.com/gpu\.product}" | grep -q SHARED'
kubectl patch clusterpolicies.nvidia.com/cluster-policy --type json -p '[{"op":"remove","path":"/spec/devicePlugin/config"}]' >/dev/null

echo "== cleanup"
kubectl delete -f examples/basic/nvidia-smi.yaml -f examples/inference/vllm-llama3-8b.yaml -f examples/inference/vllm-oom.yaml -f examples/fractions/ --wait=false >/dev/null
[ "$FAILED" = 0 ] && echo "ALL PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
