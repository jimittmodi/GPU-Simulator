# MIG

The GPU Operator's MIG manager (gpusim's fake) reacts to the `nvidia.com/mig.config`
node label, using the operator's own `default-mig-parted-config` ConfigMap.

## single strategy (default)

```bash
kubectl label node gpusim-worker nvidia.com/mig.config=all-1g.10gb --overwrite
kubectl get node gpusim-worker -L nvidia.com/mig.config.state -w     # pending -> success
kubectl get node gpusim-worker -o jsonpath='{.status.allocatable}'     # nvidia.com/gpu: 56
kubectl apply -f mig/pod-single.yaml
```

Profiles per GPU: H100 `1g.10gb … 7g.80gb`, H200 `1g.18gb … 7g.141gb`,
B200 `1g.23gb … 7g.180gb`, B300 `1g.34gb … 7g.269gb` (`all-1g.*`, `all-3g.*`, … configs).

## mixed strategy

```bash
kubectl patch clusterpolicies.nvidia.com/cluster-policy --type merge -p '{"spec":{"mig":{"strategy":"mixed"}}}'
kubectl label node gpusim-worker2 nvidia.com/mig.config=all-balanced --overwrite
kubectl apply -f mig/pod-mixed.yaml          # requests nvidia.com/mig-1g.18gb
```

Disable again with `nvidia.com/mig.config=all-disabled`. Invalid layouts set
`mig.config.state=failed`, like the real mig-parted.
