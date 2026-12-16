package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"

	"gpusim/internal/kube"
)

// Annotations used by the fractional GPU allocator.
const (
	gateName           = "gpusim.io/gpu-fraction"
	annRequest         = "gpusim.io/fraction-request"
	annGPUUUIDs        = "gpusim.io/gpu-uuids"
	annFractionApplied = "gpusim.io/gpu-fraction-applied"
	annMemoryMiB       = "gpusim.io/gpu-memory-mib"
	annCores           = "gpusim.io/gpu-cores"
	annReservation     = "gpusim.io/reservation"
	annContainer       = "gpusim.io/fraction-container"
	reservationApp     = "gpusim-reservation"
)

func everything() labels.Selector { return labels.Everything() }

// FractionRequest is what a pod asked for (Run:ai annotations or HAMi resources).
type FractionRequest struct {
	Fraction  float64 `json:"fraction,omitempty"`
	MemoryMiB int     `json:"memoryMiB,omitempty"`
	MemPct    int     `json:"memoryPercent,omitempty"`
	CoresPct  int     `json:"coresPct,omitempty"`
	Container string  `json:"container"`
	Source    string  `json:"source"`
}

func fractionContainer(p *corev1.Pod) string {
	if c := p.Annotations[annContainer]; c != "" {
		return c
	}
	if len(p.Spec.Containers) > 0 {
		return p.Spec.Containers[0].Name
	}
	return ""
}

type reservation struct {
	pod    string
	node   string
	uuid   string
	memMiB int
	used   float64
	since  time.Time
}

type fractionAllocator struct {
	c       *Controller
	pending map[string]*reservation // reservation pods created but not yet in the informer cache
}

func newFractionAllocator(c *Controller) *fractionAllocator {
	return &fractionAllocator{c: c, pending: map[string]*reservation{}}
}

func (f *fractionAllocator) loop() {
	for {
		if err := f.reconcile(); err != nil {
			log.Printf("fraction allocator: %v", err)
		}
		time.Sleep(2 * time.Second)
	}
}

// reservations rebuilds reservation state from reservation pods + agent reports.
func (f *fractionAllocator) reservations() map[string]*reservation {
	c := f.c
	out := map[string]*reservation{}
	pods, _ := c.pods.Pods(c.ns).List(labels.SelectorFromSet(labels.Set{"app": reservationApp}))
	c.mu.RLock()
	defer c.mu.RUnlock()
	for _, p := range pods {
		if p.DeletionTimestamp != nil {
			continue
		}
		r := &reservation{pod: p.Name, node: p.Spec.NodeName, since: p.CreationTimestamp.Time}
		if rep := c.reports[p.Spec.NodeName]; rep != nil {
			for _, a := range rep.Allocations {
				if a.Namespace == p.Namespace && a.Pod == p.Name && len(a.DeviceIDs) > 0 {
					r.uuid = strings.SplitN(a.DeviceIDs[0], "::", 2)[0]
				}
			}
			if rep.Hardware != nil && rep.Hardware.Model != nil {
				r.memMiB = rep.Hardware.Model.MemoryMiB
			}
		}
		out[p.Name] = r
		delete(f.pending, p.Name)
	}
	// reservations created moments ago that the informer has not seen yet
	for name, pr := range f.pending {
		if time.Since(pr.since) > 30*time.Second {
			delete(f.pending, name)
		} else if out[name] == nil {
			out[name] = &reservation{pod: name, node: pr.node, since: pr.since}
		}
	}
	return out
}

func gated(p *corev1.Pod) bool {
	for _, g := range p.Spec.SchedulingGates {
		if g.Name == gateName {
			return true
		}
	}
	return false
}

func (f *fractionAllocator) reconcile() error {
	c := f.c
	res := f.reservations()
	all, _ := c.pods.List(everything())
	var waiting []*corev1.Pod
	for _, p := range all {
		if isTerminated(p) {
			continue
		}
		if r := p.Annotations[annReservation]; r != "" && res[r] != nil {
			fr, _ := strconv.ParseFloat(p.Annotations[annFractionApplied], 64)
			res[r].used += fr
		}
		if gated(p) {
			waiting = append(waiting, p)
		}
	}
	sort.Slice(waiting, func(i, j int) bool { return waiting[i].CreationTimestamp.Before(&waiting[j].CreationTimestamp) })
	for _, p := range waiting {
		var req FractionRequest
		if err := json.Unmarshal([]byte(p.Annotations[annRequest]), &req); err != nil {
			continue
		}
		if err := f.place(p, req, res); err != nil {
			log.Printf("fraction: %s/%s: %v", p.Namespace, p.Name, err)
		}
	}
	// garbage-collect idle reservations
	for name, r := range res {
		if r.used <= 0.0001 && time.Since(r.since) > 45*time.Second {
			ctx, cancel := kube.Ctx(5 * time.Second)
			_ = c.cs.CoreV1().Pods(c.ns).Delete(ctx, name, metav1.DeleteOptions{})
			cancel()
			log.Printf("released idle GPU reservation %s (%s on %s)", name, r.uuid, r.node)
		}
	}
	return nil
}

func (f *fractionAllocator) need(req FractionRequest, devMiB int) (float64, int) {
	switch {
	case req.Fraction > 0:
		return req.Fraction, int(req.Fraction * float64(devMiB))
	case req.MemPct > 0:
		return float64(req.MemPct) / 100, devMiB * req.MemPct / 100
	case req.MemoryMiB > 0:
		return float64(req.MemoryMiB) / float64(devMiB), req.MemoryMiB
	case req.CoresPct > 0:
		return float64(req.CoresPct) / 100, devMiB * req.CoresPct / 100
	}
	return 0.5, devMiB / 2
}

func nodeMatches(p *corev1.Pod, n *corev1.Node) bool {
	for k, v := range p.Spec.NodeSelector {
		if n.Labels[k] != v {
			return false
		}
	}
	return true
}

func (f *fractionAllocator) place(p *corev1.Pod, req FractionRequest, res map[string]*reservation) error {
	c := f.c
	// 1) bin-pack onto an existing reservation
	var best *reservation
	bestFrac, bestMem := 0.0, 0
	for _, r := range res {
		if r.uuid == "" || r.memMiB == 0 {
			continue
		}
		n, err := c.nodes.Get(r.node)
		if err != nil || !nodeMatches(p, n) {
			continue
		}
		fr, mem := f.need(req, r.memMiB)
		if fr > 1 {
			return fmt.Errorf("requested %.2f of a GPU (> 1); request whole GPUs with nvidia.com/gpu instead", fr)
		}
		if r.used+fr <= 1.0001 && (best == nil || r.used > best.used) {
			best, bestFrac, bestMem = r, fr, mem
		}
	}
	if best != nil {
		best.used += bestFrac
		return f.bind(p, req, best, bestFrac, bestMem)
	}
	// 2) a reservation on a usable node is still starting -> wait for it
	for _, r := range res {
		if r.uuid != "" || time.Since(r.since) > 2*time.Minute {
			continue
		}
		if n, err := c.nodes.Get(r.node); err == nil && nodeMatches(p, n) {
			return nil
		}
	}
	// 3) reserve a new whole GPU on the emptiest matching node
	node := f.pickNode(p)
	if node == "" {
		kube.Event(c.cs, p.Namespace, corev1.ObjectReference{Kind: "Pod", Namespace: p.Namespace, Name: p.Name, UID: p.UID},
			"FailedScheduling", "gpusim: no node with a free nvidia.com/gpu to host a fractional GPU", "Warning")
		return nil
	}
	name, err := f.reserve(node)
	if err != nil {
		return err
	}
	r := &reservation{pod: name, node: node, since: time.Now()}
	f.pending[name] = r
	res[name] = r
	return nil
}

func (f *fractionAllocator) pickNode(p *corev1.Pod) string {
	c := f.c
	nodes, _ := c.nodes.List(labels.SelectorFromSet(labels.Set{"gpusim.io/simulated": "true"}))
	pods, _ := c.pods.List(everything())
	used := map[string]int64{}
	for _, q := range pods {
		if isTerminated(q) || q.Spec.NodeName == "" {
			continue
		}
		for _, ct := range q.Spec.Containers {
			if v, ok := ct.Resources.Limits["nvidia.com/gpu"]; ok {
				used[q.Spec.NodeName] += v.Value()
			}
		}
	}
	best, bestFree := "", int64(0)
	for _, n := range nodes {
		if !nodeMatches(p, n) || n.Spec.Unschedulable {
			continue
		}
		// fractions share whole GPUs; MIG nodes only advertise slices
		if strings.Contains(n.Labels["nvidia.com/gpu.product"], "-MIG-") || n.Labels["nvidia.com/mig.strategy"] == "mixed" && n.Labels["nvidia.com/mig.config"] != "all-disabled" {
			continue
		}
		alloc := n.Status.Allocatable["nvidia.com/gpu"]
		free := alloc.Value() - used[n.Name]
		if free > bestFree {
			best, bestFree = n.Name, free
		}
	}
	return best
}

func (f *fractionAllocator) reserve(node string) (string, error) {
	c := f.c
	one := resource.MustParse("1")
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{GenerateName: "gpusim-reservation-", Namespace: c.ns,
			Labels: map[string]string{"app": reservationApp, "app.kubernetes.io/part-of": "gpusim"}},
		Spec: corev1.PodSpec{
			NodeName:    node,
			Tolerations: []corev1.Toleration{{Operator: corev1.TolerationOpExists}},
			Containers: []corev1.Container{{Name: "reservation", Image: envOr("RESERVATION_IMAGE", "registry.k8s.io/pause:3.10"),
				ImagePullPolicy: corev1.PullIfNotPresent,
				Resources:       corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": one}}}},
		},
	}
	ctx, cancel := kube.Ctx(10 * time.Second)
	defer cancel()
	created, err := c.cs.CoreV1().Pods(c.ns).Create(ctx, pod, metav1.CreateOptions{})
	if err != nil {
		return "", err
	}
	log.Printf("reserved a whole GPU on %s for fractional sharing (pod %s)", node, created.Name)
	return created.Name, nil
}

func (f *fractionAllocator) bind(p *corev1.Pod, req FractionRequest, r *reservation, frac float64, mem int) error {
	c := f.c
	var gates []corev1.PodSchedulingGate
	for _, g := range p.Spec.SchedulingGates {
		if g.Name != gateName {
			gates = append(gates, g)
		}
	}
	frac = math.Round(frac*1000) / 1000
	patch := map[string]any{
		"metadata": map[string]any{"annotations": map[string]string{
			annGPUUUIDs:        r.uuid,
			annFractionApplied: strconv.FormatFloat(frac, 'f', -1, 64),
			annMemoryMiB:       strconv.Itoa(mem),
			annCores:           strconv.Itoa(req.CoresPct),
			annReservation:     r.pod,
		}},
		"spec": map[string]any{
			"nodeSelector":    map[string]string{"kubernetes.io/hostname": r.node},
			"schedulingGates": gates,
		},
	}
	if gates == nil {
		patch["spec"].(map[string]any)["schedulingGates"] = []any{}
	}
	b, _ := json.Marshal(patch)
	ctx, cancel := kube.Ctx(10 * time.Second)
	defer cancel()
	// JSON merge patch replaces the schedulingGates list (removing our gate)
	if _, err := c.cs.CoreV1().Pods(p.Namespace).Patch(ctx, p.Name, types.MergePatchType, b, metav1.PatchOptions{}); err != nil {
		return fmt.Errorf("bind: %v", err)
	}
	log.Printf("fraction: %s/%s -> %s %s (%.0f%% / %d MiB)", p.Namespace, p.Name, r.node, r.uuid, frac*100, mem)
	kube.Event(c.cs, p.Namespace, corev1.ObjectReference{Kind: "Pod", Namespace: p.Namespace, Name: p.Name, UID: p.UID},
		"GPUFractionAllocated", fmt.Sprintf("gpusim: allocated %.0f%% of GPU %s (%d MiB) on node %s", frac*100, r.uuid, mem, r.node), "Normal")
	return nil
}

// ensure context import is used
var _ = context.Background
