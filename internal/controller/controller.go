// Package controller is the gpusim brain: it learns which pod holds which
// simulated GPU (from node agents, the fractional allocator and pod
// annotations), merges live workload reports and serves GPU state to
// nvidia-smi, dcgm-exporter and the dashboard.
package controller

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"log"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	listersv1 "k8s.io/client-go/listers/core/v1"

	"gpusim/internal/api"
	"gpusim/internal/hw"
	"gpusim/internal/kube"
	"gpusim/internal/metrics"
)

// Controller holds the simulation state.
type Controller struct {
	cs    *kubernetes.Clientset
	pods  listersv1.PodLister
	nodes listersv1.NodeLister
	ns    string

	mu        sync.RWMutex
	reports   map[string]*api.NodeReport     // node -> last agent report
	workloads map[string]*api.WorkloadReport // ns/pod/container -> last workload report
	states    map[string]*api.NodeState      // node -> computed state
	energy    map[string]float64             // gpu uuid -> mJ
	history   map[string][]float64           // gpu uuid -> recent util samples
	lastTick  time.Time
	fractions *fractionAllocator
}

// Run starts the controller.
func Run() error {
	cs, err := kube.Client()
	if err != nil {
		return err
	}
	c := &Controller{cs: cs, ns: envOr("POD_NAMESPACE", "gpusim"),
		reports: map[string]*api.NodeReport{}, workloads: map[string]*api.WorkloadReport{},
		states: map[string]*api.NodeState{}, energy: map[string]float64{}, history: map[string][]float64{}}
	f := informers.NewSharedInformerFactory(cs, 0)
	c.pods = f.Core().V1().Pods().Lister()
	c.nodes = f.Core().V1().Nodes().Lister()
	stop := make(chan struct{})
	f.Start(stop)
	f.WaitForCacheSync(stop)
	log.Printf("informers synced")
	c.fractions = newFractionAllocator(c)
	go c.fractions.loop()
	go c.tickLoop()
	go func() {
		if err := serveWebhook(c); err != nil {
			log.Printf("webhook server disabled: %v", err)
		}
	}()

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok")) })
	mux.HandleFunc("/api/v1/nodes/report", c.handleNodeReport)
	mux.HandleFunc("/api/v1/workloads/report", c.handleWorkloadReport)
	mux.HandleFunc("/api/v1/nodes", c.handleNodes)
	mux.HandleFunc("/api/v1/nodes/", c.handleNode)
	mux.HandleFunc("/api/v1/pods/", c.handlePodDevices)
	mux.HandleFunc("/api/v1/workloads", c.handleWorkloads)
	mux.HandleFunc("/metrics", c.handleMetrics)
	mux.HandleFunc("/", serveDashboard)
	addr := envOr("LISTEN", ":8080")
	log.Printf("gpusim controller listening on %s", addr)
	return http.ListenAndServe(addr, mux)
}

func envOr(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func (c *Controller) handleNodeReport(w http.ResponseWriter, r *http.Request) {
	var rep api.NodeReport
	if err := json.NewDecoder(r.Body).Decode(&rep); err != nil || rep.Node == "" {
		http.Error(w, "bad report", 400)
		return
	}
	rep.Time = time.Now()
	c.mu.Lock()
	c.reports[rep.Node] = &rep
	c.mu.Unlock()
	w.WriteHeader(204)
}

func (c *Controller) handleWorkloadReport(w http.ResponseWriter, r *http.Request) {
	var rep api.WorkloadReport
	if err := json.NewDecoder(r.Body).Decode(&rep); err != nil || rep.Pod == "" {
		http.Error(w, "bad report", 400)
		return
	}
	rep.Time = time.Now()
	c.mu.Lock()
	c.workloads[rep.Namespace+"/"+rep.Pod+"/"+rep.Container] = &rep
	c.mu.Unlock()
	w.WriteHeader(204)
}

func (c *Controller) handleNodes(w http.ResponseWriter, r *http.Request) {
	c.mu.RLock()
	var out []*api.NodeState
	for _, s := range c.states {
		out = append(out, s)
	}
	c.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Node < out[j].Node })
	writeJSON(w, out)
}

func (c *Controller) handleNode(w http.ResponseWriter, r *http.Request) {
	rest := strings.TrimPrefix(r.URL.Path, "/api/v1/nodes/")
	node, sub, _ := strings.Cut(rest, "/")
	c.mu.RLock()
	st := c.states[node]
	c.mu.RUnlock()
	if st == nil {
		http.Error(w, "unknown node "+node, 404)
		return
	}
	if sub == "metrics" {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		w.Write([]byte(metrics.Render([]*api.NodeState{st})))
		return
	}
	writeJSON(w, st)
}

func (c *Controller) handleMetrics(w http.ResponseWriter, r *http.Request) {
	c.mu.RLock()
	var out []*api.NodeState
	for _, s := range c.states {
		out = append(out, s)
	}
	c.mu.RUnlock()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.Write([]byte(metrics.Render(out)))
}

// WorkloadView is a row for the dashboard.
type WorkloadView struct {
	api.WorkloadReport
	Node  string `json:"node"`
	Stale bool   `json:"stale"`
}

func (c *Controller) handleWorkloads(w http.ResponseWriter, r *http.Request) {
	c.mu.RLock()
	var out []WorkloadView
	for _, wr := range c.workloads {
		v := WorkloadView{WorkloadReport: *wr, Stale: time.Since(wr.Time) > 20*time.Second}
		if p, err := c.pods.Pods(wr.Namespace).Get(wr.Pod); err == nil {
			v.Node = p.Spec.NodeName
		} else {
			continue
		}
		out = append(out, v)
	}
	c.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Namespace+out[i].Pod < out[j].Namespace+out[j].Pod })
	writeJSON(w, out)
}

// ---------------------------------------------------------------------------
// consumers

type consumer struct {
	api.PodRef
	pod      *corev1.Pod
	coresPct int
}

func podKey(ns, name string) string { return ns + "/" + name }

func (c *Controller) consumers(rep *api.NodeReport, devs []hw.Device) map[string][]consumer {
	out := map[string][]consumer{}
	known := map[string]hw.Device{}
	for _, d := range devs {
		known[d.UUID] = d
	}
	for _, a := range rep.Allocations {
		p, err := c.pods.Pods(a.Namespace).Get(a.Pod)
		if err != nil || isTerminated(p) {
			continue
		}
		seen := map[string]bool{}
		for _, id := range a.DeviceIDs {
			u := id
			if i := strings.Index(u, "::"); i >= 0 {
				u = u[:i]
			}
			if _, ok := known[u]; !ok || seen[u] {
				continue
			}
			seen[u] = true
			out[u] = append(out[u], consumer{PodRef: api.PodRef{Namespace: a.Namespace, Pod: a.Pod, Container: a.Container, Resource: a.Resource}, pod: p})
		}
	}
	// fractional pods (annotations written by the allocator)
	pods, _ := c.pods.List(everything())
	for _, p := range pods {
		if p.Spec.NodeName != rep.Node || isTerminated(p) {
			continue
		}
		uuids := p.Annotations[annGPUUUIDs]
		if uuids == "" {
			continue
		}
		frac, _ := strconv.ParseFloat(p.Annotations[annFractionApplied], 64)
		mem, _ := strconv.Atoi(p.Annotations[annMemoryMiB])
		cores, _ := strconv.Atoi(p.Annotations[annCores])
		ctr := fractionContainer(p)
		for _, u := range strings.Split(uuids, ",") {
			if _, ok := known[u]; ok {
				out[u] = append(out[u], consumer{PodRef: api.PodRef{Namespace: p.Namespace, Pod: p.Name, Container: ctr,
					Resource: "fraction", Fraction: frac, MemoryMiB: mem}, pod: p, coresPct: cores})
			}
		}
	}
	return out
}

func isTerminated(p *corev1.Pod) bool {
	return p.DeletionTimestamp != nil || p.Status.Phase == corev1.PodSucceeded || p.Status.Phase == corev1.PodFailed
}

func containerRunning(p *corev1.Pod, name string) bool {
	for _, s := range p.Status.ContainerStatuses {
		if s.Name == name {
			return s.State.Running != nil
		}
	}
	return false
}

func pid(s string) int {
	h := fnv.New32a()
	h.Write([]byte(s))
	return 1000 + int(h.Sum32()%400000)
}

// usage returns what a consumer is doing on a device right now.
func (c *Controller) usage(cn consumer, uuid string, devMiB int) (mem int, util, sm, tensor, dram float64, proc string, pidv int, ok bool) {
	c.mu.RLock()
	wr := c.workloads[cn.Namespace+"/"+cn.Pod+"/"+cn.Container]
	c.mu.RUnlock()
	if wr != nil && time.Since(wr.Time) < 20*time.Second && containerRunning(cn.pod, cn.Container) {
		for _, d := range wr.Devices {
			if d.UUID == uuid && d.MemoryMiB > 0 {
				return d.MemoryMiB, d.Util, d.SMActive, d.TensorAct, d.DRAMAct, wr.Process, wr.PID, true
			}
		}
		return 0, 0, 0, 0, 0, "", 0, false
	}
	// annotation overrides for images that are not emulated
	ann := cn.pod.Annotations
	if v := ann["gpusim.io/memory"]; v != "" && containerRunning(cn.pod, cn.Container) {
		if strings.HasSuffix(v, "%") {
			f, _ := strconv.ParseFloat(strings.TrimSuffix(v, "%"), 64)
			mem = int(f / 100 * float64(devMiB))
		} else if q, err := resource.ParseQuantity(v); err == nil {
			mem = int(q.Value() / (1 << 20))
		}
		util, _ = strconv.ParseFloat(ann["gpusim.io/utilization"], 64)
		util = wobble(util, uuid+cn.Pod)
		return mem, util, util / 100 * 0.8, util / 100 * 0.45, util / 100 * 0.35, "/usr/bin/python3", pid(cn.Pod), true
	}
	return 0, 0, 0, 0, 0, "", 0, false
}

func wobble(v float64, seed string) float64 {
	if v <= 0 {
		return 0
	}
	h := fnv.New32a()
	h.Write([]byte(seed))
	ph := float64(h.Sum32()%1000) / 100
	t := float64(time.Now().UnixMilli()) / 1000
	return math.Max(0, math.Min(100, v+4*math.Sin(t/5+ph)+2*math.Sin(t/1.7+ph)))
}

// ---------------------------------------------------------------------------
// state computation

func (c *Controller) tickLoop() {
	for {
		c.tick()
		time.Sleep(2 * time.Second)
	}
}

func (c *Controller) tick() {
	c.mu.RLock()
	reps := make([]*api.NodeReport, 0, len(c.reports))
	for _, r := range c.reports {
		reps = append(reps, r)
	}
	last := c.lastTick
	c.mu.RUnlock()
	now := time.Now()
	dt := 2.0
	if !last.IsZero() {
		dt = now.Sub(last).Seconds()
	}
	states := map[string]*api.NodeState{}
	for _, rep := range reps {
		if time.Since(rep.Time) > 60*time.Second || rep.Hardware == nil {
			continue
		}
		states[rep.Node] = c.compute(rep, dt)
	}
	c.mu.Lock()
	c.states = states
	c.lastTick = now
	for k, w := range c.workloads {
		if time.Since(w.Time) > 10*time.Minute {
			delete(c.workloads, k)
		}
	}
	c.mu.Unlock()
}

func (c *Controller) compute(rep *api.NodeReport, dt float64) *api.NodeState {
	hwst := rep.Hardware
	if m, err := hw.Lookup(hwst.ModelKey); err == nil {
		hwst.Model = m
	}
	m := hwst.Model
	mig := rep.Mig
	if mig == nil {
		mig = &hw.MigState{GPUs: map[int]hw.MigGPU{}}
	}
	devs := hwst.Devices(mig)
	cons := c.consumers(rep, devs)
	st := &api.NodeState{Node: rep.Node, Model: m, Driver: rep.Driver, MigConfig: mig.Config, Reported: rep.Time}
	if n, err := c.nodes.Get(rep.Node); err == nil {
		st.Labels = map[string]string{}
		for k, v := range n.Labels {
			if strings.HasPrefix(k, "nvidia.com/") || strings.HasPrefix(k, "gpusim.io/") {
				st.Labels[k] = v
			}
		}
		st.Allocatable = map[string]string{}
		for k, v := range n.Status.Allocatable {
			if strings.HasPrefix(string(k), "nvidia.com/") {
				st.Allocatable[string(k)] = v.String()
			}
		}
	}
	devState := func(d hw.Device) api.DeviceState {
		ds := api.DeviceState{Device: d}
		list := cons[d.UUID]
		ds.SharedBy = len(list)
		demand := 0.0
		for _, cn := range list {
			ds.Pods = append(ds.Pods, cn.PodRef)
			mem, util, sm, ten, dram, proc, p, ok := c.usage(cn, d.UUID, d.MemoryMiB)
			if !ok {
				continue
			}
			if cn.coresPct > 0 {
				util = math.Min(util, float64(cn.coresPct))
			}
			ds.MemoryUsedMiB += mem
			demand += util
			ds.SMActive += sm
			ds.TensorActive += ten
			ds.DRAMActive += dram
			if proc == "" {
				proc = "/usr/bin/python3"
			}
			if p == 0 {
				p = pid(cn.Pod + cn.Container)
			}
			ds.Processes = append(ds.Processes, api.GPUProcess{PID: p, Name: proc, Type: "C", MemoryMiB: mem, GI: d.GI, CI: d.CI,
				Namespace: cn.Namespace, Pod: cn.Pod, Container: cn.Container})
		}
		if ds.MemoryUsedMiB > d.MemoryMiB {
			ds.MemoryUsedMiB = d.MemoryMiB
		}
		// time-sliced contexts share the SMs: total busy time caps at 100%
		ds.Util = math.Min(100, demand)
		if demand > 100 {
			scale := 100 / demand
			ds.SMActive *= scale
			ds.TensorActive *= scale
			ds.DRAMActive *= scale
		}
		ds.SMActive = math.Min(1, ds.SMActive)
		ds.TensorActive = math.Min(1, ds.TensorActive)
		ds.DRAMActive = math.Min(1, ds.DRAMActive)
		ds.MemUtil = ds.DRAMActive * 100
		ds.Exclusive = len(list) == 1
		return ds
	}
	for _, g := range hwst.GPUs {
		gs := api.GPUState{GPU: g}
		mg := mig.GPUs[g.Index]
		gs.MigEnabled = mg.Enabled
		var board api.DeviceState
		if gs.MigEnabled {
			board = api.DeviceState{Device: hw.Device{UUID: g.UUID, GPUIndex: g.Index, GPUUUID: g.UUID, MemoryMiB: m.MemoryMiB, SMs: m.SMs, Compute: 7}}
			for _, d := range devs {
				if d.MIG && d.GPUIndex == g.Index {
					ds := devState(d)
					ds.MemoryUsedMiB += 13 // per-instance driver overhead
					gs.MigDevices = append(gs.MigDevices, ds)
					board.MemoryUsedMiB += ds.MemoryUsedMiB
					w := float64(d.Compute) / 7
					board.Util += ds.Util * w
					board.SMActive += ds.SMActive * w
					board.TensorActive += ds.TensorActive * w
					board.DRAMActive += ds.DRAMActive * w
					board.Processes = append(board.Processes, ds.Processes...)
					board.Pods = append(board.Pods, ds.Pods...)
				}
			}
			board.MemUtil = board.DRAMActive * 100
		} else {
			for _, d := range devs {
				if !d.MIG && d.GPUIndex == g.Index {
					board = devState(d)
				}
			}
		}
		// thermals & power
		u := board.Util / 100
		memFrac := float64(board.MemoryUsedMiB) / float64(m.MemoryMiB)
		load := math.Min(1, 0.65*board.SMActive+0.25*u+0.1*board.DRAMActive+0.04*memFrac)
		seed := float64(g.Index)
		t := float64(time.Now().UnixMilli()) / 1000
		jit := 1 + 0.015*math.Sin(t/3+seed)
		board.PowerW = (float64(m.IdleWatts) + float64(m.TDPWatts-m.IdleWatts)*load) * jit
		if board.MemoryUsedMiB > 0 && load < 0.02 {
			board.PowerW = float64(m.IdleWatts)*1.6 + 3*math.Sin(t/4+seed)
		}
		// the board power limit caps draw (power-capped clocks), as on real GPUs
		if capW := float64(m.TDPWatts) * (0.985 + 0.01*math.Sin(t/5+seed)); board.PowerW > capW {
			board.PowerW = capW
		}
		board.TempC = math.Round(29 + seed*0.7 + 46*math.Pow(load, 0.8) + 0.6*math.Sin(t/9+seed))
		board.MemTempC = math.Round(board.TempC + 4 + 6*board.DRAMActive)
		board.SMClock = 345
		if board.MemoryUsedMiB > 0 {
			board.SMClock = m.MaxSMClock
			if load > 0.85 {
				board.SMClock = m.MaxSMClock - int(120*(load-0.85)/0.15) // power-capped boost
			}
		}
		board.MemClock = m.MemClock
		board.PState = "P0"
		board.Fan = "N/A"
		c.mu.Lock()
		c.energy[g.UUID] += board.PowerW * dt * 1000
		board.EnergyMJ = math.Round(c.energy[g.UUID] + 3.6e9*float64(g.Index+1))
		h := append(c.history[g.UUID], math.Round(board.Util))
		if len(h) > 60 {
			h = h[len(h)-60:]
		}
		c.history[g.UUID] = h
		c.mu.Unlock()
		gs.Board = board
		st.GPUs = append(st.GPUs, gs)
	}
	return st
}

// ---------------------------------------------------------------------------
// pod device lookup for the workload emulator

func (c *Controller) handlePodDevices(w http.ResponseWriter, r *http.Request) {
	parts := strings.Split(strings.TrimPrefix(r.URL.Path, "/api/v1/pods/"), "/")
	if len(parts) < 3 || parts[2] != "devices" {
		http.Error(w, "use /api/v1/pods/<ns>/<pod>/devices?container=<name>", 400)
		return
	}
	ns, name, ctr := parts[0], parts[1], r.URL.Query().Get("container")
	p, err := c.pods.Pods(ns).Get(name)
	if err != nil {
		http.Error(w, "pod not found", 404)
		return
	}
	c.mu.RLock()
	rep := c.reports[p.Spec.NodeName]
	st := c.states[p.Spec.NodeName]
	c.mu.RUnlock()
	if rep == nil || st == nil {
		http.Error(w, "node not reported yet", 404)
		return
	}
	out := api.PodDevices{Node: p.Spec.NodeName}
	byUUID := map[string]api.DeviceState{}
	for _, g := range st.GPUs {
		if g.MigEnabled {
			for _, d := range g.MigDevices {
				byUUID[d.UUID] = d
			}
		} else {
			byUUID[g.UUID] = g.Board
		}
	}
	add := func(uuid, res string, capMiB int, share float64) {
		d, ok := byUUID[uuid]
		if !ok {
			return
		}
		others := 0
		for _, pr := range d.Processes {
			if !(pr.Namespace == ns && pr.Pod == name && pr.Container == ctr) {
				others += pr.MemoryMiB
			}
		}
		if capMiB <= 0 {
			capMiB = d.MemoryMiB
		}
		free := d.MemoryMiB - others
		if free > capMiB {
			free = capMiB
		}
		out.Devices = append(out.Devices, api.DevicePod{UUID: uuid, Index: d.GPUIndex, Model: st.Model.Key, MIG: d.MIG, Profile: d.Profile,
			Compute: d.Compute, CapacityMiB: capMiB, FreeMiB: free, Share: share, Resource: res})
	}
	for _, a := range rep.Allocations {
		if a.Namespace != ns || a.Pod != name || (ctr != "" && a.Container != ctr) {
			continue
		}
		seen := map[string]bool{}
		replicas := 0
		for _, id := range a.DeviceIDs {
			u := id
			if i := strings.Index(u, "::"); i >= 0 {
				u = u[:i]
				replicas = 1
			}
			if !seen[u] {
				seen[u] = true
				share := 1.0
				if replicas > 0 || strings.HasSuffix(a.Resource, ".shared") {
					share = 1 / math.Max(1, float64(len(byUUID[u].Pods)))
				}
				add(u, a.Resource, 0, share)
			}
		}
	}
	if u := p.Annotations[annGPUUUIDs]; u != "" && (ctr == "" || ctr == fractionContainer(p)) {
		mem, _ := strconv.Atoi(p.Annotations[annMemoryMiB])
		frac, _ := strconv.ParseFloat(p.Annotations[annFractionApplied], 64)
		cores, _ := strconv.Atoi(p.Annotations[annCores])
		share := frac
		if cores > 0 {
			share = float64(cores) / 100
		}
		for _, x := range strings.Split(u, ",") {
			add(x, "fraction", mem, share)
		}
	}
	writeJSON(w, out)
}

func init() { _ = fmt.Sprint }
