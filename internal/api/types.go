// Package api defines the JSON contract between the gpusim controller and the
// in-cluster pieces that talk to it (node agent, nvidia-smi, dcgm-exporter,
// workload emulator).
package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"gpusim/internal/hw"
)

// DefaultURL is the in-cluster controller address.
const DefaultURL = "http://gpusim-controller.gpusim.svc.cluster.local:8080"

// Allocation is one container's device assignment, as reported by kubelet's
// pod-resources API (node agent) or by the fractional allocator.
type Allocation struct {
	Namespace string   `json:"namespace"`
	Pod       string   `json:"pod"`
	Container string   `json:"container"`
	Resource  string   `json:"resource"`
	DeviceIDs []string `json:"deviceIds"` // as advertised (may carry ::N replica suffix)
	// Fraction allocations only
	Fraction  float64 `json:"fraction,omitempty"`
	MemoryMiB int     `json:"memoryMiB,omitempty"`
	CoresPct  int     `json:"coresPct,omitempty"`
}

// NodeReport is pushed by the node agent every few seconds.
type NodeReport struct {
	Node        string            `json:"node"`
	Hardware    *hw.NodeHardware  `json:"hardware"`
	Mig         *hw.MigState      `json:"mig"`
	Driver      *hw.Driver        `json:"driver"`
	Allocations []Allocation      `json:"allocations"`
	PodIPs      map[string]string `json:"podIPs,omitempty"`
	Time        time.Time         `json:"time"`
}

// DeviceUse is a workload's usage of one device.
type DeviceUse struct {
	UUID      string  `json:"uuid"`
	MemoryMiB int     `json:"memoryMiB"`
	Util      float64 `json:"util"`     // 0-100, % of time a kernel was running
	SMActive  float64 `json:"smActive"` // 0-1
	TensorAct float64 `json:"tensorActive"`
	DRAMAct   float64 `json:"dramActive"`
}

// WorkloadReport is pushed by the workload emulator.
type WorkloadReport struct {
	Namespace string             `json:"namespace"`
	Pod       string             `json:"pod"`
	Container string             `json:"container"`
	Process   string             `json:"process"`
	PID       int                `json:"pid"`
	Kind      string             `json:"kind"`
	Engine    string             `json:"engine"`
	Model     string             `json:"model"`
	Phase     string             `json:"phase"` // loading | ready | training | done | failed
	Devices   []DeviceUse        `json:"devices"`
	Metrics   map[string]float64 `json:"metrics"`
	Time      time.Time          `json:"time"`
}

// GPUProcess is one process on a GPU (for nvidia-smi).
type GPUProcess struct {
	PID       int    `json:"pid"`
	Name      string `json:"name"`
	Type      string `json:"type"`
	MemoryMiB int    `json:"memoryMiB"`
	GI        int    `json:"gi"`
	CI        int    `json:"ci"`
	Namespace string `json:"namespace"`
	Pod       string `json:"pod"`
	Container string `json:"container"`
}

// DeviceState is the live state of a GPU or MIG device.
type DeviceState struct {
	hw.Device
	MemoryUsedMiB int          `json:"memoryUsedMiB"`
	Util          float64      `json:"util"`
	MemUtil       float64      `json:"memUtil"`
	SMActive      float64      `json:"smActive"`
	TensorActive  float64      `json:"tensorActive"`
	DRAMActive    float64      `json:"dramActive"`
	PowerW        float64      `json:"powerW"`
	TempC         float64      `json:"tempC"`
	MemTempC      float64      `json:"memTempC"`
	SMClock       int          `json:"smClock"`
	MemClock      int          `json:"memClock"`
	Fan           string       `json:"fan"`
	PState        string       `json:"pstate"`
	EnergyMJ      float64      `json:"energyMJ"`
	Processes     []GPUProcess `json:"processes"`
	Pods          []PodRef     `json:"pods"`
	SharedBy      int          `json:"sharedBy"`
	Exclusive     bool         `json:"exclusive"`
}

// PodRef identifies a consumer of a device.
type PodRef struct {
	Namespace string  `json:"namespace"`
	Pod       string  `json:"pod"`
	Container string  `json:"container"`
	Resource  string  `json:"resource"`
	Fraction  float64 `json:"fraction,omitempty"`
	MemoryMiB int     `json:"memoryMiB,omitempty"`
}

// GPUState aggregates a physical GPU and its MIG devices.
type GPUState struct {
	hw.GPU
	MigEnabled bool          `json:"migEnabled"`
	Board      DeviceState   `json:"board"`
	MigDevices []DeviceState `json:"migDevices,omitempty"`
}

// NodeState is what the controller serves for one node.
type NodeState struct {
	Node        string            `json:"node"`
	Model       *hw.Model         `json:"model"`
	Driver      *hw.Driver        `json:"driver"`
	MigConfig   string            `json:"migConfig"`
	GPUs        []GPUState        `json:"gpus"`
	Reported    time.Time         `json:"reported"`
	Labels      map[string]string `json:"labels,omitempty"`
	Allocatable map[string]string `json:"allocatable,omitempty"`
}

// PodDevices is returned to a workload asking "which GPUs do I have?".
type PodDevices struct {
	Node    string      `json:"node"`
	Devices []DevicePod `json:"devices"`
}

// DevicePod is a device assigned to a pod with what the pod may use.
type DevicePod struct {
	UUID        string  `json:"uuid"`
	Index       int     `json:"index"`
	Model       string  `json:"model"`
	MIG         bool    `json:"mig"`
	Profile     string  `json:"profile,omitempty"`
	Compute     int     `json:"computeSlices"`
	CapacityMiB int     `json:"capacityMiB"`
	FreeMiB     int     `json:"freeMiB"`
	Share       float64 `json:"share"`
	Resource    string  `json:"resource"`
}

// ---------------------------------------------------------------------------

// BaseURL resolves the controller endpoint.
func BaseURL() string {
	if v := os.Getenv("GPUSIM_CONTROLLER_URL"); v != "" {
		return strings.TrimRight(v, "/")
	}
	for _, p := range []string{hw.ContainerDir + "/controller.url", "/host" + hw.HostDir + "/controller.url", hw.HostDir + "/controller.url"} {
		if b, err := os.ReadFile(p); err == nil && len(bytes.TrimSpace(b)) > 0 {
			return strings.TrimSpace(string(b))
		}
	}
	return DefaultURL
}

var client = &http.Client{Timeout: 3 * time.Second}

// Get decodes JSON from the controller.
func Get(path string, out any) error {
	resp, err := client.Get(BaseURL() + path)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		var b bytes.Buffer
		b.ReadFrom(resp.Body)
		return fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(b.String()))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// Post sends JSON to the controller.
func Post(path string, in any) error {
	b, _ := json.Marshal(in)
	resp, err := client.Post(BaseURL()+path, "application/json", bytes.NewReader(b))
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode >= 300 {
		return fmt.Errorf("controller returned %s", resp.Status)
	}
	return nil
}

// IdleState builds a NodeState from local hardware files when the controller
// is unreachable: GPUs present, nothing running.
func IdleState(snap *hw.Snapshot) *NodeState {
	m := snap.Hardware.Model
	ns := &NodeState{Node: snap.Hardware.Node, Model: m, Driver: snap.Driver, MigConfig: snap.Mig.Config}
	for _, g := range snap.Hardware.GPUs {
		gs := GPUState{GPU: g}
		mg := snap.Mig.GPUs[g.Index]
		gs.MigEnabled = mg.Enabled
		gs.Board = DeviceState{Device: hw.Device{UUID: g.UUID, GPUIndex: g.Index, GPUUUID: g.UUID, MemoryMiB: m.MemoryMiB, SMs: m.SMs, Compute: 7},
			PowerW: float64(m.IdleWatts), TempC: 31 + float64(g.Index%3), MemTempC: 34, SMClock: 345, MemClock: m.MemClock, PState: "P0", Fan: "N/A"}
		if gs.MigEnabled {
			for _, d := range snap.Hardware.Devices(snap.Mig) {
				if d.MIG && d.GPUIndex == g.Index {
					gs.MigDevices = append(gs.MigDevices, DeviceState{Device: d, MemoryUsedMiB: 13})
				}
			}
		}
		ns.GPUs = append(ns.GPUs, gs)
	}
	return ns
}
