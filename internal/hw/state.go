package hw

import (
	"crypto/sha1"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// HostDir is where the node agent publishes the simulated hardware on each node.
const HostDir = "/run/nvidia/gpusim"

// ContainerDir is where the fake container runtime / CDI spec mounts HostDir inside containers.
const ContainerDir = "/run/gpusim"

// GPU is one physical board.
type GPU struct {
	Index    int    `json:"index"`
	UUID     string `json:"uuid"`
	Serial   string `json:"serial"`
	PCIBusID string `json:"pciBusId"`
	Minor    int    `json:"minor"`
	VBIOS    string `json:"vbios"`
}

// NodeHardware is written by the node agent (hardware.json).
type NodeHardware struct {
	Node     string `json:"node"`
	ModelKey string `json:"model"`
	Model    *Model `json:"spec"`
	GPUs     []GPU  `json:"gpus"`
}

// MigInstance is a GPU instance + compute instance pair.
type MigInstance struct {
	UUID    string `json:"uuid"`
	Profile string `json:"profile"`
	GI      int    `json:"gi"`
	CI      int    `json:"ci"`
	Start   int    `json:"start"`
}

// MigGPU is the MIG state of one GPU.
type MigGPU struct {
	Enabled   bool          `json:"enabled"`
	Instances []MigInstance `json:"instances"`
}

// MigState is written by the (fake) mig-manager (mig.json).
type MigState struct {
	Config string         `json:"config"`
	GPUs   map[int]MigGPU `json:"gpus"`
}

// Driver is written by the (fake) driver container (driver.json).
type Driver struct {
	Version string `json:"version"`
	CUDA    string `json:"cuda"`
}

// Device is a schedulable unit: a full GPU or a MIG instance.
type Device struct {
	UUID      string `json:"uuid"`
	GPUIndex  int    `json:"gpuIndex"`
	GPUUUID   string `json:"gpuUuid"`
	MIG       bool   `json:"mig"`
	Profile   string `json:"profile,omitempty"`
	GI        int    `json:"gi,omitempty"`
	CI        int    `json:"ci,omitempty"`
	MemoryMiB int    `json:"memoryMiB"`
	SMs       int    `json:"sms"`
	Compute   int    `json:"computeSlices"` // of 7 (7 for full GPU)
}

func hashUUID(parts ...string) string {
	h := sha1.Sum([]byte(strings.Join(parts, "/")))
	return fmt.Sprintf("%x-%x-%x-%x-%x", h[0:4], h[4:6], h[6:8], h[8:10], h[10:16])
}

// NewNodeHardware fabricates deterministic GPUs for a node.
func NewNodeHardware(node string, m *Model, count int) *NodeHardware {
	n := &NodeHardware{Node: node, ModelKey: m.Key, Model: m}
	busIDs := []string{"18", "2A", "3A", "5D", "9A", "AB", "BA", "DB", "1B", "2B", "3B", "5E", "9B", "AC", "BB", "DC"}
	h := sha1.Sum([]byte(node))
	for i := 0; i < count; i++ {
		n.GPUs = append(n.GPUs, GPU{
			Index:    i,
			UUID:     "GPU-" + hashUUID(node, m.Key, fmt.Sprint(i)),
			Serial:   fmt.Sprintf("16523%02d%06d", int(h[0])%100, int(h[1])*1000+i),
			PCIBusID: fmt.Sprintf("00000000:%s:00.0", busIDs[i%len(busIDs)]),
			Minor:    i,
			VBIOS:    map[string]string{"hopper": "96.00.99.00.01", "blackwell": "97.00.88.00.0F"}[m.Family],
		})
	}
	return n
}

// MigUUID returns a deterministic MIG device UUID.
func MigUUID(gpuUUID string, gi int) string {
	return "MIG-" + hashUUID(gpuUUID, "gi", fmt.Sprint(gi))
}

// Devices lists schedulable devices given the MIG state.
func (n *NodeHardware) Devices(mig *MigState) []Device {
	var out []Device
	for _, g := range n.GPUs {
		mg, ok := MigGPU{}, false
		if mig != nil && mig.GPUs != nil {
			mg, ok = mig.GPUs[g.Index]
		}
		if ok && mg.Enabled {
			for _, inst := range mg.Instances {
				p := n.Model.Profile(inst.Profile)
				if p == nil {
					continue
				}
				out = append(out, Device{UUID: inst.UUID, GPUIndex: g.Index, GPUUUID: g.UUID, MIG: true,
					Profile: inst.Profile, GI: inst.GI, CI: inst.CI, MemoryMiB: p.MemoryMiB, SMs: p.SMs, Compute: p.Compute})
			}
			continue
		}
		out = append(out, Device{UUID: g.UUID, GPUIndex: g.Index, GPUUUID: g.UUID,
			MemoryMiB: n.Model.MemoryMiB, SMs: n.Model.SMs, Compute: 7})
	}
	return out
}

// BuildMigGPU lays out instances for a GPU (placement order mimics nvidia-smi).
func BuildMigGPU(m *Model, gpuUUID string, devs map[string]int) MigGPU {
	names := make([]string, 0, len(devs))
	for k := range devs {
		names = append(names, k)
	}
	// bigger instances first, like mig-parted
	sort.Slice(names, func(i, j int) bool {
		pi, pj := m.Profile(names[i]), m.Profile(names[j])
		if pi.Compute != pj.Compute {
			return pi.Compute > pj.Compute
		}
		return pi.MemSlices > pj.MemSlices
	})
	g := MigGPU{Enabled: true}
	gi, start := 1, 0
	for _, name := range names {
		p := m.Profile(name)
		for i := 0; i < devs[name]; i++ {
			g.Instances = append(g.Instances, MigInstance{UUID: MigUUID(gpuUUID, gi), Profile: name, GI: gi, CI: 0, Start: start})
			gi++
			start += p.MemSlices
		}
	}
	return g
}

// ---------------------------------------------------------------------------
// file helpers

// FindDir locates the gpusim hardware directory from inside a container, a
// chroot into the driver root, or the host.
func FindDir() string {
	cands := []string{os.Getenv("GPUSIM_DIR"), ContainerDir, "/host" + HostDir, HostDir, "/driver-root" + HostDir, "/run/nvidia/driver" + HostDir}
	for _, c := range cands {
		if c == "" {
			continue
		}
		if _, err := os.Stat(filepath.Join(c, "hardware.json")); err == nil {
			return c
		}
	}
	return ""
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

// WriteJSON writes atomically.
func WriteJSON(path string, v any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(v, "", "  ")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Snapshot is everything known locally about a node's hardware.
type Snapshot struct {
	Dir      string
	Hardware *NodeHardware
	Mig      *MigState
	Driver   *Driver
}

// Load reads the hardware snapshot from dir ("" = auto-detect).
func Load(dir string) (*Snapshot, error) {
	if dir == "" {
		dir = FindDir()
	}
	if dir == "" {
		return nil, fmt.Errorf("no simulated GPU hardware found (is the gpusim node agent running on this node?)")
	}
	s := &Snapshot{Dir: dir, Hardware: &NodeHardware{}, Mig: &MigState{GPUs: map[int]MigGPU{}}}
	if err := readJSON(filepath.Join(dir, "hardware.json"), s.Hardware); err != nil {
		return nil, err
	}
	if m, err := Lookup(s.Hardware.ModelKey); err == nil {
		s.Hardware.Model = m
	}
	_ = readJSON(filepath.Join(dir, "mig.json"), s.Mig)
	if s.Mig.GPUs == nil {
		s.Mig.GPUs = map[int]MigGPU{}
	}
	d := &Driver{}
	if readJSON(filepath.Join(dir, "driver.json"), d) == nil && d.Version != "" {
		s.Driver = d
	}
	return s, nil
}

// SaveMig persists MIG state.
func SaveMig(dir string, m *MigState) error { return WriteJSON(filepath.Join(dir, "mig.json"), m) }

// SaveDriver persists driver info.
func SaveDriver(dir string, d *Driver) error { return WriteJSON(filepath.Join(dir, "driver.json"), d) }
