// Package hw holds the static catalog of simulated NVIDIA data-center GPUs and
// the on-disk representation of a node's simulated hardware.
package hw

import (
	"fmt"
	"strings"
)

// MigProfile is one GPU-instance profile (e.g. 1g.10gb).
type MigProfile struct {
	Name       string `json:"name"`
	Compute    int    `json:"compute"`   // compute slices out of 7
	MemSlices  int    `json:"memSlices"` // memory slices out of 8
	Max        int    `json:"max"`       // max instances per GPU
	ID         int    `json:"id"`        // nvidia-smi profile id
	MemoryMiB  int    `json:"memoryMiB"` // usable framebuffer
	SMs        int    `json:"sms"`       // multiprocessors
	CopyEngine int    `json:"copyEngines"`
	Decoders   int    `json:"decoders"`
	Media      bool   `json:"media"` // +me profile
}

// Model describes one GPU SKU.
type Model struct {
	Key          string       `json:"key"`
	Name         string       `json:"name"`         // nvidia-smi name
	ProductLabel string       `json:"productLabel"` // nvidia.com/gpu.product
	Family       string       `json:"family"`       // nvidia.com/gpu.family
	Arch         string       `json:"arch"`
	MemoryMiB    int          `json:"memoryMiB"`
	TDPWatts     int          `json:"tdpWatts"`
	IdleWatts    int          `json:"idleWatts"`
	SMs          int          `json:"sms"`
	CCMajor      int          `json:"ccMajor"`
	CCMinor      int          `json:"ccMinor"`
	FP16TFLOPS   float64      `json:"fp16Tflops"`
	FP8TFLOPS    float64      `json:"fp8Tflops"`
	FP4TFLOPS    float64      `json:"fp4Tflops"`
	MemBWGBs     float64      `json:"memBwGBs"`
	NVLink       string       `json:"nvlink"`
	NVLinks      int          `json:"nvlinks"`
	MinDriver    string       `json:"minDriver"`
	MaxSMClock   int          `json:"maxSmClock"`
	MemClock     int          `json:"memClock"`
	DeviceID     string       `json:"deviceId"` // PCI device id as used by mig-parted device-filter
	Mig          []MigProfile `json:"mig"`
}

type migSpec struct {
	suffix           string
	compute, mem     int
	max, id, ce, dec int
	media            bool
}

// The 7-slice/8-memory-slice geometry shared by Hopper & Blackwell.
var geometry = []migSpec{
	{"1g", 1, 1, 7, 19, 1, 1, false},
	{"1g+me", 1, 1, 1, 20, 1, 1, true},
	{"1g.2", 1, 2, 4, 15, 1, 1, false},
	{"2g", 2, 2, 3, 14, 2, 2, false},
	{"3g", 3, 4, 2, 9, 3, 3, false},
	{"4g", 4, 4, 1, 5, 4, 4, false},
	{"7g", 7, 8, 1, 0, 8, 7, false},
}

func buildMig(totalMiB, sms int, mem map[string]string) []MigProfile {
	smPerSlice := sms / 7
	out := []MigProfile{}
	for _, g := range geometry {
		var name string
		switch g.suffix {
		case "1g+me":
			name = "1g." + mem["1"] + "+me"
		case "1g.2":
			name = "1g." + mem["2"]
		default:
			name = g.suffix + "." + mem[map[int]string{1: "1", 2: "2", 4: "4", 8: "8"}[g.mem]]
		}
		out = append(out, MigProfile{
			Name: name, Compute: g.compute, MemSlices: g.mem, Max: g.max, ID: g.id,
			MemoryMiB:  totalMiB*g.mem/8 - 256*g.mem,
			SMs:        smPerSlice * g.compute,
			CopyEngine: g.ce, Decoders: g.dec, Media: g.media,
		})
	}
	return out
}

// Models is the catalog keyed by short name.
var Models = map[string]*Model{}

func init() {
	add := func(m *Model, mem map[string]string) {
		m.Mig = buildMig(m.MemoryMiB, m.SMs, mem)
		Models[m.Key] = m
	}
	add(&Model{Key: "H100", Name: "NVIDIA H100 80GB HBM3", ProductLabel: "NVIDIA-H100-80GB-HBM3",
		Family: "hopper", Arch: "Hopper", MemoryMiB: 81559, TDPWatts: 700, IdleWatts: 72, SMs: 132,
		CCMajor: 9, CCMinor: 0, FP16TFLOPS: 989, FP8TFLOPS: 1979, MemBWGBs: 3350,
		NVLink: "NVLink 4 (900 GB/s)", NVLinks: 18, MinDriver: "525.60.13", MaxSMClock: 1980, MemClock: 2619,
		DeviceID: "0x233010DE"}, map[string]string{"1": "10gb", "2": "20gb", "4": "40gb", "8": "80gb"})
	add(&Model{Key: "H200", Name: "NVIDIA H200", ProductLabel: "NVIDIA-H200",
		Family: "hopper", Arch: "Hopper", MemoryMiB: 143771, TDPWatts: 700, IdleWatts: 76, SMs: 132,
		CCMajor: 9, CCMinor: 0, FP16TFLOPS: 989, FP8TFLOPS: 1979, MemBWGBs: 4800,
		NVLink: "NVLink 4 (900 GB/s)", NVLinks: 18, MinDriver: "550.54.15", MaxSMClock: 1980, MemClock: 3201,
		DeviceID: "0x233510DE"}, map[string]string{"1": "18gb", "2": "35gb", "4": "71gb", "8": "141gb"})
	add(&Model{Key: "B200", Name: "NVIDIA B200", ProductLabel: "NVIDIA-B200",
		Family: "blackwell", Arch: "Blackwell", MemoryMiB: 183359, TDPWatts: 1000, IdleWatts: 120, SMs: 148,
		CCMajor: 10, CCMinor: 0, FP16TFLOPS: 2250, FP8TFLOPS: 4500, FP4TFLOPS: 9000, MemBWGBs: 8000,
		NVLink: "NVLink 5 (1.8 TB/s)", NVLinks: 18, MinDriver: "570.124.06", MaxSMClock: 1965, MemClock: 3996,
		DeviceID: "0x290110DE"}, map[string]string{"1": "23gb", "2": "45gb", "4": "90gb", "8": "180gb"})
	add(&Model{Key: "B300", Name: "NVIDIA B300 SXM6 AC", ProductLabel: "NVIDIA-B300-SXM6-AC",
		Family: "blackwell", Arch: "Blackwell Ultra", MemoryMiB: 275040, TDPWatts: 1100, IdleWatts: 135, SMs: 160,
		CCMajor: 10, CCMinor: 3, FP16TFLOPS: 2250, FP8TFLOPS: 4500, FP4TFLOPS: 13500, MemBWGBs: 8000,
		NVLink: "NVLink 5 (1.8 TB/s)", NVLinks: 18, MinDriver: "580.65.06", MaxSMClock: 2032, MemClock: 3996,
		DeviceID: "0x318210DE"}, map[string]string{"1": "34gb", "2": "67gb", "4": "135gb", "8": "269gb"})
}

// Lookup resolves a model by key or common alias (h100, H100-80GB, b300 ...).
func Lookup(name string) (*Model, error) {
	k := strings.ToUpper(strings.TrimSpace(name))
	for key, m := range Models {
		if k == key || strings.HasPrefix(k, key) || strings.EqualFold(name, m.ProductLabel) {
			return m, nil
		}
	}
	return nil, fmt.Errorf("unknown GPU type %q (supported: H100, H200, B200, B300)", name)
}

// Profile finds a MIG profile by name.
func (m *Model) Profile(name string) *MigProfile {
	for i := range m.Mig {
		if m.Mig[i].Name == name {
			return &m.Mig[i]
		}
	}
	return nil
}

// ValidateLayout checks that a set of MIG instances fits on one GPU.
func (m *Model) ValidateLayout(devs map[string]int) error {
	c, mem := 0, 0
	for name, n := range devs {
		p := m.Profile(name)
		if p == nil {
			return fmt.Errorf("MIG profile %s is not supported on %s", name, m.Name)
		}
		if n > p.Max {
			return fmt.Errorf("at most %d x %s fit on one %s", p.Max, name, m.Name)
		}
		c += p.Compute * n
		mem += p.MemSlices * n
	}
	if c > 7 || mem > 8 {
		return fmt.Errorf("MIG layout %v needs %d/7 compute and %d/8 memory slices", devs, c, mem)
	}
	return nil
}

// DriverAtLeast compares dotted driver versions.
func DriverAtLeast(have, want string) bool {
	h, w := splitVer(have), splitVer(want)
	for i := 0; i < 3; i++ {
		if h[i] != w[i] {
			return h[i] > w[i]
		}
	}
	return true
}

func splitVer(v string) [3]int {
	var out [3]int
	for i, p := range strings.SplitN(v, ".", 3) {
		fmt.Sscanf(p, "%d", &out[i])
	}
	return out
}

// CUDAForDriver returns the max CUDA version a driver branch supports.
func CUDAForDriver(v string) string {
	major := splitVer(v)[0]
	table := []struct {
		m int
		c string
	}{{595, "13.2"}, {590, "13.1"}, {580, "13.0"}, {575, "12.9"}, {570, "12.8"}, {560, "12.6"},
		{555, "12.5"}, {550, "12.4"}, {545, "12.3"}, {535, "12.2"}, {530, "12.1"}, {525, "12.0"}}
	for _, t := range table {
		if major >= t.m {
			return t.c
		}
	}
	return "11.8"
}
