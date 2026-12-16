package operands

import (
	"fmt"
	"os"
	"sort"
	"strings"

	"sigs.k8s.io/yaml"

	"gpusim/internal/hw"
)

// DPConfig is the k8s-device-plugin / GFD config file format (version v1).
type DPConfig struct {
	Version string `json:"version"`
	Flags   struct {
		MigStrategy     string `json:"migStrategy"`
		FailOnInitError *bool  `json:"failOnInitError"`
	} `json:"flags"`
	Sharing struct {
		TimeSlicing *Sharing `json:"timeSlicing"`
		MPS         *Sharing `json:"mps"`
	} `json:"sharing"`
}

// Sharing is a time-slicing or MPS block.
type Sharing struct {
	RenameByDefault            bool             `json:"renameByDefault"`
	FailRequestsGreaterThanOne bool             `json:"failRequestsGreaterThanOne"`
	Resources                  []SharedResource `json:"resources"`
}

// SharedResource replicates one resource.
type SharedResource struct {
	Name     string `json:"name"`
	Rename   string `json:"rename"`
	Replicas int    `json:"replicas"`
	Devices  any    `json:"devices"`
}

// LoadDPConfig reads CONFIG_FILE (if any) and merges the MIG_STRATEGY env.
func LoadDPConfig() (*DPConfig, string, error) {
	c := &DPConfig{}
	path := os.Getenv("CONFIG_FILE")
	if path != "" {
		if b, err := os.ReadFile(path); err == nil && len(strings.TrimSpace(string(b))) > 0 {
			if err := yaml.Unmarshal(b, c); err != nil {
				return nil, path, fmt.Errorf("unable to parse config file %s: %v", path, err)
			}
		}
	}
	if c.Flags.MigStrategy == "" {
		c.Flags.MigStrategy = envOr("MIG_STRATEGY", "none")
	}
	return c, path, nil
}

// SharingStrategy returns ("time-slicing"|"mps"|"none", block).
func (c *DPConfig) SharingStrategy() (string, *Sharing) {
	if c.Sharing.TimeSlicing != nil && len(c.Sharing.TimeSlicing.Resources) > 0 {
		return "time-slicing", c.Sharing.TimeSlicing
	}
	if c.Sharing.MPS != nil && len(c.Sharing.MPS.Resources) > 0 {
		return "mps", c.Sharing.MPS
	}
	return "none", nil
}

// Resource is one advertised extended resource.
type Resource struct {
	Name      string
	Devices   []hw.Device
	IDs       []string // device ids advertised to kubelet (replicas carry ::N)
	Replicas  int
	FailMulti bool
	Profile   string
	Strategy  string
}

// BuildResources maps hardware + config to the resources the plugin advertises.
func BuildResources(snap *hw.Snapshot, c *DPConfig) ([]*Resource, error) {
	devs := snap.Hardware.Devices(snap.Mig)
	byName := map[string]*Resource{}
	add := func(name string, d hw.Device) {
		r := byName[name]
		if r == nil {
			r = &Resource{Name: name, Replicas: 1}
			byName[name] = r
		}
		r.Devices = append(r.Devices, d)
	}
	strategy := c.Flags.MigStrategy
	migCount, fullCount := 0, 0
	profiles := map[string]bool{}
	for _, d := range devs {
		if d.MIG {
			migCount++
			profiles[d.Profile] = true
		} else {
			fullCount++
		}
	}
	switch strategy {
	case "single":
		if migCount > 0 {
			if fullCount > 0 || len(profiles) > 1 {
				return nil, fmt.Errorf("invalid MIG configuration for 'single' strategy: all GPUs must be MIG-enabled with a single, identical profile (found profiles %v and %d non-MIG GPU(s)); use migStrategy=mixed", keys(profiles), fullCount)
			}
			for _, d := range devs {
				add("nvidia.com/gpu", d)
			}
		} else {
			for _, d := range devs {
				add("nvidia.com/gpu", d)
			}
		}
	case "mixed":
		for _, d := range devs {
			if d.MIG {
				add("nvidia.com/mig-"+d.Profile, d)
			} else {
				add("nvidia.com/gpu", d)
			}
		}
	default: // none
		for _, d := range devs {
			if !d.MIG {
				add("nvidia.com/gpu", d)
			}
		}
	}
	strat, sh := c.SharingStrategy()
	if sh != nil {
		for _, sr := range sh.Resources {
			r := byName[sr.Name]
			if r == nil || sr.Replicas < 2 {
				continue
			}
			r.Replicas = sr.Replicas
			r.FailMulti = sh.FailRequestsGreaterThanOne
			r.Strategy = strat
			newName := sr.Rename
			if newName == "" && sh.RenameByDefault {
				newName = sr.Name + ".shared"
			}
			if newName != "" && newName != r.Name {
				delete(byName, r.Name)
				r.Name = newName
				byName[newName] = r
			}
		}
	}
	var out []*Resource
	for _, r := range byName {
		for _, d := range r.Devices {
			if r.Replicas > 1 {
				for i := 0; i < r.Replicas; i++ {
					r.IDs = append(r.IDs, fmt.Sprintf("%s::%d", d.UUID, i))
				}
			} else {
				r.IDs = append(r.IDs, d.UUID)
			}
		}
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

func keys(m map[string]bool) []string {
	var o []string
	for k := range m {
		o = append(o, k)
	}
	sort.Strings(o)
	return o
}

// StripReplica turns GPU-xxx::3 into GPU-xxx.
func StripReplica(id string) string {
	if i := strings.Index(id, "::"); i >= 0 {
		return id[:i]
	}
	return id
}
