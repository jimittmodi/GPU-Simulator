package operands

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"sigs.k8s.io/yaml"

	"gpusim/internal/api"
	"gpusim/internal/hw"
	"gpusim/internal/kube"
)

const (
	labelMigConfig = "nvidia.com/mig.config"
	labelMigState  = "nvidia.com/mig.config.state"
)

// MigPartedConfig is the mig-parted config file.
type MigPartedConfig struct {
	Version    string                      `json:"version"`
	MigConfigs map[string][]MigPartedEntry `json:"mig-configs"`
}

// MigPartedEntry is one device selector + layout.
type MigPartedEntry struct {
	DeviceFilter any            `json:"device-filter"`
	Devices      any            `json:"devices"`
	MigEnabled   bool           `json:"mig-enabled"`
	MigDevices   map[string]int `json:"mig-devices"`
}

func mmlog(format string, a ...any) {
	fmt.Printf("time=%q level=info msg=%q\n", time.Now().UTC().Format(time.RFC3339), fmt.Sprintf(format, a...))
}

func listOf(v any) []string {
	switch t := v.(type) {
	case nil:
		return nil
	case string:
		return []string{t}
	case []any:
		var o []string
		for _, x := range t {
			o = append(o, fmt.Sprint(x))
		}
		return o
	}
	return []string{fmt.Sprint(v)}
}

func loadMigParted() (*MigPartedConfig, string, error) {
	cands := []string{os.Getenv("CONFIG_FILE"), "/mig-parted-config/config.yaml", os.Getenv("DEFAULT_CONFIG_FILE")}
	if ents, _ := os.ReadDir("/mig-parted-config"); ents != nil {
		for _, e := range ents {
			if strings.HasSuffix(e.Name(), ".yaml") {
				cands = append(cands, filepath.Join("/mig-parted-config", e.Name()))
			}
		}
	}
	for _, p := range cands {
		if p == "" {
			continue
		}
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		c := &MigPartedConfig{}
		if err := yaml.Unmarshal(b, c); err != nil {
			return nil, p, err
		}
		return c, p, nil
	}
	return nil, "", fmt.Errorf("no mig-parted config file found under /mig-parted-config")
}

// MigManager implements `nvidia-mig-manager`.
func MigManager(args []string) int {
	node := os.Getenv("NODE_NAME")
	ns := envOr("POD_NAMESPACE", "gpu-operator")
	cs, err := kube.Client()
	if err != nil {
		fmt.Println("error:", err)
		return 1
	}
	dir := ""
	for dir == "" {
		if snap, err := hw.Load(""); err == nil {
			dir = snap.Dir
			if strings.HasPrefix(dir, hw.ContainerDir) { // read-only view; write via host root
				dir = "/host" + hw.HostDir
			}
		} else {
			mmlog("waiting for GPU hardware: %v", err)
			time.Sleep(5 * time.Second)
		}
	}
	mmlog("Waiting for change to '%s' label", labelMigConfig)
	lastFailed := ""
	for {
		n, err := kube.GetNode(cs, node)
		if err != nil {
			time.Sleep(5 * time.Second)
			continue
		}
		want := n.Labels[labelMigConfig]
		state := n.Labels[labelMigState]
		snap, _ := hw.Load(dir)
		applied := ""
		if snap != nil && snap.Mig != nil {
			applied = snap.Mig.Config
		}
		if want != lastFailed {
			lastFailed = ""
		}
		if want != "" && lastFailed == "" && (want != applied || (state != "success" && state != "failed")) {
			mmlog("Updating to MIG config: %s", want)
			if !reconfigure(cs, node, ns, dir, want) {
				lastFailed = want
			}
		}
		time.Sleep(3 * time.Second)
	}
}

var gpuClients = []string{"device-plugin", "gpu-feature-discovery", "dcgm-exporter", "dcgm", "nvsm"}

func setState(cs *kubernetes.Clientset, node, s string) {
	_ = kube.PatchNodeLabels(cs, node, map[string]*string{labelMigState: kube.S(s)})
	mmlog("Changing the '%s' node label to '%s'", labelMigState, s)
}

func reconfigure(cs *kubernetes.Clientset, node, ns, dir, want string) bool {
	setState(cs, node, "pending")
	snap, err := hw.Load(dir)
	if err != nil {
		mmlog("error: %v", err)
		setState(cs, node, "failed")
		return false
	}
	cfg, path, err := loadMigParted()
	if err != nil {
		mmlog("error: %v", err)
		setState(cs, node, "failed")
		return false
	}
	mmlog("Asserting that the requested configuration is present in the configuration file %s", path)
	entries, ok := cfg.MigConfigs[want]
	if !ok {
		mmlog("Error: selected mig-config '%s' not present in config file", want)
		setState(cs, node, "failed")
		return false
	}
	m := snap.Hardware.Model
	newState := &hw.MigState{Config: want, GPUs: map[int]hw.MigGPU{}}
	matched := 0
	for _, g := range snap.Hardware.GPUs {
		for _, e := range entries {
			if f := listOf(e.DeviceFilter); len(f) > 0 {
				hit := false
				for _, id := range f {
					if strings.EqualFold(id, m.DeviceID) {
						hit = true
					}
				}
				if !hit {
					continue
				}
			}
			if devs := listOf(e.Devices); len(devs) > 0 && devs[0] != "all" {
				hit := false
				for _, d := range devs {
					if d == strconv.Itoa(g.Index) {
						hit = true
					}
				}
				if !hit {
					continue
				}
			}
			matched++
			if !e.MigEnabled {
				newState.GPUs[g.Index] = hw.MigGPU{Enabled: false}
				break
			}
			if err := m.ValidateLayout(e.MigDevices); err != nil {
				mmlog("Error validating MIG config for GPU %d: %v", g.Index, err)
				setState(cs, node, "failed")
				return false
			}
			newState.GPUs[g.Index] = hw.BuildMigGPU(m, g.UUID, e.MigDevices)
			break
		}
	}
	if matched == 0 {
		mmlog("Error: mig-config '%s' has no entry that matches the GPUs on this node (%s, device ID %s)", want, m.Name, m.DeviceID)
		setState(cs, node, "failed")
		return false
	}
	mmlog("Selected MIG configuration:\n%s", describeMig(newState, m))
	if describeMig(newState, m) == describeMig(snap.Mig, m) {
		snap.Mig.Config = want
		_ = hw.SaveMig(dir, snap.Mig)
		mmlog("MIG configuration already applied")
		setState(cs, node, "success")
		return true
	}

	mmlog("Shutting down all GPU clients in Kubernetes by disabling their component-specific nodeSelector labels")
	n, _ := kube.GetNode(cs, node)
	paused := map[string]*string{}
	for _, c := range gpuClients {
		k := "nvidia.com/gpu.deploy." + c
		if n != nil && n.Labels[k] == "true" {
			paused[k] = kube.S("paused-for-mig-change")
		}
	}
	_ = kube.PatchNodeLabels(cs, node, paused)
	waitClientsGone(cs, node, ns)

	resumeAll := func() {
		resume := map[string]*string{}
		for k := range paused {
			resume[k] = kube.S("true")
		}
		_ = kube.PatchNodeLabels(cs, node, resume)
	}
	idxs := make([]int, 0, len(newState.GPUs))
	for idx := range newState.GPUs {
		idxs = append(idxs, idx)
	}
	sort.Ints(idxs)
	// Like the real driver: a GPU cannot change MIG mode or layout while a
	// workload still holds it ("In use by another client").
	if busy := gpusInUse(node, ns, snap.Mig, newState); len(busy) > 0 {
		for _, b := range busy {
			mmlog("Error: unable to reconfigure MIG on GPU %d: In use by another client (%s)", b.idx, strings.Join(b.pods, ", "))
		}
		mmlog("Restarting all GPU clients previously shutdown in Kubernetes by reenabling their component-specific nodeSelector labels")
		resumeAll()
		setState(cs, node, "failed")
		return false
	}
	mmlog("Applying the selected MIG config to the node")
	for _, idx := range idxs {
		g := newState.GPUs[idx]
		cur := snap.Mig.GPUs[idx]
		if cur.Enabled != g.Enabled {
			mmlog("Updating MIG mode on GPU %d: %v -> %v (GPU reset)", idx, cur.Enabled, g.Enabled)
		}
	}
	time.Sleep(scaled(6))
	if err := hw.SaveMig(dir, newState); err != nil {
		mmlog("error writing MIG state: %v", err)
	}
	// Refresh the NVML view now (the node agent would within ~2s), so NVIDIA's
	// real device plugin sees the new MIG devices as soon as it restarts.
	if s, err := hw.Load(dir); err == nil {
		_ = hw.WriteNVML(dir, s)
	}
	mmlog("Running nvidia-smi")
	mmlog("Restarting all GPU clients previously shutdown in Kubernetes by reenabling their component-specific nodeSelector labels")
	resume := map[string]*string{}
	for k := range paused {
		resume[k] = kube.S("true")
	}
	_ = kube.PatchNodeLabels(cs, node, resume)
	setState(cs, node, "success")
	mmlog("MIG configuration applied successfully")
	return true
}

func describeMig(s *hw.MigState, m *hw.Model) string {
	var sb strings.Builder
	for i := 0; i < 16; i++ {
		g, ok := s.GPUs[i]
		if !ok {
			g = hw.MigGPU{}
			if i >= 8 {
				continue
			}
		}
		if !g.Enabled {
			fmt.Fprintf(&sb, "  GPU %d: mig-enabled: false\n", i)
			continue
		}
		cnt := map[string]int{}
		for _, in := range g.Instances {
			cnt[in.Profile]++
		}
		fmt.Fprintf(&sb, "  GPU %d: mig-enabled: true, mig-devices: %v\n", i, cnt)
	}
	return sb.String()
}

func waitClientsGone(cs *kubernetes.Clientset, node, ns string) {
	for i := 0; i < 60; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		pods, err := cs.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{FieldSelector: "spec.nodeName=" + node})
		cancel()
		if err != nil {
			return
		}
		left := 0
		for _, p := range pods.Items {
			app := p.Labels["app"]
			if app == "nvidia-device-plugin-daemonset" || app == "gpu-feature-discovery" || app == "nvidia-dcgm-exporter" || app == "nvidia-dcgm" {
				left++
			}
		}
		if left == 0 {
			return
		}
		mmlog("Waiting for %d GPU client pod(s) to terminate", left)
		time.Sleep(2 * time.Second)
	}
}

type busyGPU struct {
	idx  int
	pods []string
}

// gpusInUse asks the controller which pods hold GPUs whose MIG setup changes.
func gpusInUse(node, opNS string, cur *hw.MigState, next *hw.MigState) []busyGPU {
	var st api.NodeState
	if err := api.Get("/api/v1/nodes/"+node, &st); err != nil {
		return nil // controller unreachable: don't block reconfiguration
	}
	var out []busyGPU
	for _, g := range st.GPUs {
		var c, n hw.MigGPU
		if cur != nil {
			c = cur.GPUs[g.Index]
		}
		if next != nil {
			n = next.GPUs[g.Index]
		}
		if reflect.DeepEqual(c, n) {
			continue
		}
		refs := append([]api.PodRef{}, g.Board.Pods...)
		for _, md := range g.MigDevices {
			refs = append(refs, md.Pods...)
		}
		seen := map[string]bool{}
		var pods []string
		for _, r := range refs {
			k := r.Namespace + "/" + r.Pod
			if r.Namespace == opNS || seen[k] {
				continue
			}
			seen[k] = true
			pods = append(pods, k)
		}
		if len(pods) > 0 {
			out = append(out, busyGPU{g.Index, pods})
		}
	}
	return out
}
