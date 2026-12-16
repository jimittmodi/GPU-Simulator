package operands

import (
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"gpusim/internal/hw"
	"gpusim/internal/kube"
)

// ConfigManager implements `config-manager`: it copies the config selected by
// the node label (e.g. nvidia.com/device-plugin.config) into place and
// signals the plugin when it changes.
func ConfigManager(args []string) int {
	node := os.Getenv("NODE_NAME")
	label := envOr("NODE_LABEL", "nvidia.com/device-plugin.config")
	src := envOr("CONFIG_FILE_SRCDIR", "/available-configs")
	dst := envOr("CONFIG_FILE_DST", "/config/config.yaml")
	oneshot := os.Getenv("ONESHOT") == "true"
	cs, err := kube.Client()
	if err != nil {
		fmt.Println("error:", err)
		return 1
	}
	last := "\x00"
	for {
		val := ""
		if n, err := kube.GetNode(cs, node); err == nil {
			val = n.Labels[label]
		}
		name := val
		if name == "" {
			name = os.Getenv("DEFAULT_CONFIG")
		}
		if name == "" {
			if ents, _ := os.ReadDir(src); len(ents) == 1 && strings.Contains(envOr("FALLBACK_STRATEGIES", "named,single"), "single") {
				name = ents[0].Name()
			}
		}
		if name != last {
			fmt.Printf("Updating to config: %q (node label %s=%q)\n", name, label, val)
			var data []byte
			if name != "" {
				data, err = os.ReadFile(filepath.Join(src, name))
				if err != nil {
					fmt.Printf("error: config %q not found in %s: %v\n", name, src, err)
					if oneshot {
						return 1
					}
				}
			}
			_ = os.MkdirAll(filepath.Dir(dst), 0o755)
			_ = os.WriteFile(dst, data, 0o644)
			fmt.Println("Successfully updated to config:", name)
			if last != "\x00" && os.Getenv("SEND_SIGNAL") == "true" {
				sig, _ := strconv.Atoi(envOr("SIGNAL", "1"))
				target := os.Getenv("PROCESS_TO_SIGNAL")
				pids := findByCmd(target)
				for _, p := range pids {
					_ = syscall.Kill(p, syscall.Signal(sig))
				}
				fmt.Printf("Sent restart signal to '%s' (%d process(es))\n", target, len(pids))
			}
			last = name
		}
		if oneshot {
			return 0
		}
		time.Sleep(5 * time.Second)
	}
}

func findByCmd(name string) []int {
	var out []int
	ents, _ := os.ReadDir("/proc")
	for _, e := range ents {
		pid, err := strconv.Atoi(e.Name())
		if err != nil || pid == os.Getpid() {
			continue
		}
		b, err := os.ReadFile(filepath.Join("/proc", e.Name(), "cmdline"))
		if err != nil || len(b) == 0 {
			continue
		}
		argv0 := strings.SplitN(string(b), "\x00", 2)[0]
		if filepath.Base(argv0) == name {
			out = append(out, pid)
		}
	}
	return out
}

// GFD implements `gpu-feature-discovery`: it writes NFD feature labels.
func GFD(args []string) int {
	out := "/etc/kubernetes/node-feature-discovery/features.d/gfd"
	interval, err := time.ParseDuration(envOr("GFD_SLEEP_INTERVAL", "60s"))
	if err != nil {
		interval = 60 * time.Second
	}
	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	term := make(chan os.Signal, 1)
	signal.Notify(term, syscall.SIGTERM, syscall.SIGINT)
	fmt.Println("Starting OS watcher.")
	for {
		labels, err := gfdLabels()
		if err != nil {
			fmt.Println("error:", err)
			if os.Getenv("GFD_FAIL_ON_INIT_ERROR") == "true" {
				time.Sleep(5 * time.Second)
				return 1
			}
		} else {
			var ks []string
			for k := range labels {
				ks = append(ks, k)
			}
			sort.Strings(ks)
			var sb strings.Builder
			for _, k := range ks {
				fmt.Fprintf(&sb, "%s=%s\n", k, labels[k])
			}
			_ = os.MkdirAll(filepath.Dir(out), 0o755)
			if err := os.WriteFile(out+".tmp", []byte(sb.String()), 0o644); err == nil {
				_ = os.Rename(out+".tmp", out)
			}
			fmt.Printf("Writing labels to output file %s\n", out)
			fmt.Print(sb.String())
		}
		select {
		case <-hup:
			fmt.Println("Received SIGHUP, restarting.")
		case <-term:
			_ = os.Remove(out)
			return 0
		case <-time.After(interval):
		}
	}
}

func gfdLabels() (map[string]string, error) {
	snap, err := hw.Load("")
	if err != nil {
		return nil, err
	}
	if snap.Driver == nil {
		return nil, fmt.Errorf("failed to initialize NVML: Driver Not Loaded")
	}
	cfg, _, err := LoadDPConfig()
	if err != nil {
		return nil, err
	}
	m := snap.Hardware.Model
	l := map[string]string{}
	dv := strings.Split(snap.Driver.Version, ".")
	for len(dv) < 3 {
		dv = append(dv, "0")
	}
	cv := strings.Split(snap.Driver.CUDA, ".")
	l["nvidia.com/cuda.driver-version.full"] = snap.Driver.Version
	l["nvidia.com/cuda.driver-version.major"] = dv[0]
	l["nvidia.com/cuda.driver-version.minor"] = dv[1]
	l["nvidia.com/cuda.driver-version.revision"] = dv[2]
	l["nvidia.com/cuda.driver.major"] = dv[0]
	l["nvidia.com/cuda.driver.minor"] = dv[1]
	l["nvidia.com/cuda.driver.rev"] = dv[2]
	l["nvidia.com/cuda.runtime-version.full"] = snap.Driver.CUDA
	l["nvidia.com/cuda.runtime-version.major"] = cv[0]
	l["nvidia.com/cuda.runtime-version.minor"] = cv[1]
	l["nvidia.com/cuda.runtime.major"] = cv[0]
	l["nvidia.com/cuda.runtime.minor"] = cv[1]
	l["nvidia.com/gfd.timestamp"] = strconv.FormatInt(time.Now().Unix(), 10)
	l["nvidia.com/gpu.compute.major"] = strconv.Itoa(m.CCMajor)
	l["nvidia.com/gpu.compute.minor"] = strconv.Itoa(m.CCMinor)
	l["nvidia.com/gpu.family"] = m.Family
	l["nvidia.com/gpu.machine"] = "gpusim-" + strings.ToLower(m.Key) + "-hgx"
	l["nvidia.com/gpu.mode"] = "compute"
	l["nvidia.com/mig.capable"] = "true"
	l["nvidia.com/mps.capable"] = "false"
	l["nvidia.com/vgpu.present"] = "false"
	l["nvidia.com/gpu.clique"] = fmt.Sprintf("gpusim-%s.0", strings.ToLower(m.Key))

	strategy := cfg.Flags.MigStrategy
	l["nvidia.com/mig.strategy"] = strategy
	shareStrategy, sh := cfg.SharingStrategy()
	replicas := 1
	if sh != nil {
		for _, r := range sh.Resources {
			if r.Name == "nvidia.com/gpu" && r.Replicas > 1 {
				replicas = r.Replicas
			}
		}
	}
	l["nvidia.com/gpu.sharing-strategy"] = shareStrategy
	if shareStrategy == "mps" {
		l["nvidia.com/mps.capable"] = "true"
	}
	devs := snap.Hardware.Devices(snap.Mig)
	product := m.ProductLabel
	full := 0
	migByProfile := map[string][]hw.Device{}
	for _, d := range devs {
		if d.MIG {
			migByProfile[d.Profile] = append(migByProfile[d.Profile], d)
		} else {
			full++
		}
	}
	l["nvidia.com/gpu.count"] = strconv.Itoa(len(snap.Hardware.GPUs))
	l["nvidia.com/gpu.memory"] = strconv.Itoa(m.MemoryMiB)
	l["nvidia.com/gpu.multiprocessors"] = strconv.Itoa(m.SMs)
	l["nvidia.com/gpu.replicas"] = strconv.Itoa(replicas)
	if strategy == "single" && len(migByProfile) == 1 && full == 0 {
		for prof, ds := range migByProfile {
			p := m.Profile(prof)
			product = m.ProductLabel + "-MIG-" + prof
			l["nvidia.com/gpu.count"] = strconv.Itoa(len(ds))
			l["nvidia.com/gpu.memory"] = strconv.Itoa(p.MemoryMiB)
			l["nvidia.com/gpu.multiprocessors"] = strconv.Itoa(p.SMs)
			l["nvidia.com/gpu.slices.gi"] = strconv.Itoa(p.Compute)
			l["nvidia.com/gpu.slices.ci"] = strconv.Itoa(p.Compute)
			l["nvidia.com/gpu.engines.copy"] = strconv.Itoa(p.CopyEngine)
			l["nvidia.com/gpu.engines.decoder"] = strconv.Itoa(p.Decoders)
			l["nvidia.com/gpu.engines.encoder"] = "0"
			l["nvidia.com/gpu.engines.jpeg"] = strconv.Itoa(p.Compute / 7)
			l["nvidia.com/gpu.engines.ofa"] = strconv.Itoa(p.Compute / 7)
		}
	}
	if strategy == "mixed" {
		for prof, ds := range migByProfile {
			p := m.Profile(prof)
			pre := "nvidia.com/mig-" + prof
			l[pre+".count"] = strconv.Itoa(len(ds))
			l[pre+".memory"] = strconv.Itoa(p.MemoryMiB)
			l[pre+".multiprocessors"] = strconv.Itoa(p.SMs)
			l[pre+".slices.gi"] = strconv.Itoa(p.Compute)
			l[pre+".slices.ci"] = strconv.Itoa(p.Compute)
			l[pre+".engines.copy"] = strconv.Itoa(p.CopyEngine)
			l[pre+".engines.decoder"] = strconv.Itoa(p.Decoders)
			l[pre+".engines.encoder"] = "0"
			l[pre+".engines.jpeg"] = strconv.Itoa(p.Compute / 7)
			l[pre+".engines.ofa"] = strconv.Itoa(p.Compute / 7)
			l[pre+".replicas"] = strconv.Itoa(replicas)
			l[pre+".sharing-strategy"] = shareStrategy
		}
	}
	if replicas > 1 {
		rename := sh.RenameByDefault
		for _, r := range sh.Resources {
			if r.Name == "nvidia.com/gpu" && r.Rename != "" {
				rename = true
			}
		}
		if !rename {
			product += "-SHARED"
		}
	}
	l["nvidia.com/gpu.product"] = product
	return l, nil
}
