// Package smi is a faithful-looking nvidia-smi backed by the simulator.
package smi

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"gpusim/internal/api"
	"gpusim/internal/hw"
)

type view struct {
	st        *api.NodeState
	container bool
	memLimit  int
	pod       string
}

const driverFail = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.\n"

func load() (*view, int) {
	snap, err := hw.Load("")
	if err != nil || snap.Driver == nil {
		fmt.Print(driverFail)
		return nil, 9
	}
	node := os.Getenv("GPUSIM_NODE")
	if node == "" {
		node = snap.Hardware.Node
	}
	st := &api.NodeState{}
	if err := api.Get("/api/v1/nodes/"+node, st); err != nil || len(st.GPUs) == 0 {
		st = api.IdleState(snap)
	}
	if st.Driver == nil {
		st.Driver = snap.Driver
	}
	v := &view{st: st, container: snap.Dir == hw.ContainerDir}
	v.memLimit, _ = strconv.Atoi(os.Getenv("GPUSIM_GPU_MEMORY_MIB"))
	v.pod, _ = os.Hostname()

	vis := map[string]bool{}
	for _, e := range os.Environ() {
		k, val, _ := strings.Cut(e, "=")
		if k == "GPUSIM_VISIBLE_DEVICES" || (k == "NVIDIA_VISIBLE_DEVICES" && val != "all" && val != "void" && val != "none") {
			for _, u := range strings.Split(val, ",") {
				if u = strings.TrimSpace(u); u != "" {
					vis[u] = true
				}
			}
		}
		if strings.HasPrefix(k, "GPUSIM_DEVICE_") {
			vis[val] = true
		}
	}
	if v.container && len(vis) == 0 && os.Getenv("NVIDIA_VISIBLE_DEVICES") != "all" {
		// NVIDIA's device plugin (CDI): the container holds /dev/nvidiaN of its
		// GPUs and, for MIG devices, /dev/nvidia-caps nodes of their instances
		migGI := map[[2]int]bool{}
		if ents, err := os.ReadDir("/dev/nvidia-caps"); err == nil {
			for _, e := range ents {
				if m, err := strconv.Atoi(strings.TrimPrefix(e.Name(), "nvidia-cap")); err == nil {
					if g, gi, ok := hw.MigGIFromMinor(m); ok {
						migGI[[2]int{g, gi}] = true
					}
				}
			}
		}
		for _, g := range st.GPUs {
			if _, err := os.Stat(fmt.Sprintf("/dev/nvidia%d", g.Index)); err != nil {
				continue
			}
			if len(g.MigDevices) == 0 {
				vis[g.UUID] = true
			}
			for _, md := range g.MigDevices {
				if migGI[[2]int{g.Index, md.GI}] {
					vis[md.UUID] = true
				}
			}
		}
	}
	if v.container && len(vis) == 0 && os.Getenv("NVIDIA_VISIBLE_DEVICES") != "all" {
		fmt.Println("No devices were found")
		return nil, 6
	}
	if len(vis) > 0 {
		var gpus []api.GPUState
		for _, g := range st.GPUs {
			if vis[g.UUID] {
				gpus = append(gpus, g)
				continue
			}
			var keep []api.DeviceState
			for _, md := range g.MigDevices {
				if vis[md.UUID] {
					keep = append(keep, md)
				}
			}
			if len(keep) > 0 {
				g.MigDevices = keep
				gpus = append(gpus, g)
			}
		}
		if v.container {
			for i := range gpus {
				gpus[i].Index = i
			}
		}
		st.GPUs = gpus
		if len(gpus) == 0 {
			fmt.Println("No devices were found")
			return nil, 6
		}
	}
	if v.container {
		// a container only sees its own processes
		for i := range st.GPUs {
			g := &st.GPUs[i]
			g.Board.Processes = v.ownProcs(g.Board.Processes)
			for j := range g.MigDevices {
				g.MigDevices[j].Processes = v.ownProcs(g.MigDevices[j].Processes)
			}
			if v.memLimit > 0 {
				used := 0
				for _, p := range g.Board.Processes {
					used += p.MemoryMiB
				}
				g.Board.MemoryMiB = v.memLimit
				g.Board.MemoryUsedMiB = used
			}
		}
	}
	return v, 0
}

func (v *view) ownProcs(ps []api.GPUProcess) []api.GPUProcess {
	var out []api.GPUProcess
	for _, p := range ps {
		if p.Pod == v.pod {
			out = append(out, p)
		}
	}
	return out
}

// Main is the nvidia-smi entry point.
func Main(args []string) int {
	if len(args) > 0 {
		switch args[0] {
		case "--version":
			v, code := load()
			if v == nil {
				return code
			}
			fmt.Printf("NVIDIA-SMI version  : %s\nNVML version        : %s\nDRIVER version      : %s\nCUDA Version        : %s\n",
				v.st.Driver.Version, strings.SplitN(v.st.Driver.Version, ".", 2)[0]+"."+strings.SplitN(v.st.Driver.Version, ".", 2)[1], v.st.Driver.Version, v.st.Driver.CUDA)
			return 0
		case "-h", "--help":
			fmt.Println("NVIDIA System Management Interface -- v (gpusim)\n\nSupported: (no args), -L, -q, -i <idx>, --query-gpu=..., --query-compute-apps=..., --format=csv[,noheader][,nounits], -l <sec>, mig -lgip|-lgi|-lci, topo -m, dmon [-c N]")
			return 0
		case "mig":
			return migCmd(args[1:])
		case "topo":
			return topo(args[1:])
		case "dmon":
			return dmon(args[1:])
		}
	}
	var query, appsQuery, format string
	list, detail := false, false
	loop := 0
	idx := -1
	for i := 0; i < len(args); i++ {
		a := args[i]
		next := func() string {
			if i+1 < len(args) {
				i++
				return args[i]
			}
			return ""
		}
		switch {
		case a == "-L" || a == "--list-gpus":
			list = true
		case a == "-q" || a == "--query":
			detail = true
		case strings.HasPrefix(a, "--query-gpu="):
			query = strings.TrimPrefix(a, "--query-gpu=")
		case a == "--query-gpu":
			query = next()
		case strings.HasPrefix(a, "--query-compute-apps="):
			appsQuery = strings.TrimPrefix(a, "--query-compute-apps=")
		case strings.HasPrefix(a, "--format="):
			format = strings.TrimPrefix(a, "--format=")
		case a == "--format":
			format = next()
		case a == "-i" || a == "--id":
			idx, _ = strconv.Atoi(next())
		case strings.HasPrefix(a, "--id="):
			idx, _ = strconv.Atoi(strings.TrimPrefix(a, "--id="))
		case a == "-l" || a == "--loop":
			loop, _ = strconv.Atoi(next())
			if loop <= 0 {
				loop = 5
			}
		case strings.HasPrefix(a, "--loop="):
			loop, _ = strconv.Atoi(strings.TrimPrefix(a, "--loop="))
		}
	}
	for {
		v, code := load()
		if v == nil {
			return code
		}
		if idx >= 0 {
			var g []api.GPUState
			for _, x := range v.st.GPUs {
				if x.Index == idx {
					g = append(g, x)
				}
			}
			if len(g) == 0 {
				fmt.Printf("No devices were found for id %d\n", idx)
				return 6
			}
			v.st.GPUs = g
		}
		switch {
		case list:
			printList(v)
		case query != "":
			if c := printQuery(v, query, format); c != 0 {
				return c
			}
		case appsQuery != "":
			printApps(v, appsQuery, format)
		case detail:
			printDetail(v)
		default:
			printTable(v)
		}
		if loop <= 0 {
			return 0
		}
		time.Sleep(time.Duration(loop) * time.Second)
	}
}

func printList(v *view) {
	for _, g := range v.st.GPUs {
		fmt.Printf("GPU %d: %s (UUID: %s)\n", g.Index, v.st.Model.Name, g.UUID)
		for i, md := range g.MigDevices {
			fmt.Printf("  MIG %-11s Device %2d: (UUID: %s)\n", md.Profile, i, md.UUID)
		}
	}
}

func boolOnOff(b bool) string {
	if b {
		return "Enabled"
	}
	return "Disabled"
}

func printTable(v *view) {
	st := v.st
	m := st.Model
	line := "+-----------------------------------------------------------------------------------------+"
	sep := "+-----------------------------------------+------------------------+----------------------+"
	fmt.Println(time.Now().Format("Mon Jan _2 15:04:05 2006") + "       ")
	fmt.Println(line)
	fmt.Printf("| NVIDIA-SMI %-22s Driver Version: %-15s CUDA Version: %-7s |\n", st.Driver.Version, st.Driver.Version, st.Driver.CUDA)
	fmt.Println(sep)
	fmt.Println("| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |")
	fmt.Println("| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |")
	fmt.Println("|                                         |                        |               MIG M. |")
	fmt.Println("|=========================================+========================+======================|")
	anyMig := false
	for i, g := range st.GPUs {
		b := g.Board
		name := m.Name
		if len(name) > 29 {
			name = name[:29]
		}
		fmt.Printf("| %3d  %-30s On  | %18s Off | %20s |\n", g.Index, name, g.PCIBusID, "0")
		util := fmt.Sprintf("%d%%", int(b.Util+0.5))
		if g.MigEnabled {
			util = "N/A"
			anyMig = true
		}
		mem := fmt.Sprintf("%dMiB / %dMiB", b.MemoryUsedMiB, b.MemoryMiB)
		fmt.Printf("| N/A  %3dC    %-2s %23s | %22s | %7s      Default |\n", int(b.TempC), b.PState,
			fmt.Sprintf("%4dW / %4dW", int(b.PowerW), m.TDPWatts), mem, util)
		fmt.Printf("|                                         |                        | %20s |\n", boolOnOff(g.MigEnabled))
		if i == len(st.GPUs)-1 {
			fmt.Println(sep)
		} else {
			fmt.Println("+-----------------------------------------+------------------------+----------------------+")
		}
	}
	if anyMig {
		fmt.Println()
		fmt.Println(line)
		fmt.Println("| MIG devices:                                                                            |")
		fmt.Println("+------------------+----------------------------------+-----------+-----------------------+")
		fmt.Println("| GPU  GI  CI  MIG |                     Memory-Usage |        Vol|        Shared         |")
		fmt.Println("|      ID  ID  Dev |                       BAR1-Usage | SM     Unc| CE ENC  DEC  OFA  JPG |")
		fmt.Println("|                  |                                  |        ECC|                       |")
		fmt.Println("|==================+==================================+===========+=======================|")
		for _, g := range st.GPUs {
			for j, md := range g.MigDevices {
				p := m.Profile(md.Profile)
				ce, dec, ofa := 1, 0, 0
				if p != nil {
					ce, dec = p.CopyEngine, p.Decoders
					if p.Compute == 7 {
						ofa = 1
					}
				}
				fmt.Printf("| %3d %3d %3d %3d  | %32s | %3d    0  | %2d   0  %3d  %3d  %3d |\n", g.Index, md.GI, md.CI, j,
					fmt.Sprintf("%dMiB / %dMiB", md.MemoryUsedMiB, md.MemoryMiB), md.SMs, ce, dec, ofa, dec)
				fmt.Printf("|                  | %32s |           |                       |\n", fmt.Sprintf("0MiB / %dMiB", 32767*md.Compute/7+1))
				fmt.Println("+------------------+----------------------------------+-----------+-----------------------+")
			}
		}
	}
	fmt.Println()
	fmt.Println(line)
	fmt.Println("| Processes:                                                                              |")
	fmt.Println("|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |")
	fmt.Println("|        ID   ID                                                               Usage      |")
	fmt.Println("|=========================================================================================|")
	n := 0
	for _, g := range st.GPUs {
		procs := append([]api.GPUProcess{}, g.Board.Processes...)
		for _, md := range g.MigDevices {
			procs = append(procs, md.Processes...)
		}
		sort.Slice(procs, func(i, j int) bool { return procs[i].PID < procs[j].PID })
		for _, p := range procs {
			gi, ci := "N/A", "N/A"
			if g.MigEnabled {
				gi, ci = strconv.Itoa(p.GI), strconv.Itoa(p.CI)
			}
			name := p.Name
			if len(name) > 33 {
				name = "..." + name[len(name)-30:]
			}
			fmt.Printf("|  %3d  %4s %4s %16d %6s   %-33s %8dMiB |\n", g.Index, gi, ci, p.PID, p.Type, name, p.MemoryMiB)
			n++
		}
	}
	if n == 0 {
		fmt.Println("|  No running processes found                                                             |")
	}
	fmt.Println(line)
}

// ---------------------------------------------------------------------------

type field struct {
	header string
	unit   string
	get    func(v *view, g api.GPUState) string
}

func fields() map[string]field {
	b := func(f func(v *view, g api.GPUState) string) func(v *view, g api.GPUState) string { return f }
	mem := func(sel func(g api.GPUState) int) func(v *view, g api.GPUState) string {
		return func(v *view, g api.GPUState) string { return strconv.Itoa(sel(g)) }
	}
	return map[string]field{
		"index":                {"index", "", b(func(v *view, g api.GPUState) string { return strconv.Itoa(g.Index) })},
		"name":                 {"name", "", b(func(v *view, g api.GPUState) string { return v.st.Model.Name })},
		"gpu_name":             {"name", "", b(func(v *view, g api.GPUState) string { return v.st.Model.Name })},
		"uuid":                 {"uuid", "", b(func(v *view, g api.GPUState) string { return g.UUID })},
		"gpu_uuid":             {"uuid", "", b(func(v *view, g api.GPUState) string { return g.UUID })},
		"serial":               {"serial", "", b(func(v *view, g api.GPUState) string { return g.Serial })},
		"pci.bus_id":           {"pci.bus_id", "", b(func(v *view, g api.GPUState) string { return g.PCIBusID })},
		"gpu_bus_id":           {"pci.bus_id", "", b(func(v *view, g api.GPUState) string { return g.PCIBusID })},
		"pci.device_id":        {"pci.device_id", "", b(func(v *view, g api.GPUState) string { return v.st.Model.DeviceID })},
		"driver_version":       {"driver_version", "", b(func(v *view, g api.GPUState) string { return v.st.Driver.Version })},
		"vbios_version":        {"vbios_version", "", b(func(v *view, g api.GPUState) string { return g.VBIOS })},
		"count":                {"count", "", b(func(v *view, g api.GPUState) string { return strconv.Itoa(len(v.st.GPUs)) })},
		"memory.total":         {"memory.total", "MiB", mem(func(g api.GPUState) int { return g.Board.MemoryMiB })},
		"memory.used":          {"memory.used", "MiB", mem(func(g api.GPUState) int { return g.Board.MemoryUsedMiB })},
		"memory.free":          {"memory.free", "MiB", mem(func(g api.GPUState) int { return g.Board.MemoryMiB - g.Board.MemoryUsedMiB })},
		"memory.reserved":      {"memory.reserved", "MiB", mem(func(g api.GPUState) int { return 0 })},
		"utilization.gpu":      {"utilization.gpu", "%", b(func(v *view, g api.GPUState) string { return na(g.MigEnabled, int(g.Board.Util+0.5)) })},
		"utilization.memory":   {"utilization.memory", "%", b(func(v *view, g api.GPUState) string { return na(g.MigEnabled, int(g.Board.MemUtil+0.5)) })},
		"temperature.gpu":      {"temperature.gpu", "", b(func(v *view, g api.GPUState) string { return strconv.Itoa(int(g.Board.TempC)) })},
		"temperature.memory":   {"temperature.memory", "", b(func(v *view, g api.GPUState) string { return strconv.Itoa(int(g.Board.MemTempC)) })},
		"power.draw":           {"power.draw", "W", b(func(v *view, g api.GPUState) string { return fmt.Sprintf("%.2f", g.Board.PowerW) })},
		"power.limit":          {"power.limit", "W", b(func(v *view, g api.GPUState) string { return fmt.Sprintf("%.2f", float64(v.st.Model.TDPWatts)) })},
		"enforced.power.limit": {"enforced.power.limit", "W", b(func(v *view, g api.GPUState) string { return fmt.Sprintf("%.2f", float64(v.st.Model.TDPWatts)) })},
		"clocks.sm":            {"clocks.current.sm", "MHz", b(func(v *view, g api.GPUState) string { return strconv.Itoa(g.Board.SMClock) })},
		"clocks.current.sm":    {"clocks.current.sm", "MHz", b(func(v *view, g api.GPUState) string { return strconv.Itoa(g.Board.SMClock) })},
		"clocks.mem":           {"clocks.current.memory", "MHz", b(func(v *view, g api.GPUState) string { return strconv.Itoa(g.Board.MemClock) })},
		"clocks.max.sm":        {"clocks.max.sm", "MHz", b(func(v *view, g api.GPUState) string { return strconv.Itoa(v.st.Model.MaxSMClock) })},
		"pstate":               {"pstate", "", b(func(v *view, g api.GPUState) string { return g.Board.PState })},
		"fan.speed":            {"fan.speed", "%", b(func(v *view, g api.GPUState) string { return "[N/A]" })},
		"mig.mode.current":     {"mig.mode.current", "", b(func(v *view, g api.GPUState) string { return boolOnOff(g.MigEnabled) })},
		"mig.mode.pending":     {"mig.mode.pending", "", b(func(v *view, g api.GPUState) string { return boolOnOff(g.MigEnabled) })},
		"compute_cap": {"compute_cap", "", b(func(v *view, g api.GPUState) string {
			return fmt.Sprintf("%d.%d", v.st.Model.CCMajor, v.st.Model.CCMinor)
		})},
		"compute_mode":                          {"compute_mode", "", b(func(v *view, g api.GPUState) string { return "Default" })},
		"persistence_mode":                      {"persistence_mode", "", b(func(v *view, g api.GPUState) string { return "Enabled" })},
		"ecc.errors.uncorrected.volatile.total": {"ecc.errors.uncorrected.volatile.total", "", b(func(v *view, g api.GPUState) string { return "0" })},
	}
}

func na(isMig bool, v int) string {
	if isMig {
		return "[N/A]"
	}
	return strconv.Itoa(v)
}

func printQuery(v *view, q, format string) int {
	fs := fields()
	noheader := strings.Contains(format, "noheader")
	nounits := strings.Contains(format, "nounits")
	names := strings.Split(q, ",")
	var hdr []string
	for _, n := range names {
		n = strings.TrimSpace(n)
		f, ok := fs[n]
		if !ok {
			fmt.Printf("Field \"%s\" is not a valid field to query.\n", n)
			return 2
		}
		h := f.header
		if f.unit != "" {
			h += " [" + f.unit + "]"
		}
		hdr = append(hdr, h)
	}
	if !noheader {
		fmt.Println(strings.Join(hdr, ", "))
	}
	for _, g := range v.st.GPUs {
		var row []string
		for _, n := range names {
			f := fs[strings.TrimSpace(n)]
			val := f.get(v, g)
			if f.unit != "" && !nounits && !strings.HasPrefix(val, "[") {
				val += " " + f.unit
			}
			row = append(row, val)
		}
		fmt.Println(strings.Join(row, ", "))
	}
	return 0
}

func printApps(v *view, q, format string) {
	names := strings.Split(q, ",")
	nounits := strings.Contains(format, "nounits")
	if !strings.Contains(format, "noheader") {
		var h []string
		for _, n := range names {
			n = strings.TrimSpace(n)
			if n == "used_memory" || n == "used_gpu_memory" {
				n = "used_gpu_memory [MiB]"
			}
			h = append(h, n)
		}
		fmt.Println(strings.Join(h, ", "))
	}
	for _, g := range v.st.GPUs {
		procs := append([]api.GPUProcess{}, g.Board.Processes...)
		for _, md := range g.MigDevices {
			procs = append(procs, md.Processes...)
		}
		for _, p := range procs {
			var row []string
			for _, n := range names {
				switch strings.TrimSpace(n) {
				case "pid":
					row = append(row, strconv.Itoa(p.PID))
				case "process_name", "name":
					row = append(row, p.Name)
				case "used_memory", "used_gpu_memory":
					s := strconv.Itoa(p.MemoryMiB)
					if !nounits {
						s += " MiB"
					}
					row = append(row, s)
				case "gpu_uuid":
					row = append(row, g.UUID)
				case "gpu_bus_id":
					row = append(row, g.PCIBusID)
				case "gpu_name":
					row = append(row, v.st.Model.Name)
				default:
					row = append(row, "[N/A]")
				}
			}
			fmt.Println(strings.Join(row, ", "))
		}
	}
}

func printDetail(v *view) {
	st := v.st
	m := st.Model
	fmt.Printf("\n==============NVSMI LOG==============\n\n")
	fmt.Printf("Timestamp                                 : %s\n", time.Now().Format("Mon Jan _2 15:04:05 2006"))
	fmt.Printf("Driver Version                            : %s\n", st.Driver.Version)
	fmt.Printf("CUDA Version                              : %s\n\n", st.Driver.CUDA)
	fmt.Printf("Attached GPUs                             : %d\n", len(st.GPUs))
	for _, g := range st.GPUs {
		b := g.Board
		fmt.Printf("GPU %s\n", g.PCIBusID)
		kv := func(k string, val any) { fmt.Printf("    %-42s: %v\n", k, val) }
		kv("Product Name", m.Name)
		kv("Product Brand", "NVIDIA")
		kv("Product Architecture", m.Arch)
		kv("Persistence Mode", "Enabled")
		fmt.Printf("    MIG Mode\n        %-38s: %s\n        %-38s: %s\n", "Current", boolOnOff(g.MigEnabled), "Pending", boolOnOff(g.MigEnabled))
		if g.MigEnabled {
			fmt.Printf("    MIG Devices\n")
			for _, md := range g.MigDevices {
				fmt.Printf("        MIG Device\n            %-34s: %d\n            %-34s: %d\n            %-34s: %s\n            %-34s: %d MiB\n            %-34s: %d MiB\n",
					"GPU Instance ID", md.GI, "Compute Instance ID", md.CI, "Profile", md.Profile, "FB Memory Usage Total", md.MemoryMiB, "FB Memory Usage Used", md.MemoryUsedMiB)
			}
		}
		kv("Serial Number", g.Serial)
		kv("GPU UUID", g.UUID)
		kv("Minor Number", g.Minor)
		kv("VBIOS Version", g.VBIOS)
		kv("GPU Part Number", "699-2G520-0200-"+strings.ToUpper(m.Key[:1])+"00")
		fmt.Printf("    PCI\n        %-38s: %s\n        %-38s: %s\n", "Bus Id", g.PCIBusID, "Device Id", m.DeviceID)
		fmt.Printf("    FB Memory Usage\n        %-38s: %d MiB\n        %-38s: %d MiB\n        %-38s: %d MiB\n        %-38s: %d MiB\n",
			"Total", b.MemoryMiB, "Reserved", 0, "Used", b.MemoryUsedMiB, "Free", b.MemoryMiB-b.MemoryUsedMiB)
		fmt.Printf("    Compute Mode                              : Default\n")
		fmt.Printf("    Utilization\n        %-38s: %s\n        %-38s: %s\n", "Gpu", pct(g.MigEnabled, b.Util), "Memory", pct(g.MigEnabled, b.MemUtil))
		fmt.Printf("    Temperature\n        %-38s: %d C\n        %-38s: %d C\n", "GPU Current Temp", int(b.TempC), "Memory Current Temp", int(b.MemTempC))
		fmt.Printf("    GPU Power Readings\n        %-38s: %.2f W\n        %-38s: %.2f W\n", "Instantaneous Power Draw", b.PowerW, "Current Power Limit", float64(m.TDPWatts))
		fmt.Printf("    Clocks\n        %-38s: %d MHz\n        %-38s: %d MHz\n", "SM", b.SMClock, "Memory", b.MemClock)
		fmt.Printf("    Max Clocks\n        %-38s: %d MHz\n", "SM", m.MaxSMClock)
		fmt.Printf("    Fabric\n        %-38s: Completed\n        %-38s: Success\n        %-38s: %s\n", "State", "Status", "Interconnect", m.NVLink)
		fmt.Printf("    Processes                                 : ")
		if len(b.Processes) == 0 {
			fmt.Println("None")
		} else {
			fmt.Println()
			for _, p := range b.Processes {
				fmt.Printf("        Process ID                            : %d\n            Type                              : %s\n            Name                              : %s\n            Used GPU Memory                   : %d MiB\n", p.PID, p.Type, p.Name, p.MemoryMiB)
			}
		}
		fmt.Println()
	}
}

func pct(isMig bool, v float64) string {
	if isMig {
		return "N/A"
	}
	return fmt.Sprintf("%d %%", int(v+0.5))
}

func migCmd(args []string) int {
	v, code := load()
	if v == nil {
		return code
	}
	m := v.st.Model
	op := ""
	if len(args) > 0 {
		op = args[0]
	}
	switch op {
	case "-lgip", "--list-gpu-instance-profiles":
		fmt.Println("+-------------------------------------------------------------------------------+")
		fmt.Println("| GPU instance profiles:                                                        |")
		fmt.Println("| GPU   Name               ID    Instances   Memory     P2P    SM    DEC   ENC   |")
		fmt.Println("|                                Free/Total   GiB              CE    JPEG  OFA   |")
		fmt.Println("|===============================================================================|")
		for _, g := range v.st.GPUs {
			if !g.MigEnabled {
				continue
			}
			used := map[string]int{}
			slices := 0
			for _, md := range g.MigDevices {
				used[md.Profile]++
				slices += md.Compute
			}
			for _, p := range m.Mig {
				free := p.Max - used[p.Name]
				if (7-slices)/p.Compute < free {
					free = (7 - slices) / p.Compute
				}
				if free < 0 {
					free = 0
				}
				fmt.Printf("| %3d  MIG %-14s %3d     %d/%-6d %6.2f     No    %3d    %2d    0     |\n", g.Index, p.Name, p.ID, free, p.Max, float64(p.MemoryMiB)/1024, p.SMs, p.Decoders)
				fmt.Printf("|                                                     %2d    %d     %d     |\n", p.CopyEngine, p.Compute/7, p.Compute/7)
				fmt.Println("+-------------------------------------------------------------------------------+")
			}
		}
		if !anyMig(v) {
			fmt.Println("No MIG-enabled devices found.")
		}
	case "-lgi", "--list-gpu-instances":
		if !anyMig(v) {
			fmt.Println("No MIG-enabled devices found.")
			return 6
		}
		fmt.Println("+-------------------------------------------------------+")
		fmt.Println("| GPU instances:                                        |")
		fmt.Println("| GPU   Name             Profile  Instance   Placement  |")
		fmt.Println("|                          ID       ID       Start:Size |")
		fmt.Println("|=======================================================|")
		for _, g := range v.st.GPUs {
			for _, md := range g.MigDevices {
				p := m.Profile(md.Profile)
				fmt.Printf("| %3d  MIG %-12s %4d %8d %10s |\n", g.Index, md.Profile, p.ID, md.GI, fmt.Sprintf("%d:%d", md.GI-1, p.MemSlices))
				fmt.Println("+-------------------------------------------------------+")
			}
		}
	case "-lci", "--list-compute-instances":
		if !anyMig(v) {
			fmt.Println("No MIG-enabled devices found.")
			return 6
		}
		fmt.Println("+--------------------------------------------------------------------+")
		fmt.Println("| Compute instances:                                                 |")
		fmt.Println("| GPU     GPU       Name             Profile   Instance   Placement  |")
		fmt.Println("|       Instance                       ID        ID       Start:Size |")
		fmt.Println("|=====================================================================|")
		for _, g := range v.st.GPUs {
			for _, md := range g.MigDevices {
				fmt.Printf("| %3d %8d       MIG %-12s %4d %9d %10s |\n", g.Index, md.GI, md.Profile, 0, md.CI, fmt.Sprintf("0:%d", md.Compute))
			}
		}
		fmt.Println("+--------------------------------------------------------------------+")
	default:
		fmt.Println("gpusim: MIG configuration is managed by the GPU Operator's mig-manager.\nUse: kubectl label node <node> nvidia.com/mig.config=<config> --overwrite\nSupported read-only commands: mig -lgip | -lgi | -lci")
		return 0
	}
	return 0
}

func anyMig(v *view) bool {
	for _, g := range v.st.GPUs {
		if g.MigEnabled {
			return true
		}
	}
	return false
}

func topo(args []string) int {
	v, code := load()
	if v == nil {
		return code
	}
	n := len(v.st.GPUs)
	fmt.Print("\t")
	for i := 0; i < n; i++ {
		fmt.Printf("GPU%d\t", i)
	}
	fmt.Println("NIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID")
	for i := 0; i < n; i++ {
		fmt.Printf("GPU%d\t", i)
		for j := 0; j < n; j++ {
			if i == j {
				fmt.Print(" X \t")
			} else {
				fmt.Printf("NV%d\t", v.st.Model.NVLinks)
			}
		}
		numa := i * 2 / max(n, 1)
		fmt.Printf("SYS\t%d-%d\t%d\t\tN/A\n", numa*56, numa*56+55, numa)
	}
	fmt.Println("\nLegend:\n\n  X    = Self\n  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)\n  NV#  = Connection traversing a bonded set of # NVLinks")
	return 0
}

func dmon(args []string) int {
	count := 1 << 30
	for i, a := range args {
		if a == "-c" && i+1 < len(args) {
			count, _ = strconv.Atoi(args[i+1])
		}
	}
	fmt.Println("# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk")
	fmt.Println("# Idx      W      C      C      %      %      %      %      %      %    MHz    MHz")
	for c := 0; c < count; c++ {
		v, code := load()
		if v == nil {
			return code
		}
		for _, g := range v.st.GPUs {
			b := g.Board
			fmt.Printf("%5d %6d %6d %6d %6d %6d %6d %6d %6d %6d %6d %6d\n", g.Index, int(b.PowerW), int(b.TempC), int(b.MemTempC), int(b.SMActive*100), int(b.MemUtil), 0, 0, 0, 0, b.MemClock, b.SMClock)
		}
		if c+1 < count {
			time.Sleep(time.Second)
		}
	}
	return 0
}
