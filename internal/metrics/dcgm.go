// Package metrics renders node GPU state in dcgm-exporter's Prometheus format.
package metrics

import (
	"fmt"
	"sort"
	"strings"

	"gpusim/internal/api"
)

type metric struct {
	name, help, typ string
	val             func(d api.DeviceState, g api.GPUState, st *api.NodeState) (float64, bool)
	migOK           bool
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

var defs = []metric{
	{"DCGM_FI_DEV_SM_CLOCK", "SM clock frequency (in MHz).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(g.Board.SMClock), true
	}, false},
	{"DCGM_FI_DEV_MEM_CLOCK", "Memory clock frequency (in MHz).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(g.Board.MemClock), true
	}, false},
	{"DCGM_FI_DEV_MEMORY_TEMP", "Memory temperature (in C).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return g.Board.MemTempC, true
	}, false},
	{"DCGM_FI_DEV_GPU_TEMP", "GPU temperature (in C).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return g.Board.TempC, true
	}, false},
	{"DCGM_FI_DEV_POWER_USAGE", "Power draw (in W).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return g.Board.PowerW, true
	}, false},
	{"DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", "Total energy consumption since boot (in mJ).", "counter", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return g.Board.EnergyMJ, true
	}, false},
	{"DCGM_FI_DEV_PCIE_REPLAY_COUNTER", "Total number of PCIe retries.", "counter", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, false},
	{"DCGM_FI_DEV_GPU_UTIL", "GPU utilization (in %).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(int(d.Util + 0.5)), !d.MIG
	}, false},
	{"DCGM_FI_DEV_MEM_COPY_UTIL", "Memory utilization (in %).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(int(d.MemUtil + 0.5)), !d.MIG
	}, false},
	{"DCGM_FI_DEV_ENC_UTIL", "Encoder utilization (in %).", "gauge", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, false},
	{"DCGM_FI_DEV_DEC_UTIL", "Decoder utilization (in %).", "gauge", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, false},
	{"DCGM_FI_DEV_XID_ERRORS", "Value of the last XID error encountered.", "gauge", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, false},
	{"DCGM_FI_DEV_FB_FREE", "Framebuffer memory free (in MiB).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(d.MemoryMiB - d.MemoryUsedMiB), true
	}, true},
	{"DCGM_FI_DEV_FB_USED", "Framebuffer memory used (in MiB).", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(d.MemoryUsedMiB), true
	}, true},
	{"DCGM_FI_DEV_FB_RESERVED", "Framebuffer memory reserved (in MiB).", "gauge", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, true},
	{"DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL", "Total number of NVLink bandwidth counters for all lanes.", "counter", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return 0, true
	}, false},
	{"DCGM_FI_DEV_VGPU_LICENSE_STATUS", "vGPU License status", "gauge", func(api.DeviceState, api.GPUState, *api.NodeState) (float64, bool) { return 0, true }, false},
	{"DCGM_FI_PROF_GR_ENGINE_ACTIVE", "Ratio of time the graphics engine is active.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return round4(d.Util / 100), true
	}, true},
	{"DCGM_FI_PROF_SM_ACTIVE", "The ratio of cycles an SM has at least 1 warp assigned.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return round4(d.SMActive), true
	}, true},
	{"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", "Ratio of cycles the tensor (HMMA) pipe is active.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return round4(d.TensorActive), true
	}, true},
	{"DCGM_FI_PROF_DRAM_ACTIVE", "Ratio of cycles the device memory interface is active sending or receiving data.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return round4(d.DRAMActive), true
	}, true},
	{"DCGM_FI_PROF_PCIE_TX_BYTES", "The rate of data transmitted over the PCIe bus - including both protocol headers and data payloads - in bytes per second.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(int(d.Util * 1.3e6)), !d.MIG
	}, false},
	{"DCGM_FI_PROF_PCIE_RX_BYTES", "The rate of data received over the PCIe bus - including both protocol headers and data payloads - in bytes per second.", "gauge", func(d api.DeviceState, g api.GPUState, _ *api.NodeState) (float64, bool) {
		return float64(int(d.Util * 2.1e6)), !d.MIG
	}, false},
}

func round4(f float64) float64 { return float64(int(f*10000+0.5)) / 10000 }

func esc(s string) string { return strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(s) }

// Render writes all series for the given nodes.
func Render(nodes []*api.NodeState) string {
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].Node < nodes[j].Node })
	var sb strings.Builder
	for _, m := range defs {
		fmt.Fprintf(&sb, "# HELP %s %s\n# TYPE %s %s\n", m.name, m.help, m.name, m.typ)
		for _, st := range nodes {
			if st == nil || st.Model == nil || st.Driver == nil {
				continue
			}
			for _, g := range st.GPUs {
				devs := []api.DeviceState{g.Board}
				if g.MigEnabled {
					devs = g.MigDevices
				}
				for _, d := range devs {
					if d.MIG && !m.migOK {
						// board-level metrics are still exported once per MIG instance in dcgm-exporter
						if strings.Contains(m.name, "UTIL") || strings.Contains(m.name, "PCIE_TX") || strings.Contains(m.name, "PCIE_RX") {
							continue
						}
					}
					v, ok := m.val(d, g, st)
					if !ok {
						continue
					}
					base := fmt.Sprintf(`gpu="%d",UUID="%s",pci_bus_id="%s",device="nvidia%d",modelName="%s",Hostname="%s",DCGM_FI_DRIVER_VERSION="%s"`,
						g.Index, g.UUID, g.PCIBusID, g.Minor, esc(st.Model.Name), st.Node, st.Driver.Version)
					if d.MIG {
						base += fmt.Sprintf(`,GPU_I_PROFILE="%s",GPU_I_ID="%d"`, d.Profile, d.GI)
					}
					pods := d.Pods
					if len(pods) == 0 {
						fmt.Fprintf(&sb, "%s{%s} %s\n", m.name, base, fmtVal(v))
						continue
					}
					for _, p := range pods {
						fmt.Fprintf(&sb, "%s{%s,container=\"%s\",namespace=\"%s\",pod=\"%s\"} %s\n", m.name, base, esc(p.Container), esc(p.Namespace), esc(p.Pod), fmtVal(v))
					}
				}
			}
		}
	}
	return sb.String()
}

func fmtVal(v float64) string {
	if v == float64(int64(v)) {
		return fmt.Sprintf("%d", int64(v))
	}
	return fmt.Sprintf("%g", v)
}
