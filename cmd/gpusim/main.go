// gpusim is a multi-call binary: it behaves like nvidia-smi, the NVIDIA
// driver container, container toolkit, device plugin, GFD, MIG manager,
// DCGM exporter and validator depending on the name it is invoked as, plus
// the gpusim controller, node agent, workload emulator and load generator.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"gpusim/internal/agent"
	"gpusim/internal/controller"
	"gpusim/internal/hw"
	"gpusim/internal/operands"
	"gpusim/internal/smi"
	"gpusim/internal/workload"
)

var version = "dev"

var applets = map[string]func([]string) int{
	"nvidia-smi":                      smi.Main,
	"nvidia-driver":                   operands.Driver,
	"driver-manager":                  operands.DriverManager,
	"nvidia-toolkit":                  operands.Toolkit,
	"nvidia-ctk-installer":            operands.Toolkit,
	"nvidia-container-runtime":        operands.Runtime,
	"nvidia-container-runtime.cdi":    operands.Runtime,
	"nvidia-container-runtime.legacy": operands.Runtime,
	"nvidia-ctk":                      operands.CTK,
	"nvidia-cdi-hook":                 operands.CTK,
	"nvidia-container-runtime-hook":   operands.CTK,
	"nvidia-validator":                operands.Validator,
	"vectorAdd":                       operands.VectorAdd,
	"nvidia-device-plugin":            operands.DevicePlugin,
	"config-manager":                  operands.ConfigManager,
	"gpu-feature-discovery":           operands.GFD,
	"nvidia-mig-manager":              operands.MigManager,
	"dcgm-exporter":                   operands.DCGMExporter,
	"workload":                        workload.Main,
	"loadgen":                         loadgen,
	"controller":                      func([]string) int { return fatal(controller.Run()) },
	"agent":                           func([]string) int { return fatal(agent.Run()) },
	"version":                         func([]string) int { fmt.Println("gpusim", version); return 0 },
	"nvml-state":                      nvmlState,
}

func fatal(err error) int {
	if err != nil {
		log.Printf("fatal: %v", err)
		return 1
	}
	return 0
}

func main() {
	name := filepath.Base(os.Args[0])
	args := os.Args[1:]
	if fn, ok := applets[name]; ok && name != "workload" {
		os.Exit(fn(args))
	}
	if len(args) == 0 {
		usage()
		os.Exit(2)
	}
	if fn, ok := applets[args[0]]; ok {
		os.Exit(fn(args[1:]))
	}
	usage()
	os.Exit(2)
}

func usage() {
	fmt.Fprintf(os.Stderr, "gpusim %s - simulated NVIDIA H100/H200/B200/B300 GPUs for Kubernetes\n\nusage: gpusim <command> [args]\n\ncommands:\n", version)
	var names []string
	for k := range applets {
		names = append(names, k)
	}
	for _, n := range []string{"controller", "agent", "workload", "loadgen", "nvidia-smi", "version"} {
		fmt.Fprintf(os.Stderr, "  %s\n", n)
	}
	fmt.Fprintf(os.Stderr, "\nGPU Operator operands (invoked via symlink name): %s\n", strings.Join(filterOut(names), ", "))
}

func filterOut(n []string) []string {
	var o []string
	for _, x := range n {
		switch x {
		case "controller", "agent", "workload", "loadgen", "version", "nvidia-smi":
		default:
			o = append(o, x)
		}
	}
	return o
}

// loadgen sends OpenAI-style completion requests at a fixed rate.
func loadgen(args []string) int {
	fs := flag.NewFlagSet("loadgen", flag.ExitOnError)
	url := fs.String("url", "http://localhost:8000", "base URL of the inference server")
	rps := fs.Float64("rps", 5, "requests per second")
	dur := fs.Duration("duration", 0, "how long to run (0 = forever)")
	model := fs.String("model", "", "model name (default: first from /v1/models)")
	maxTok := fs.Int("max-tokens", 128, "max_tokens per request")
	path := fs.String("path", "/v1/completions", "request path")
	fs.Parse(args)
	if *model == "" {
		var out struct {
			Data []struct{ ID string } `json:"data"`
		}
		if r, err := http.Get(*url + "/v1/models"); err == nil {
			_ = jsonDecode(r, &out)
			if len(out.Data) > 0 {
				*model = out.Data[0].ID
			}
		}
	}
	var ok, fail atomic.Int64
	client := &http.Client{Timeout: 120 * time.Second}
	start := time.Now()
	tick := time.NewTicker(time.Duration(float64(time.Second) / *rps))
	report := time.NewTicker(5 * time.Second)
	fmt.Printf("loadgen: %s%s model=%q at %.1f req/s\n", *url, *path, *model, *rps)
	for {
		select {
		case <-tick.C:
			go func() {
				body := fmt.Sprintf(`{"model":%q,"prompt":"Explain GPU memory hierarchy in detail.","max_tokens":%d}`, *model, *maxTok)
				r, err := client.Post(*url+*path, "application/json", bytes.NewBufferString(body))
				if err != nil || r.StatusCode != 200 {
					fail.Add(1)
				} else {
					ok.Add(1)
				}
				if r != nil {
					r.Body.Close()
				}
			}()
		case <-report.C:
			el := time.Since(start).Seconds()
			fmt.Printf("loadgen: %.0fs ok=%d failed=%d (%.2f req/s)\n", el, ok.Load(), fail.Load(), float64(ok.Load())/el)
			if *dur > 0 && time.Since(start) > *dur {
				return 0
			}
		}
	}
}

// nvmlState prints the NVML state (nvml.state) rendered from a hardware directory.
func nvmlState(args []string) int {
	dir := ""
	if len(args) > 0 {
		dir = args[0]
	}
	snap, err := hw.Load(dir)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Print(hw.RenderNVML(snap))
	return 0
}
