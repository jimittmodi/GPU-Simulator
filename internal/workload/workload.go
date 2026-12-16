// Package workload emulates GPU applications (vLLM, SGLang, TGI, Triton, NIM,
// Ollama, PyTorch training, gpu-burn, CUDA samples). It does not compute
// anything: it plans memory/compute like the real engine would, prints
// realistic logs, serves the engine's HTTP API with simulated answers and
// reports simulated GPU usage to the gpusim controller.
package workload

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"gpusim/internal/api"
	"gpusim/internal/hw"
	"gpusim/internal/sim"
)

type runner struct {
	spec      sim.Spec
	plan      sim.Plan
	devs      []sim.DevView
	gpuName   string
	ns, pod   string
	container string
	scale     float64
	phase     atomic.Value
	start     time.Time
	// live load (inference)
	active    atomic.Int64
	reqTotal  atomic.Int64
	genTokens atomic.Int64
	promptTok atomic.Int64
	recent    *ring
	metrics   map[string]float64
	util      float64
	smAct     float64
	kvUsage   float64
	memMiB    float64
	synthetic string
}

func envJSON(k string) []string {
	var v []string
	_ = json.Unmarshal([]byte(os.Getenv(k)), &v)
	return v
}

func ts() string { return time.Now().Format("01-02 15:04:05") }

// Main is `gpusim workload [original args...]`.
func Main(args []string) int {
	img := os.Getenv("GPUSIM_ORIG_IMAGE")
	cmd := envJSON("GPUSIM_ORIG_COMMAND")
	oargs := envJSON("GPUSIM_ORIG_ARGS")
	if os.Getenv("GPUSIM_ORIG_ARGS") == "" {
		oargs = args
	}
	env := map[string]string{}
	for _, e := range os.Environ() {
		k, v, _ := strings.Cut(e, "=")
		env[k] = v
	}
	hints := map[string]string{"engine": os.Getenv("GPUSIM_ENGINE"), "model": os.Getenv("GPUSIM_MODEL")}
	if hints["engine"] == "generic" {
		hints["engine"] = ""
	}
	spec := sim.ParseSpec(img, cmd, oargs, env, hints)
	scale, _ := strconv.ParseFloat(os.Getenv("GPUSIM_TIME_SCALE"), 64)
	if scale <= 0 {
		scale = 1
	}
	r := &runner{spec: spec, ns: os.Getenv("GPUSIM_POD_NAMESPACE"), pod: os.Getenv("GPUSIM_POD_NAME"),
		container: os.Getenv("GPUSIM_CONTAINER_NAME"), scale: scale, start: time.Now(), recent: newRing(), metrics: map[string]float64{},
		synthetic: os.Getenv("GPUSIM_SYNTHETIC_RPS")}
	if r.pod == "" {
		r.pod, _ = os.Hostname()
	}
	r.phase.Store("starting")
	fmt.Printf("[gpusim] emulating %s (%s) from image %s — GPU usage is simulated, no real inference/training runs.\n", spec.Engine, spec.Kind, img)
	if spec.Kind == "" {
		fmt.Println("[gpusim] unknown workload; idling with the GPU allocated")
		waitTerm()
		return 0
	}
	if err := r.fetchDevices(); err != nil {
		fmt.Println(err)
		r.report("failed")
		return 1
	}
	go r.reportLoop()
	switch spec.Kind {
	case "inference":
		return r.inference()
	case "training":
		return r.training()
	default:
		return r.burn()
	}
}

func (r *runner) sleep(sec float64) { time.Sleep(time.Duration(sec / r.scale * float64(time.Second))) }

func (r *runner) fetchDevices() error {
	var pd api.PodDevices
	deadline := time.Now().Add(90 * time.Second)
	for time.Now().Before(deadline) {
		err := api.Get(fmt.Sprintf("/api/v1/pods/%s/%s/devices?container=%s", r.ns, r.pod, r.container), &pd)
		if err == nil && len(pd.Devices) > 0 {
			break
		}
		time.Sleep(2 * time.Second)
	}
	if len(pd.Devices) == 0 {
		// fall back to local hardware view (controller unreachable)
		if snap, err := hw.Load(""); err == nil {
			vis := os.Getenv("GPUSIM_VISIBLE_DEVICES")
			for _, d := range snap.Hardware.Devices(snap.Mig) {
				if strings.Contains(vis, d.UUID) {
					pd.Devices = append(pd.Devices, api.DevicePod{UUID: d.UUID, Index: d.GPUIndex, Model: snap.Hardware.ModelKey,
						MIG: d.MIG, Profile: d.Profile, Compute: d.Compute, CapacityMiB: d.MemoryMiB, FreeMiB: d.MemoryMiB, Share: 1})
				}
			}
		}
	}
	if len(pd.Devices) == 0 {
		return fmt.Errorf("RuntimeError: No CUDA GPUs are available (did the pod request nvidia.com/gpu, a MIG profile or a GPU fraction?)")
	}
	for _, d := range pd.Devices {
		share := d.Share
		if share <= 0 {
			share = 1
		}
		r.devs = append(r.devs, sim.DevView{UUID: d.UUID, Index: d.Index, CapacityMiB: d.CapacityMiB, FreeMiB: d.FreeMiB,
			ModelKey: d.Model, MIG: d.MIG, Profile: d.Profile, Compute: max(d.Compute, 1), Share: share})
	}
	gm := r.devs[0].GPUModel()
	r.gpuName = gm.Name
	if r.devs[0].MIG {
		r.gpuName += " MIG " + r.devs[0].Profile
	}
	return nil
}

// ---------------------------------------------------------------------------
// reporting

func (r *runner) report(phase string) {
	rep := api.WorkloadReport{Namespace: r.ns, Pod: r.pod, Container: r.container, Process: r.spec.Process,
		Kind: r.spec.Kind, Engine: r.spec.Engine, Model: r.spec.Model.Name, Phase: phase, Metrics: r.metrics}
	if phase != "failed" && phase != "done" {
		for _, u := range r.plan.Devices {
			rep.Devices = append(rep.Devices, api.DeviceUse{UUID: u, MemoryMiB: int(r.memMiB), Util: r.util, SMActive: r.smAct,
				TensorAct: r.smAct * 0.62, DRAMAct: math.Min(1, r.smAct*0.7+0.05*boolf(r.util > 0))})
		}
	}
	_ = api.Post("/api/v1/workloads/report", rep)
}

func boolf(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func (r *runner) reportLoop() {
	for {
		p, _ := r.phase.Load().(string)
		r.report(p)
		time.Sleep(2 * time.Second)
	}
}

func waitTerm() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
	<-ch
}

func (r *runner) onTerm(fn func()) {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-ch
		if fn != nil {
			fn()
		}
		r.phase.Store("done")
		r.report("done")
		os.Exit(0)
	}()
}

// ---------------------------------------------------------------------------
// batch-style workloads

func (r *runner) burn() int {
	s := r.spec
	r.plan = sim.PlanBurn(s, r.devs)
	switch s.Engine {
	case "vectorAdd":
		fmt.Println("[Vector addition of 50000 elements]")
		fmt.Println("Copy input data from the host memory to the CUDA device")
		r.memMiB = 310
		r.util, r.smAct = 40, 0.3
		r.phase.Store("running")
		r.report("running")
		fmt.Println("CUDA kernel launch with 196 blocks of 256 threads")
		r.sleep(2)
		fmt.Println("Copy output data from the CUDA device to the host memory")
		fmt.Println("Test PASSED")
		fmt.Println("Done")
	case "nbody":
		gm := r.devs[0].GPUModel()
		fmt.Println("Run \"nbody -benchmark [-numbodies=<numBodies>]\" to measure performance.")
		fmt.Printf("> Windowed mode\n> Simulation data stored in video memory\n> Single precision floating point simulation\n> 1 Devices used for simulation\nGPU Device 0: \"%s\" with compute capability %d.%d\n\n", gm.Name, gm.CCMajor, gm.CCMinor)
		fmt.Printf("> Compute %d.%d CUDA device: [%s]\n", gm.CCMajor, gm.CCMinor, gm.Name)
		r.memMiB, r.util, r.smAct = 420, 100, 0.92
		r.phase.Store("running")
		r.report("running")
		r.sleep(s.DurationSec)
		bodies := 1024 * gm.SMs
		ips := gm.FP16TFLOPS / 989 * 230.0
		fmt.Printf("number of bodies = %d\n%d bodies, total time for 10 iterations: %.3f ms\n= %.3f billion interactions per second\n= %.3f single-precision GFLOP/s at 20 flops per interaction\n",
			bodies, bodies, float64(bodies)*float64(bodies)*10/ips/1e6, ips, ips*20)
	default: // gpu-burn / dcgmproftester
		r.memMiB = float64(r.plan.PerDeviceMiB)
		r.util, r.smAct = 100, 0.99
		r.phase.Store("running")
		r.onTerm(nil)
		gm := r.devs[0].GPUModel()
		fmt.Printf("GPU 0: %s (UUID: %s)\nInitialized device 0 with %d MB of memory (%d MB available, using %d MB of it), using FLOATS, using Tensor Cores\nResults are %d bytes each, thus performing %d iterations\n",
			gm.Name, r.devs[0].UUID, r.devs[0].CapacityMiB, r.devs[0].FreeMiB, r.plan.PerDeviceMiB, 268435456, r.plan.PerDeviceMiB/256)
		fmt.Printf("Burning for %d seconds.\n", int(s.DurationSec))
		r.report("running")
		gf := gm.FP16TFLOPS * 0.42 * 1000 * float64(r.devs[0].Compute) / 7
		steps := 10
		for i := 1; i <= steps; i++ {
			r.sleep(s.DurationSec / float64(steps))
			var procd, temps []string
			for range r.devs {
				procd = append(procd, fmt.Sprintf("%d (%.0f Gflop/s)", i*12345, gf*(0.97+0.03*rand.Float64())))
				temps = append(temps, fmt.Sprintf("%d C", 62+i))
			}
			fmt.Printf("%.1f%%  proc'd: %s   errors: 0   temps: %s\n", float64(i)*100/float64(steps), strings.Join(procd, " - "), strings.Join(temps, " - "))
		}
		fmt.Println("\nKilling processes.. Freed memory for dev 0\nUninitted cublas\ndone\n\nTested", len(r.devs), "GPUs:")
		for i := range r.devs {
			fmt.Printf("\tGPU %d: OK\n", i)
		}
	}
	r.phase.Store("done")
	r.memMiB, r.util, r.smAct = 0, 0, 0
	r.report("done")
	return 0
}

// ---------------------------------------------------------------------------
// training

func (r *runner) training() int {
	s := r.spec
	rank := s.Rank
	r.plan = sim.PlanTraining(s, r.devs)
	host, _ := os.Hostname()
	fmt.Printf("W%s torch/distributed/run.py:793] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded.\n", time.Now().Format("0102 15:04:05.000000"))
	fmt.Printf("INFO:torch.distributed.launcher.api:Starting elastic_operator with launch configs: nnodes=%d, nproc_per_node=%d, node_rank=%d, host=%s\n", s.NNodes, max(1, len(r.plan.Devices)), rank, host)
	if !r.plan.OK {
		fmt.Println("Traceback (most recent call last):")
		fmt.Println("  File \"/workspace/train.py\", line 214, in <module>")
		fmt.Println("    trainer.train()")
		fmt.Println("  File \"/usr/local/lib/python3.12/site-packages/torch/nn/modules/module.py\", line 1340, in to")
		for _, e := range r.plan.Error {
			fmt.Println(e)
		}
		fmt.Printf("E%s torch/distributed/elastic/multiprocessing/api.py:874] failed (exitcode: 1) local_rank: 0 (pid: 42) of binary: /usr/bin/python3\n", time.Now().Format("0102 15:04:05.000000"))
		r.phase.Store("failed")
		r.report("failed")
		return 1
	}
	m := s.Model
	r.phase.Store("loading")
	r.onTerm(nil)
	fmt.Printf("[rank%d]: world_size=%d backend=nccl, %s on %s\n", rank, r.plan.WorldSize, s.Sharding, r.gpuName)
	fmt.Printf("NCCL INFO Bootstrap: Using eth0:10.244.%d.%d<0>\nNCCL INFO NCCL version 2.27.7+cuda12.9\n", rand.Intn(5), 2+rand.Intn(200))
	if len(r.plan.Devices) > 1 || s.NNodes > 1 {
		fmt.Printf("NCCL INFO Channel 00/32 : 0 1 2 3 4 5 6 7 via %s\n", r.devs[0].GPUModel().NVLink)
	}
	fmt.Printf("Loading checkpoint shards for %s ...\n", m.Name)
	steps := 10
	for i := 1; i <= steps; i++ {
		r.memMiB = float64(r.plan.PerDeviceMiB) * 0.35 * float64(i) / float64(steps)
		r.util, r.smAct = 8, 0.05
		r.sleep(r.plan.LoadSeconds / float64(steps))
	}
	fmt.Printf("Loading checkpoint shards: 100%%|██████████| %d/%d [00:%02d<00:00]\n", max(1, int(m.ParamsB/5)), max(1, int(m.ParamsB/5)), int(r.plan.LoadSeconds))
	trainable := math.Round(m.ParamsB * 1e9)
	if s.Method != "full" {
		trainable = math.Round(trainable * 0.0052)
		fmt.Printf("trainable params: %s || all params: %s || trainable%%: 0.5200\n", commas(int64(trainable)), commas(int64(m.ParamsB*1e9)))
	}
	total := s.MaxSteps
	gbs := s.MicroBatch * r.plan.WorldSize
	fmt.Printf("***** Running training *****\n  Num examples = %s\n  Num Epochs = 1\n  Instantaneous batch size per device = %d\n  Total train batch size (w. parallel, distributed & accumulation) = %d\n  Gradient Accumulation steps = 1\n  Total optimization steps = %d\n  Number of trainable parameters = %s\n",
		commas(int64(total*gbs)), s.MicroBatch, gbs, total, commas(int64(trainable)))
	maxSec, _ := strconv.ParseFloat(os.Getenv("GPUSIM_MAX_TRAIN_SECONDS"), 64)
	if maxSec <= 0 {
		maxSec = 600
	}
	stepSec := r.plan.StepSeconds / r.scale
	if stepSec*float64(total) > maxSec {
		stepSec = maxSec / float64(total)
		fmt.Printf("[gpusim] simulated job would take %s; compressing to %s (set annotation gpusim.io/duration to change)\n",
			time.Duration(r.plan.StepSeconds*float64(total)*float64(time.Second)).Round(time.Second), time.Duration(maxSec*float64(time.Second)))
	}
	r.phase.Store("training")
	r.memMiB = float64(r.plan.PerDeviceMiB)
	every := max(1, total/40)
	ckpt := max(10, total/4)
	lr := 2e-5
	startT := time.Now()
	for step := 1; step <= total; step++ {
		saw := 0.97 + 0.03*math.Sin(float64(step)/3)
		r.memMiB = float64(r.plan.PerDeviceMiB) * saw
		r.util = 95 + 4*rand.Float64()
		r.smAct = 0.78 + 0.12*rand.Float64()
		if s.Method != "full" {
			r.smAct *= 0.8
		}
		r.metrics = map[string]float64{"step": float64(step), "tokens_per_sec": r.plan.PeakTokPerSec * (0.95 + 0.05*rand.Float64()),
			"step_time_s": r.plan.StepSeconds, "progress_pct": float64(step) * 100 / float64(total)}
		time.Sleep(time.Duration(stepSec * float64(time.Second)))
		if step%every == 0 || step == total {
			loss := 0.95 + 1.6*math.Exp(-float64(step)/(0.25*float64(total))) + 0.04*rand.NormFloat64()
			fmt.Printf("{'loss': %.4f, 'grad_norm': %.4f, 'learning_rate': %.3e, 'epoch': %.2f, 'tokens_per_second_per_gpu': %.0f}\n",
				loss, 0.6+0.5*rand.Float64(), lr*(1-float64(step)/float64(total)), float64(step)/float64(total), r.plan.PeakTokPerSec)
		}
		if step%ckpt == 0 && step != total && rank == 0 {
			r.util, r.smAct = 20, 0.1
			fmt.Printf("Saving model checkpoint to /output/checkpoint-%d\n", step)
			r.sleep(2)
		}
	}
	el := time.Since(startT).Seconds()
	fmt.Printf("{'train_runtime': %.2f, 'train_samples_per_second': %.3f, 'train_steps_per_second': %.3f, 'train_loss': %.4f, 'epoch': 1.0}\n",
		el, float64(total*gbs)/el, float64(total)/el, 1.21+0.05*rand.Float64())
	fmt.Println("Training completed. Do not forget to share your model on huggingface.co/models =)")
	r.phase.Store("done")
	r.memMiB, r.util, r.smAct = 0, 0, 0
	r.report("done")
	return 0
}

func commas(n int64) string {
	s := strconv.FormatInt(n, 10)
	var out []byte
	for i, c := range []byte(s) {
		if i > 0 && (len(s)-i)%3 == 0 {
			out = append(out, ',')
		}
		out = append(out, c)
	}
	return string(out)
}
