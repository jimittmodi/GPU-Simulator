package sim

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"gpusim/internal/hw"
)

// Spec is what we could infer about a GPU workload from its pod spec.
type Spec struct {
	Kind         string // inference | training | burn | sample | generic
	Engine       string // vllm, sglang, tgi, triton, nim, trtllm, ollama, torchrun, gpu-burn, ...
	Model        LLM
	TP, PP       int
	MemFraction  float64
	MaxModelLen  int
	KVBytes      float64
	Port         int
	ServedName   string
	Process      string
	Method       string // full | lora | qlora
	Sharding     string // ddp | zero1 | zero2 | zero3 | fsdp
	MicroBatch   int
	SeqLen       int
	MaxSteps     int
	GradCkpt     bool
	NNodes       int
	NProcPerNode int
	Rank         int
	DurationSec  float64
	Tokens       []string
}

type argv []string

func (a argv) flag(names ...string) (string, bool) {
	for i, t := range a {
		for _, n := range names {
			if t == n && i+1 < len(a) {
				return a[i+1], true
			}
			if strings.HasPrefix(t, n+"=") {
				return strings.TrimPrefix(t, n+"="), true
			}
		}
	}
	return "", false
}

func (a argv) has(names ...string) bool {
	for _, t := range a {
		for _, n := range names {
			if t == n || strings.HasPrefix(t, n+"=") {
				return true
			}
		}
	}
	return false
}

func (a argv) contains(sub string) bool {
	for _, t := range a {
		if strings.Contains(strings.ToLower(t), sub) {
			return true
		}
	}
	return false
}

func atoi(s string, def int) int {
	if v, err := strconv.Atoi(strings.TrimSpace(s)); err == nil {
		return v
	}
	return def
}

func atof(s string, def float64) float64 {
	if v, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil {
		return v
	}
	return def
}

// Tokenize flattens command+args, splitting `sh -c "..."` scripts into words.
func Tokenize(cmd, args []string) []string {
	var out []string
	for _, s := range append(append([]string{}, cmd...), args...) {
		for _, f := range strings.Fields(s) {
			out = append(out, strings.Trim(f, `"'`))
		}
	}
	return out
}

// DetectEngine decides whether an image/command is a known GPU workload.
func DetectEngine(image string, toks []string) (kind, engine string) {
	img := strings.ToLower(image)
	a := argv(toks)
	switch {
	case strings.Contains(img, "huggingfaceserver") || a.contains("huggingfaceserver"):
		return "inference", "vllm" // KServe Hugging Face runtime (vLLM backend)
	case strings.Contains(img, "vllm") || (len(toks) > 0 && a.contains("vllm")):
		return "inference", "vllm"
	case strings.Contains(img, "sglang") || a.contains("sglang"):
		return "inference", "sglang"
	case strings.Contains(img, "text-generation-inference") || strings.Contains(img, "/tgi") || a.contains("text-generation-launcher"):
		return "inference", "tgi"
	case strings.Contains(img, "/nim/") || strings.Contains(img, "nvcr.io/nim"):
		return "inference", "nim"
	case strings.Contains(img, "tritonserver") || a.contains("tritonserver"):
		return "inference", "triton"
	case strings.Contains(img, "tensorrt-llm") || strings.Contains(img, "tensorrt_llm") || a.contains("trtllm-serve"):
		return "inference", "trtllm"
	case strings.Contains(img, "ollama"):
		return "inference", "ollama"
	case strings.Contains(img, "llama.cpp") || strings.Contains(img, "llama-cpp"):
		return "inference", "llamacpp"
	case strings.Contains(img, "gpu-burn") || strings.Contains(img, "gpu_burn") || a.contains("gpu_burn"):
		return "burn", "gpu-burn"
	case strings.Contains(img, "dcgmproftester") || a.contains("dcgmproftester"):
		return "burn", "dcgmproftester"
	case strings.Contains(img, "vectoradd") || strings.Contains(img, "cuda-sample") || a.contains("vectoradd"):
		return "sample", "vectorAdd"
	case strings.Contains(img, "nbody") || a.contains("nbody"):
		return "sample", "nbody"
	case a.contains("torchrun") || a.contains("torch.distributed") || a.contains("deepspeed") ||
		a.contains("accelerate") || strings.Contains(img, "pytorch") || strings.Contains(img, "nemo") ||
		strings.Contains(img, "megatron") || strings.Contains(img, "deepspeed") || a.contains("train"):
		return "training", "torchrun"
	}
	return "", ""
}

// ParseSpec builds a Spec. env holds container env (including downward API values).
func ParseSpec(image string, cmd, args []string, env map[string]string, hints map[string]string) Spec {
	toks := Tokenize(cmd, args)
	a := argv(toks)
	kind, engine := DetectEngine(image, toks)
	if v := hints["engine"]; v != "" {
		engine = v
		kind = map[string]string{"torchrun": "training", "gpu-burn": "burn", "dcgmproftester": "burn", "vectorAdd": "sample", "nbody": "sample"}[v]
		if kind == "" {
			kind = "inference"
		}
	}
	s := Spec{Kind: kind, Engine: engine, TP: 1, PP: 1, KVBytes: 2, Tokens: toks, NNodes: 1, Rank: 0}
	model := hints["model"]
	get := func(names ...string) string { v, _ := a.flag(names...); return v }

	switch engine {
	case "vllm":
		if model == "" {
			model = get("--model")
		}
		if model == "" {
			for i, t := range toks {
				if t == "serve" && i+1 < len(toks) && !strings.HasPrefix(toks[i+1], "-") {
					model = toks[i+1]
				}
			}
		}
		if model == "" {
			model = firstNonEmpty(get("--model_id", "--model-id"), env["MODEL"])
		}
		s.TP = atoi(get("--tensor-parallel-size", "-tp"), 1)
		s.PP = atoi(get("--pipeline-parallel-size", "-pp"), 1)
		s.MemFraction = atof(get("--gpu-memory-utilization"), 0.9)
		s.MaxModelLen = atoi(get("--max-model-len"), 0)
		s.Port = atoi(get("--port", "--http_port"), 8000)
		s.ServedName = firstNonEmpty(get("--served-model-name", "--model_name"))
		if a.contains("huggingfaceserver") || strings.Contains(strings.ToLower(image), "huggingfaceserver") {
			s.Port = atoi(get("--http_port"), 8080)
		}
		s.Process = "VLLM::EngineCore"
		if kv := get("--kv-cache-dtype"); strings.Contains(kv, "fp8") {
			s.KVBytes = 1
		}
	case "sglang":
		model = firstNonEmpty(model, get("--model-path", "--model"))
		s.TP = atoi(get("--tp-size", "--tp", "--tensor-parallel-size"), 1)
		s.MemFraction = atof(get("--mem-fraction-static"), 0.88)
		s.MaxModelLen = atoi(get("--context-length"), 0)
		s.Port = atoi(get("--port"), 30000)
		s.Process = "sglang::scheduler"
	case "tgi":
		model = firstNonEmpty(model, get("--model-id"), env["MODEL_ID"])
		s.TP = atoi(firstNonEmpty(get("--num-shard"), env["NUM_SHARD"]), 1)
		s.MemFraction = atof(firstNonEmpty(get("--cuda-memory-fraction"), env["CUDA_MEMORY_FRACTION"]), 0.95)
		s.MaxModelLen = atoi(get("--max-total-tokens"), 0)
		s.Port = atoi(firstNonEmpty(get("--port"), env["PORT"]), 80)
		s.Process = "text-generation-launcher"
	case "nim":
		if model == "" {
			// nvcr.io/nim/meta/llama-3.1-8b-instruct:1.3.3
			p := strings.Split(strings.SplitN(image, ":", 2)[0], "/")
			model = p[len(p)-1]
		}
		s.TP = atoi(env["NIM_TENSOR_PARALLEL_SIZE"], 1)
		s.MemFraction = atof(env["NIM_KVCACHE_PERCENT"], 0.9)
		s.MaxModelLen = atoi(env["NIM_MAX_MODEL_LEN"], 0)
		s.Port = atoi(env["NIM_SERVER_PORT"], 8000)
		s.Process = "python3 -m vllm_nvext"
	case "triton", "trtllm":
		model = firstNonEmpty(model, get("--model", "--model_name"), env["MODEL_NAME"], env["HF_MODEL"])
		if model == "" && engine == "trtllm" {
			for i, t := range toks {
				if t == "serve" && i+1 < len(toks) {
					model = toks[i+1]
				}
			}
		}
		s.TP = atoi(firstNonEmpty(get("--tp_size", "--tp-size", "--world_size"), env["TP_SIZE"]), 1)
		s.MemFraction = atof(firstNonEmpty(get("--kv_cache_free_gpu_memory_fraction", "--kv_cache_free_gpu_mem_fraction"), env["KV_CACHE_FREE_GPU_MEM_FRACTION"]), 0.9)
		s.Port = atoi(get("--http-port", "--port"), 8000)
		s.Process = "tritonserver"
		if engine == "trtllm" {
			s.Process = "trtllm-serve"
		}
	case "ollama":
		model = firstNonEmpty(model, env["OLLAMA_MODEL"], "llama3.1:8b-q4")
		if !strings.Contains(strings.ToLower(model), "fp16") && !strings.Contains(model, "q8") {
			model += "-q4"
		}
		s.Port = 11434
		s.MaxModelLen = atoi(env["OLLAMA_CONTEXT_LENGTH"], 4096)
		s.Process = "/usr/bin/ollama"
	case "llamacpp":
		model = firstNonEmpty(model, get("-m", "--model", "-hf"), "llama-3.1-8b-q4")
		s.Port = atoi(get("--port"), 8080)
		s.MaxModelLen = atoi(get("-c", "--ctx-size"), 4096)
		s.Process = "llama-server"
	case "torchrun":
		model = firstNonEmpty(model, get("--model_name_or_path", "--model-name-or-path", "--model", "--model_name", "--model-name"), env["MODEL_NAME"], env["MODEL_ID"], "llama-3.2-3b")
		s.Method = "full"
		if a.has("--lora", "--use_peft", "--peft", "--use_lora", "--lora_r") || a.contains("lora") {
			s.Method = "lora"
		}
		if a.has("--load_in_4bit", "--qlora") || a.contains("qlora") {
			s.Method = "qlora"
		}
		s.Sharding = "ddp"
		switch {
		case a.contains("zero3") || a.contains("zero_stage3") || a.contains("stage3"):
			s.Sharding = "zero3"
		case a.contains("zero2") || a.contains("stage2"):
			s.Sharding = "zero2"
		case a.contains("zero1"):
			s.Sharding = "zero1"
		case a.has("--fsdp") || a.contains("fsdp"):
			s.Sharding = "fsdp"
		}
		s.MicroBatch = atoi(get("--per_device_train_batch_size", "--micro_batch_size", "--micro-batch-size", "--batch_size", "--batch-size"), 4)
		s.SeqLen = atoi(get("--max_seq_length", "--max_seq_len", "--seq_len", "--seq-length", "--block_size", "--seq-len"), 2048)
		s.MaxSteps = atoi(get("--max_steps", "--max-steps", "--train-iters", "--steps"), 300)
		s.GradCkpt = a.has("--gradient_checkpointing", "--gradient-checkpointing", "--activation-checkpointing", "--recompute-activations")
		s.NNodes = atoi(firstNonEmpty(get("--nnodes"), env["PET_NNODES"]), 1)
		if strings.Contains(get("--nnodes"), ":") { // elastic min:max
			s.NNodes = atoi(strings.Split(get("--nnodes"), ":")[1], 1)
		}
		s.NProcPerNode = atoi(firstNonEmpty(get("--nproc_per_node", "--nproc-per-node"), env["PET_NPROC_PER_NODE"]), 0)
		s.Rank = atoi(firstNonEmpty(get("--node_rank", "--node-rank"), env["PET_NODE_RANK"], env["RANK"]), 0)
		if s.NNodes == 1 && env["WORLD_SIZE"] != "" && env["PET_NNODES"] == "" && get("--nnodes") == "" {
			s.NNodes = atoi(env["WORLD_SIZE"], 1) // plain PyTorchJob without torchrun: one proc per pod
		}
		s.Process = "/usr/bin/python3"
	case "gpu-burn":
		d := 120.0
		for _, t := range toks {
			if v, err := strconv.ParseFloat(t, 64); err == nil && v > 0 {
				d = v
			}
		}
		if v, ok := a.flag("-d"); ok {
			d = atof(v, d)
		}
		s.DurationSec = d
		s.Process = "./gpu_burn"
	case "dcgmproftester":
		s.DurationSec = atof(get("-d", "--duration"), 120)
		s.Process = "dcgmproftester12"
	case "vectorAdd":
		s.DurationSec = 2
		s.Process = "./vectorAdd"
	case "nbody":
		s.DurationSec = 15
		s.Process = "./nbody"
	}
	q := firstNonEmpty(get("--quantization", "-q", "--quantize"), env["QUANTIZE"])
	if s.Kind == "inference" || s.Kind == "training" {
		s.Model = ParseModel(model)
		s.Model.ApplyQuant(q)
		if s.ServedName == "" {
			s.ServedName = model
		}
	}
	if v := hints["tp"]; v != "" {
		s.TP = atoi(v, s.TP)
	}
	if s.TP < 1 {
		s.TP = 1
	}
	if s.PP < 1 {
		s.PP = 1
	}
	return s
}

func firstNonEmpty(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}

// DevView is a device as seen by the workload process.
type DevView struct {
	UUID        string  `json:"uuid"`
	Index       int     `json:"index"`
	CapacityMiB int     `json:"capacityMiB"` // visible framebuffer (MIG size / fractional limit)
	FreeMiB     int     `json:"freeMiB"`     // capacity minus memory used by other processes
	ModelKey    string  `json:"model"`
	MIG         bool    `json:"mig"`
	Profile     string  `json:"profile,omitempty"`
	Compute     int     `json:"computeSlices"` // out of 7
	Share       float64 `json:"share"`         // fraction of SMs (fractional GPUs / time slicing)
	model       *hw.Model
}

// GPUModel resolves the catalog entry.
func (d *DevView) GPUModel() *hw.Model {
	if d.model == nil {
		d.model, _ = hw.Lookup(d.ModelKey)
		if d.model == nil {
			d.model = hw.Models["H100"]
		}
	}
	return d.model
}

// Plan is the simulated resource usage of a workload on its devices.
type Plan struct {
	OK            bool     `json:"ok"`
	Error         []string `json:"error,omitempty"`
	Devices       []string `json:"devices"`
	PerDeviceMiB  int      `json:"perDeviceMiB"`
	WeightsMiB    float64  `json:"weightsMiB"`
	KVMiB         float64  `json:"kvMiB"`
	KVTokens      int      `json:"kvTokens"`
	MaxModelLen   int      `json:"maxModelLen"`
	LoadSeconds   float64  `json:"loadSeconds"`
	PeakTokPerSec float64  `json:"peakTokPerSec"`
	SeqTokPerSec  float64  `json:"seqTokPerSec"`
	StepSeconds   float64  `json:"stepSeconds"`
	WorldSize     int      `json:"worldSize"`
	Notes         []string `json:"notes,omitempty"`
}

const gib = 1024.0

func tflops(m *hw.Model, quant string) float64 {
	switch quant {
	case "fp8", "int8":
		return m.FP8TFLOPS
	case "nvfp4", "mxfp4":
		if m.FP4TFLOPS > 0 {
			return m.FP4TFLOPS
		}
		return m.FP8TFLOPS
	}
	return m.FP16TFLOPS
}

func computeShare(d DevView) float64 {
	f := float64(d.Compute) / 7
	if d.Share > 0 && d.Share < 1 {
		f *= d.Share
	}
	if f <= 0 {
		f = 1
	}
	return f
}

// PlanInference sizes an LLM server across devices (vLLM-like accounting).
func PlanInference(s Spec, devs []DevView) Plan {
	p := Plan{OK: true}
	m := s.Model
	need := s.TP * s.PP
	visible := len(devs)
	if visible > 0 && devs[0].MIG && visible > 1 {
		visible = 1 // CUDA enumerates a single MIG device per process
		p.Notes = append(p.Notes, "CUDA only enumerates one MIG instance per process")
	}
	if visible == 0 {
		return fail(p, "RuntimeError: No CUDA GPUs are available")
	}
	if need > visible {
		return fail(p, fmt.Sprintf("ValueError: The number of required GPUs exceeds the total number of available GPUs in the placement group. (tensor_parallel_size=%d x pipeline_parallel_size=%d = %d > %d visible device(s))", s.TP, s.PP, need, visible))
	}
	use := devs[:need]
	gm := use[0].GPUModel()
	if (m.Quant == "nvfp4") && gm.CCMajor < 10 {
		return fail(p, fmt.Sprintf("ValueError: The quantization method modelopt_fp4 (NVFP4) is not supported for the current GPU. Minimum capability: 100. Current capability: %d%d.", gm.CCMajor, gm.CCMinor))
	}
	capMiB, freeMiB := math.MaxInt32, math.MaxInt32
	for _, d := range use {
		p.Devices = append(p.Devices, d.UUID)
		capMiB = min(capMiB, d.CapacityMiB)
		freeMiB = min(freeMiB, d.FreeMiB)
	}
	shards := float64(need)
	p.WeightsMiB = m.WeightsMiB() / shards
	frac := s.MemFraction
	if frac <= 0 {
		frac = 0.9
	}
	ctx := 600.0
	act := 1200 + 0.015*p.WeightsMiB + float64(m.Hidden)*0.12
	graphs := 400.0

	switch s.Engine {
	case "vllm", "sglang", "nim", "tgi", "trtllm", "triton":
		requested := frac * float64(capMiB)
		if s.Engine == "triton" && !m.Known && m.Layers == 0 {
			requested = p.WeightsMiB*1.2 + 900
		}
		if float64(freeMiB) < requested && s.Engine != "triton" && s.Engine != "trtllm" {
			return fail(p, fmt.Sprintf("ValueError: Free memory on device (%.2f/%.2f GiB) on startup is less than desired GPU memory utilization (%.2f, %.2f GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes.",
				float64(freeMiB)/gib, float64(capMiB)/gib, frac, requested/gib))
		}
		if p.WeightsMiB+ctx > float64(freeMiB) {
			return fail(p, fmt.Sprintf("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate %.2f GiB. GPU 0 has a total capacity of %.2f GiB of which %.2f GiB is free. Including non-PyTorch memory, this process has %.2f GiB memory in use. (model weights need %.2f GiB per GPU)",
				math.Min(4, p.WeightsMiB/gib/8+0.5), float64(capMiB)/gib, math.Max(0, float64(freeMiB)-math.Min(p.WeightsMiB*0.8, float64(freeMiB)*0.97))/gib, math.Min(p.WeightsMiB*0.8, float64(freeMiB)*0.97)/gib, p.WeightsMiB/gib))
		}
		if s.Engine == "trtllm" || s.Engine == "triton" {
			requested = p.WeightsMiB + ctx + act + frac*(float64(freeMiB)-p.WeightsMiB-ctx-act)
		}
		kv := requested - p.WeightsMiB - ctx - act - graphs
		if kv <= 0 {
			return fail(p, fmt.Sprintf("ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine. (weights %.2f GiB + activations %.2f GiB > budget %.2f GiB)", p.WeightsMiB/gib, act/gib, requested/gib))
		}
		p.KVMiB = kv
		perTok := m.KVBytesPerToken(s.KVBytes)
		if perTok > 0 {
			heads := math.Max(1, float64(m.KVHeads)/float64(s.TP))
			perTokGPU := perTok / float64(m.KVHeads) * heads / float64(s.PP)
			if m.KVHeads == 1 {
				perTokGPU = perTok / float64(s.PP)
			}
			p.KVTokens = int(kv * (1 << 20) / perTokGPU)
		} else {
			p.KVTokens = 1 << 20
		}
		p.MaxModelLen = s.MaxModelLen
		if p.MaxModelLen == 0 {
			p.MaxModelLen = m.MaxCtx
			if p.MaxModelLen == 0 {
				p.MaxModelLen = 4096
			}
		}
		if p.KVTokens < p.MaxModelLen && (s.Engine == "vllm" || s.Engine == "nim") {
			return fail(p, fmt.Sprintf("ValueError: To serve at least one request with the models's max seq len (%d), (%.2f GiB KV cache is needed, which is larger than the available KV cache memory (%.2f GiB). Based on the available memory, the estimated maximum model length is %d. Try increasing `gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine.",
				p.MaxModelLen, float64(p.MaxModelLen)*kv/float64(max(p.KVTokens, 1))/gib, kv/gib, p.KVTokens))
		}
		p.PerDeviceMiB = int(requested)
	default: // ollama / llama.cpp / generic: weights + small cache
		perTok := m.KVBytesPerToken(2)
		ctxLen := s.MaxModelLen
		if ctxLen == 0 {
			ctxLen = 4096
		}
		kv := perTok * float64(ctxLen) / (1 << 20)
		total := p.WeightsMiB + kv + ctx + 300
		if total > float64(freeMiB) {
			return fail(p, fmt.Sprintf("Error: model requires more system memory (%.1f GiB) than is available (%.1f GiB)", total/gib, float64(freeMiB)/gib))
		}
		p.KVMiB, p.KVTokens, p.MaxModelLen = kv, ctxLen, ctxLen
		p.PerDeviceMiB = int(total)
	}
	// throughput model
	share := 0.0
	bw := 0.0
	for _, d := range use {
		share += computeShare(d) * tflops(d.GPUModel(), m.Quant)
		bw += d.GPUModel().MemBWGBs * computeShare(d)
	}
	active := math.Max(m.ActiveB, 0.05)
	p.PeakTokPerSec = share * 1e12 * 0.2 / (2 * active * 1e9)
	p.SeqTokPerSec = math.Min(220, 0.6*bw*1e9/(math.Max(active, 0.5)*1e9*m.WeightB))
	p.LoadSeconds = 8 + p.WeightsMiB/gib/2.0 + 4
	return p
}

// PlanTraining sizes one rank (per-GPU) of a training job.
func PlanTraining(s Spec, devs []DevView) Plan {
	p := Plan{OK: true}
	if len(devs) == 0 {
		return fail(p, "RuntimeError: ProcessGroupNCCL is only supported with GPUs, no GPUs found!")
	}
	nproc := s.NProcPerNode
	if nproc <= 0 {
		nproc = len(devs)
	}
	if devs[0].MIG && nproc > 1 {
		return fail(p, "torch.distributed.DistBackendError: NCCL error: invalid usage (MIG instances cannot be used for multi-GPU NCCL communication)")
	}
	if nproc > len(devs) {
		return fail(p, fmt.Sprintf("RuntimeError: CUDA error: invalid device ordinal (nproc_per_node=%d but only %d GPU(s) visible)", nproc, len(devs)))
	}
	W := float64(nproc * max(s.NNodes, 1))
	p.WorldSize = int(W)
	m := s.Model
	P := m.ParamsB * 1e9
	var bytes float64
	switch s.Method {
	case "lora":
		bytes = 2*P + 0.01*P*16
	case "qlora":
		bytes = 0.56*P + 0.01*P*16
	default:
		switch s.Sharding {
		case "zero3", "fsdp":
			bytes = 16 * P / W
		case "zero2":
			bytes = 2*P + 14*P/W
		case "zero1":
			bytes = 4*P + 12*P/W
		default:
			bytes = 16 * P
		}
	}
	actPer := 18.0
	if s.GradCkpt {
		actPer = 2.0
	}
	act := float64(s.MicroBatch*s.SeqLen*max(m.Hidden, 1024)*max(m.Layers, 12)) * actPer
	if m.Layers == 0 { // CNNs etc.
		act = float64(s.MicroBatch) * 200 * (1 << 20)
	}
	totalMiB := (bytes+act)/(1<<20)*1.06 + 900
	p.WeightsMiB = m.WeightsMiB()
	d := devs[0]
	for i := 0; i < nproc; i++ {
		p.Devices = append(p.Devices, devs[i].UUID)
	}
	if totalMiB > float64(d.FreeMiB) {
		return fail(p, fmt.Sprintf("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate %.2f GiB. GPU 0 has a total capacity of %.2f GiB of which %.2f MiB is free. Process has %.2f GiB memory in use. Of the allocated memory %.2f GiB is allocated by PyTorch. (needs ~%.1f GiB per GPU: try --gradient_checkpointing, a smaller --per_device_train_batch_size, LoRA, or ZeRO-3/FSDP sharding)",
			math.Min(totalMiB-float64(d.FreeMiB)+512, 20*gib)/gib, float64(d.CapacityMiB)/gib, math.Max(0, float64(d.FreeMiB)*0.02), float64(d.FreeMiB)*0.97/gib, float64(d.FreeMiB)*0.93/gib, totalMiB/gib))
	}
	p.PerDeviceMiB = int(totalMiB)
	mult := 6.0
	if s.Method != "full" {
		mult = 4.0
	}
	if s.GradCkpt {
		mult += 2
	}
	tokens := float64(s.MicroBatch * s.SeqLen)
	flops := mult * math.Max(m.ActiveB, 0.03) * 1e9 * tokens
	p.StepSeconds = flops / (tflops(d.GPUModel(), "") * 1e12 * 0.42 * computeShare(d))
	if s.NNodes > 1 {
		p.StepSeconds *= 1.08 // inter-node all-reduce overhead
	}
	p.PeakTokPerSec = tokens / p.StepSeconds
	p.LoadSeconds = 6 + p.WeightsMiB/gib/3
	return p
}

// PlanBurn models gpu-burn / dcgmproftester / CUDA samples.
func PlanBurn(s Spec, devs []DevView) Plan {
	p := Plan{OK: true}
	if len(devs) == 0 {
		return fail(p, "No CUDA devices")
	}
	for _, d := range devs {
		p.Devices = append(p.Devices, d.UUID)
	}
	switch s.Kind {
	case "burn":
		p.PerDeviceMiB = int(float64(devs[0].FreeMiB) * 0.9)
	default:
		p.PerDeviceMiB = 310
	}
	return p
}

func fail(p Plan, msg string) Plan {
	p.OK = false
	p.Error = append(p.Error, msg)
	return p
}
