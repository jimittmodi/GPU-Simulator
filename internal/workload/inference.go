package workload

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"gpusim/internal/sim"
)

// ring tracks request timestamps to compute recent RPS.
type ring struct {
	mu sync.Mutex
	ts []time.Time
}

func newRing() *ring { return &ring{} }

func (r *ring) add() {
	r.mu.Lock()
	r.ts = append(r.ts, time.Now())
	r.mu.Unlock()
}

func (r *ring) rate(window time.Duration) float64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	cut := time.Now().Add(-window)
	i := 0
	for i < len(r.ts) && r.ts[i].Before(cut) {
		i++
	}
	r.ts = r.ts[i:]
	return float64(len(r.ts)) / window.Seconds()
}

func (r *runner) vlog(src, msg string, a ...any) {
	prefix := "(APIServer pid=1) "
	if strings.HasPrefix(src, "core") || strings.HasPrefix(src, "gpu_") || strings.HasPrefix(src, "default_loader") || strings.HasPrefix(src, "kv_cache") {
		prefix = "(EngineCore_DP0 pid=212) "
	}
	fmt.Printf("%sINFO %s [%s] %s\n", prefix, ts(), src, fmt.Sprintf(msg, a...))
}

func (r *runner) inference() int {
	s := r.spec
	r.plan = sim.PlanInference(s, r.devs)
	p := r.plan
	m := s.Model
	gib := func(x float64) float64 { return x / 1024 }

	switch s.Engine {
	case "vllm", "nim":
		if s.Engine == "nim" {
			fmt.Println("\n===========================================\n== NVIDIA Inference Microservice LLM NIM ==\n===========================================\n\nNVIDIA Inference Microservice LLM NIM Version 1.14.0\nModel: " + m.Name + "\n\nThis NIM container is governed by the NVIDIA AI Product Agreement.\n")
		}
		fmt.Printf("INFO %s [__init__.py:216] Automatically detected platform cuda.\n", ts())
		r.vlog("api_server.py:1885", "vLLM API server version 0.11.2")
		r.vlog("utils.py:233", "non-default args: {'model': '%s', 'tensor_parallel_size': %d, 'gpu_memory_utilization': %.2f, 'port': %d}", m.Name, s.TP, s.MemFraction, s.Port)
		r.vlog("model.py:547", "Resolved architecture: %s", arch(m))
		if p.MaxModelLen > 0 {
			r.vlog("model.py:1510", "Using max model len %d", p.MaxModelLen)
		}
		if m.Quant != "" {
			r.vlog("model.py:1012", "%s quantization detected", m.Quant)
		}
		r.vlog("core.py:93", "Initializing a V1 LLM engine (v0.11.2) with config: model='%s', dtype=torch.bfloat16, tensor_parallel_size=%d, pipeline_parallel_size=%d, quantization=%v", m.Name, s.TP, s.PP, orNone(m.Quant))
		for i, d := range r.devs {
			if i >= s.TP*s.PP {
				break
			}
			r.vlog("parallel_state.py:1208", "rank %d in world size %d is assigned as DP rank 0, PP rank %d, TP rank %d, EP rank %d (%s)", i, s.TP*s.PP, i/s.TP, i%s.TP, i%s.TP, d.UUID)
		}
	case "sglang":
		fmt.Printf("[%s] server_args=ServerArgs(model_path='%s', tp_size=%d, mem_fraction_static=%.2f, port=%d, context_length=%v)\n", time.Now().Format("2006-01-02 15:04:05"), m.Name, s.TP, s.MemFraction, s.Port, s.MaxModelLen)
		fmt.Printf("[%s TP0] Load weight begin. avail mem=%.2f GB\n", time.Now().Format("2006-01-02 15:04:05"), gib(float64(r.devs[0].FreeMiB)))
	case "tgi":
		fmt.Printf("%s  INFO text_generation_launcher: Args { model_id: \"%s\", num_shard: Some(%d), port: %d, cuda_memory_fraction: %.2f, ... }\n", time.Now().UTC().Format(time.RFC3339Nano), m.Name, s.TP, s.Port, s.MemFraction)
		fmt.Printf("%s  INFO download: text_generation_launcher: Starting check and download process for %s\n", time.Now().UTC().Format(time.RFC3339Nano), m.Name)
		for i := 0; i < s.TP; i++ {
			fmt.Printf("%s  INFO shard-manager: text_generation_launcher: Starting shard rank=%d\n", time.Now().UTC().Format(time.RFC3339Nano), i)
		}
	case "triton", "trtllm":
		fmt.Printf("I%s 1 pinned_memory_manager.cc:277] \"Pinned memory pool is created at '0x7f2c40000000' with size 268435456\"\n", time.Now().Format("0102 15:04:05.000000"))
		for i, d := range r.devs {
			fmt.Printf("I%s 1 cuda_memory_manager.cc:107] \"CUDA memory pool is created on device %d with size 67108864\" (%s)\n", time.Now().Format("0102 15:04:05.000000"), i, d.UUID)
		}
		fmt.Printf("I%s 1 model_lifecycle.cc:473] \"loading: %s:1\"\n", time.Now().Format("0102 15:04:05.000000"), shortName(m.Name))
	case "ollama", "llamacpp":
		d := r.devs[0]
		fmt.Printf("time=%s level=INFO source=routes.go:1532 msg=\"Listening on [::]:%d (version 0.13.1)\"\n", time.Now().Format(time.RFC3339), s.Port)
		fmt.Printf("time=%s level=INFO source=types.go:130 msg=\"inference compute\" id=%s library=cuda compute=%d.%d name=CUDA0 description=\"%s\" total=\"%.1f GiB\" available=\"%.1f GiB\"\n",
			time.Now().Format(time.RFC3339), d.UUID, d.GPUModel().CCMajor, d.GPUModel().CCMinor, r.gpuName, gib(float64(d.CapacityMiB)), gib(float64(d.FreeMiB)))
	}
	if !p.OK {
		switch s.Engine {
		case "vllm", "nim":
			fmt.Printf("(EngineCore_DP0 pid=212) ERROR %s [core.py:708] EngineCore failed to start.\n(EngineCore_DP0 pid=212) ERROR %s [core.py:708] Traceback (most recent call last):\n", ts(), ts())
			fmt.Printf("(EngineCore_DP0 pid=212) ERROR %s [core.py:708]   File \"/usr/local/lib/python3.12/dist-packages/vllm/v1/engine/core.py\", line 699, in run_engine_core\n", ts())
			for _, e := range p.Error {
				fmt.Printf("(EngineCore_DP0 pid=212) ERROR %s [core.py:708] %s\n", ts(), e)
			}
			fmt.Println("RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}")
		case "tgi":
			for _, e := range p.Error {
				fmt.Printf("%s ERROR shard-manager: text_generation_launcher: Shard complete standard error output:\n%s\n", time.Now().UTC().Format(time.RFC3339Nano), e)
			}
			fmt.Println("Error: ShardCannotStart")
		default:
			for _, e := range p.Error {
				fmt.Println("ERROR:", e)
			}
		}
		r.phase.Store("failed")
		r.report("failed")
		return 1
	}

	// --- loading weights (memory ramps up) ---
	r.phase.Store("loading")
	go r.serve() // health endpoints answer 503 until ready
	r.onTerm(nil)
	shards := max(1, int(math.Ceil(m.ParamsB*m.WeightB/10)))
	if s.Engine == "vllm" || s.Engine == "nim" {
		r.vlog("gpu_model_runner.py:2602", "Starting to load model %s...", m.Name)
	}
	for i := 1; i <= shards; i++ {
		r.memMiB = (p.WeightsMiB + 600) * float64(i) / float64(shards)
		r.util, r.smAct = 3, 0.01
		r.sleep((p.LoadSeconds - 6) / float64(shards))
		if s.Engine == "vllm" || s.Engine == "nim" || s.Engine == "sglang" {
			fmt.Printf("Loading safetensors checkpoint shards: %3d%% Completed | %d/%d [00:%02d<00:00]\n", i*100/shards, i, shards, i)
		}
	}
	// profiling / KV-cache allocation / CUDA graph capture
	r.util, r.smAct = 65, 0.4
	switch s.Engine {
	case "vllm", "nim":
		r.vlog("default_loader.py:267", "Loading weights took %.2f seconds", p.LoadSeconds-6)
		r.vlog("gpu_model_runner.py:2653", "Model loading took %.4f GiB and %.2f seconds", gib(p.WeightsMiB), p.LoadSeconds-5)
		r.vlog("gpu_worker.py:298", "Available KV cache memory: %.2f GiB", gib(p.KVMiB))
		r.vlog("kv_cache_utils.py:1087", "GPU KV cache size: %s tokens", commas(int64(p.KVTokens)))
		r.vlog("kv_cache_utils.py:1091", "Maximum concurrency for %s tokens per request: %.2fx", commas(int64(p.MaxModelLen)), float64(p.KVTokens)/float64(max(1, p.MaxModelLen)))
		r.memMiB = float64(p.PerDeviceMiB)
		r.sleep(4)
		r.vlog("gpu_model_runner.py:3480", "Graph capturing finished in 4 secs, took 0.48 GiB")
		r.vlog("core.py:210", "init engine (profile, create kv cache, warmup model) took %.2f seconds", 6.1)
		r.vlog("api_server.py:1971", "Starting vLLM API server 0 on http://0.0.0.0:%d", s.Port)
		r.vlog("launcher.py:34", "Available routes are: /health, /v1/models, /v1/completions, /v1/chat/completions, /metrics, ...")
		fmt.Println("(APIServer pid=1) INFO:     Started server process [1]\n(APIServer pid=1) INFO:     Waiting for application startup.\n(APIServer pid=1) INFO:     Application startup complete.")
	case "sglang":
		r.memMiB = float64(p.PerDeviceMiB)
		r.sleep(3)
		fmt.Printf("[TP0] Load weight end. type=%s, dtype=torch.bfloat16, avail mem=%.2f GB, mem usage=%.2f GB.\n", arch(m), gib(float64(r.devs[0].FreeMiB)-p.WeightsMiB), gib(p.WeightsMiB))
		fmt.Printf("[TP0] KV Cache is allocated. #tokens: %d, K size: %.2f GB, V size: %.2f GB\n", p.KVTokens, gib(p.KVMiB)/2, gib(p.KVMiB)/2)
		fmt.Printf("[TP0] Capture cuda graph end. Time elapsed: 3.21 s. mem usage=0.41 GB.\nThe server is fired up and ready to roll!\n")
	case "tgi":
		r.memMiB = float64(p.PerDeviceMiB)
		r.sleep(3)
		now := func() string { return time.Now().UTC().Format(time.RFC3339Nano) }
		fmt.Printf("%s  INFO text_generation_launcher: Shard ready in %.1fs rank=0\n%s  INFO text_generation_router::server: Warming up model\n%s  INFO text_generation_router::server: Setting max batch total tokens to %d\n%s  INFO text_generation_router::server: Connected\n",
			now(), p.LoadSeconds, now(), now(), p.KVTokens, now())
	case "triton", "trtllm":
		r.memMiB = float64(p.PerDeviceMiB)
		r.sleep(3)
		t := time.Now().Format("0102 15:04:05.000000")
		fmt.Printf("[TensorRT-LLM][INFO] Memory usage when calculating max tokens in paged kv cache: total: %.2f GiB, available: %.2f GiB\n", gib(float64(r.devs[0].CapacityMiB)), gib(p.KVMiB))
		fmt.Printf("[TensorRT-LLM][INFO] Number of tokens per block: 64.\n[TensorRT-LLM][INFO] [MemUsageChange] Allocated %.2f GiB for max tokens in paged KV cache (%d).\n", gib(p.KVMiB), p.KVTokens)
		fmt.Printf("I%s 1 model_lifecycle.cc:849] \"successfully loaded '%s'\"\n", t, shortName(m.Name))
		fmt.Printf("I%s 1 server.cc:676]\n+----------------+---------+--------+\n| Model          | Version | Status |\n+----------------+---------+--------+\n| %-14s | 1       | READY  |\n+----------------+---------+--------+\n", t, shortName(m.Name))
		fmt.Printf("I%s 1 grpc_server.cc:2558] \"Started GRPCInferenceService at 0.0.0.0:8001\"\nI%s 1 http_server.cc:4725] \"Started HTTPService at 0.0.0.0:%d\"\nI%s 1 http_server.cc:358] \"Started Metrics Service at 0.0.0.0:8002\"\n", t, t, s.Port, t)
	default:
		r.memMiB = float64(p.PerDeviceMiB)
		fmt.Printf("time=%s level=INFO source=server.go:1293 msg=\"llama runner started in %.2f seconds\"\n", time.Now().Format(time.RFC3339), p.LoadSeconds)
		fmt.Printf("time=%s level=INFO source=ggml.go:487 msg=\"offloaded %d/%d layers to GPU\" model=%s vram=\"%.1f GiB\"\n", time.Now().Format(time.RFC3339), m.Layers+1, m.Layers+1, m.Name, gib(p.WeightsMiB))
	}
	r.phase.Store("ready")
	r.loadLoop()
	return 0
}

func orNone(s string) string {
	if s == "" {
		return "None"
	}
	return s
}

func shortName(n string) string {
	if i := strings.LastIndex(n, "/"); i >= 0 {
		n = n[i+1:]
	}
	if len(n) > 14 {
		n = n[:14]
	}
	return strings.ToLower(n)
}

func arch(m sim.LLM) string {
	n := strings.ToLower(m.Name)
	switch {
	case strings.Contains(n, "mixtral"):
		return "MixtralForCausalLM"
	case strings.Contains(n, "mistral"):
		return "MistralForCausalLM"
	case strings.Contains(n, "qwen3"):
		return "Qwen3ForCausalLM"
	case strings.Contains(n, "qwen"):
		return "Qwen2ForCausalLM"
	case strings.Contains(n, "deepseek") && !strings.Contains(n, "distill"):
		return "DeepseekV3ForCausalLM"
	case strings.Contains(n, "gpt-oss"):
		return "GptOssForCausalLM"
	case strings.Contains(n, "gemma"):
		return "Gemma2ForCausalLM"
	case strings.Contains(n, "phi"):
		return "Phi3ForCausalLM"
	case strings.Contains(n, "opt"):
		return "OPTForCausalLM"
	}
	return "LlamaForCausalLM"
}

// syntheticRPS returns background traffic (requests/s) for usage simulation.
func (r *runner) syntheticRPS(capacity float64) float64 {
	v := strings.TrimSpace(r.synthetic)
	if v == "" || v == "0" || v == "off" {
		return 0
	}
	t := time.Since(r.start).Seconds()
	if v == "auto" {
		base := capacity * (0.35 + 0.22*math.Sin(t/90) + 0.08*math.Sin(t/17))
		return math.Max(0, base*(0.9+0.2*rand.Float64()))
	}
	var f float64
	fmt.Sscanf(v, "%g", &f)
	return math.Max(0, f*(0.9+0.2*rand.Float64()))
}

const avgOut, avgIn = 220.0, 600.0

// loadLoop turns request load into simulated GPU usage.
func (r *runner) loadLoop() {
	p := r.plan
	capRPS := math.Max(0.05, p.PeakTokPerSec/avgOut)
	tick := 0
	var promptTP, genTP float64
	for {
		real := r.recent.rate(10 * time.Second)
		syn := r.syntheticRPS(capRPS)
		rps := real + syn
		latency := avgOut / math.Max(1, p.SeqTokPerSec) * (1 + 1.5*math.Pow(math.Min(rps/capRPS, 1), 2))
		inflight := rps*latency + float64(r.active.Load())
		r.util = math.Min(99, 100*(1-math.Exp(-inflight)))
		load := math.Min(1, rps/capRPS)
		r.smAct = 0
		if inflight > 0.01 {
			r.smAct = math.Min(0.97, 0.12+0.85*load)
		}
		r.kvUsage = math.Min(0.97, inflight*(avgIn+avgOut)/math.Max(1, float64(p.KVTokens)))
		genTP = rps * avgOut
		promptTP = rps * avgIn
		r.genTokens.Add(int64(syn * avgOut))
		r.promptTok.Add(int64(syn * avgIn))
		r.metrics = map[string]float64{"rps": math.Round(rps*100) / 100, "gen_tok_s": math.Round(genTP), "running": math.Round(inflight),
			"kv_cache_pct": math.Round(r.kvUsage * 1000 / 10), "requests_total": float64(r.reqTotal.Load())}
		tick++
		if tick%10 == 0 && (r.spec.Engine == "vllm" || r.spec.Engine == "nim") {
			r.vlog("loggers.py:127", "Engine 000: Avg prompt throughput: %.1f tokens/s, Avg generation throughput: %.1f tokens/s, Running: %d reqs, Waiting: 0 reqs, GPU KV cache usage: %.1f%%, Prefix cache hit rate: %.1f%%",
				promptTP, genTP, int(inflight), r.kvUsage*100, 30+20*rand.Float64())
		}
		time.Sleep(time.Second)
	}
}

// ---------------------------------------------------------------------------
// HTTP API

func (r *runner) ready() bool { p, _ := r.phase.Load().(string); return p == "ready" }

func (r *runner) serve() {
	mux := http.NewServeMux()
	name := r.spec.ServedName
	if name == "" {
		name = r.spec.Model.Name
	}
	health := func(w http.ResponseWriter, _ *http.Request) {
		if !r.ready() {
			http.Error(w, "loading", 503)
			return
		}
		w.WriteHeader(200)
	}
	for _, p := range []string{"/health", "/healthz", "/ready", "/v1/health/ready", "/v1/health/live", "/v2/health/ready", "/v2/health/live", "/health_generate", "/ping"} {
		mux.HandleFunc(p, health)
	}
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, _ *http.Request) {
		writeJ(w, map[string]any{"object": "list", "data": []any{map[string]any{"id": name, "object": "model", "created": r.start.Unix(),
			"owned_by": r.spec.Engine, "root": r.spec.Model.Name, "max_model_len": r.plan.MaxModelLen}}})
	})
	mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, q *http.Request) { r.complete(w, q, name, false) })
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, q *http.Request) { r.complete(w, q, name, true) })
	mux.HandleFunc("/generate", func(w http.ResponseWriter, q *http.Request) { r.complete(w, q, name, false) })
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, q *http.Request) { r.complete(w, q, name, false) })
	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, q *http.Request) { r.complete(w, q, name, true) })
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, _ *http.Request) {
		writeJ(w, map[string]any{"models": []any{map[string]any{"name": name, "model": name, "size": int64(r.plan.WeightsMiB) << 20}}})
	})
	mux.HandleFunc("/v2/models/", func(w http.ResponseWriter, q *http.Request) {
		if q.Method == http.MethodPost {
			r.complete(w, q, name, false)
			return
		}
		writeJ(w, map[string]any{"name": shortName(name), "versions": []string{"1"}, "platform": "tensorrt_llm", "state": "READY"})
	})
	mux.HandleFunc("/metrics", r.promMetrics)
	mux.HandleFunc("/gpusim", func(w http.ResponseWriter, _ *http.Request) {
		writeJ(w, map[string]any{"spec": r.spec, "plan": r.plan, "devices": r.devs})
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, q *http.Request) {
		if !r.ready() {
			http.Error(w, "loading", 503)
			return
		}
		fmt.Fprintf(w, "gpusim emulated %s server for %s\n", r.spec.Engine, name)
	})
	ports := []int{r.spec.Port}
	if r.spec.Engine == "triton" || r.spec.Engine == "trtllm" {
		ports = append(ports, 8002)
	}
	for i, port := range ports {
		srv := &http.Server{Addr: fmt.Sprintf(":%d", port), Handler: r.accessLog(mux)}
		if i == len(ports)-1 {
			if err := srv.ListenAndServe(); err != nil {
				fmt.Println("server error:", err)
			}
		} else {
			go srv.ListenAndServe()
		}
	}
}

func (r *runner) accessLog(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		sw := &statusW{ResponseWriter: w, code: 200}
		h.ServeHTTP(sw, q)
		if q.Method == http.MethodPost {
			host, _, _ := net.SplitHostPort(q.RemoteAddr)
			fmt.Printf("(APIServer pid=1) INFO:     %s:%d - \"%s %s HTTP/1.1\" %d %s\n", host, 40000+rand.Intn(20000), q.Method, q.URL.Path, sw.code, http.StatusText(sw.code))
		}
	})
}

type statusW struct {
	http.ResponseWriter
	code int
}

func (s *statusW) WriteHeader(c int) { s.code = c; s.ResponseWriter.WriteHeader(c) }
func (s *statusW) Flush() {
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func writeJ(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

var words = strings.Fields("the simulated GPU processed your request using a carefully estimated amount of memory and compute . no real model weights were loaded ; this text is generated by gpusim so that clients , load balancers and autoscalers can be exercised end to end on a cluster without physical accelerators .")

func (r *runner) complete(w http.ResponseWriter, q *http.Request, name string, chat bool) {
	if !r.ready() {
		http.Error(w, `{"error":"model is still loading"}`, 503)
		return
	}
	body, _ := io.ReadAll(q.Body)
	var req map[string]any
	_ = json.Unmarshal(body, &req)
	maxTok := 16
	if chat {
		maxTok = 128
	}
	for _, k := range []string{"max_tokens", "max_completion_tokens", "max_new_tokens", "num_predict"} {
		if v, ok := req[k].(float64); ok && v > 0 {
			maxTok = int(v)
		}
		if params, ok := req["parameters"].(map[string]any); ok {
			if v, ok := params[k].(float64); ok && v > 0 {
				maxTok = int(v)
			}
		}
	}
	maxTok = min(maxTok, 4096)
	promptTok := len(body) / 4
	r.recent.add()
	r.reqTotal.Add(1)
	r.active.Add(1)
	defer r.active.Add(-1)
	// latency = TTFT + decode time at the simulated per-sequence speed
	ttft := 0.03 + float64(promptTok)/math.Max(1000, r.plan.PeakTokPerSec*4)
	per := 1 / math.Max(5, r.plan.SeqTokPerSec*(1-0.4*r.smAct))
	time.Sleep(time.Duration(ttft * float64(time.Second)))
	var sb strings.Builder
	fmt.Fprintf(&sb, "[gpusim: %s on %dx %s] ", name, len(r.plan.Devices), r.gpuName)
	for i := 0; i < maxTok; i++ {
		sb.WriteString(words[i%len(words)] + " ")
	}
	time.Sleep(time.Duration(float64(maxTok) * per * float64(time.Second)))
	r.genTokens.Add(int64(maxTok))
	r.promptTok.Add(int64(promptTok))
	text := strings.TrimSpace(sb.String())
	id := fmt.Sprintf("cmpl-%x", rand.Int63())
	usage := map[string]int{"prompt_tokens": promptTok, "completion_tokens": maxTok, "total_tokens": promptTok + maxTok}
	path := q.URL.Path
	switch {
	case path == "/generate":
		writeJ(w, map[string]any{"generated_text": text})
	case path == "/api/generate":
		writeJ(w, map[string]any{"model": name, "response": text, "done": true, "eval_count": maxTok})
	case path == "/api/chat":
		writeJ(w, map[string]any{"model": name, "message": map[string]string{"role": "assistant", "content": text}, "done": true})
	case strings.HasPrefix(path, "/v2/models/"):
		writeJ(w, map[string]any{"model_name": shortName(name), "model_version": "1", "text_output": text})
	case chat:
		writeJ(w, map[string]any{"id": "chat" + id, "object": "chat.completion", "created": time.Now().Unix(), "model": name,
			"choices": []any{map[string]any{"index": 0, "message": map[string]string{"role": "assistant", "content": text}, "finish_reason": "length"}}, "usage": usage})
	default:
		writeJ(w, map[string]any{"id": id, "object": "text_completion", "created": time.Now().Unix(), "model": name,
			"choices": []any{map[string]any{"index": 0, "text": text, "finish_reason": "length"}}, "usage": usage})
	}
}

func (r *runner) promMetrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	name := r.spec.ServedName
	lbl := fmt.Sprintf(`{engine="0",model_name="%s"}`, name)
	running := float64(r.active.Load())
	if v, ok := r.metrics["running"]; ok {
		running = v
	}
	fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running%s %g\n", lbl, running)
	fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting%s 0\n", lbl)
	fmt.Fprintf(w, "# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc%s %.4f\n", lbl, r.kvUsage)
	fmt.Fprintf(w, "# TYPE vllm:gpu_cache_usage_perc gauge\nvllm:gpu_cache_usage_perc%s %.4f\n", lbl, r.kvUsage)
	fmt.Fprintf(w, "# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total%s %d\n", lbl, r.promptTok.Load())
	fmt.Fprintf(w, "# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total%s %d\n", lbl, r.genTokens.Load())
	fmt.Fprintf(w, "# TYPE vllm:request_success_total counter\nvllm:request_success_total%s %d\n", lbl, r.reqTotal.Load())
	fmt.Fprintf(w, "# TYPE gpusim_simulated_gpu_util gauge\ngpusim_simulated_gpu_util %.1f\n", r.util)
	_ = os.Getpid
}
