// Package sim estimates how real GPU workloads (inference servers, training
// jobs, burn tests) would use GPU memory and compute.
package sim

import (
	"regexp"
	"strconv"
	"strings"
)

// LLM describes a model architecture well enough to size weights and KV cache.
type LLM struct {
	Name    string
	ParamsB float64 // billions
	ActiveB float64 // active params for MoE (== ParamsB for dense)
	Layers  int
	KVHeads int
	HeadDim int
	Hidden  int
	MaxCtx  int
	WeightB float64 // bytes per parameter of the checkpoint (2 = bf16)
	Quant   string  // "", fp8, awq, gptq, nvfp4, int8, int4, gguf-q4
	Known   bool
}

type arch struct {
	params, active  float64
	layers, kvh, hd int
	hidden, ctx     int
}

// Architectures of popular open models (approximate public values).
var catalog = map[string]arch{
	"llama-3.2-1b":                 {1.24, 1.24, 16, 8, 64, 2048, 131072},
	"llama-3.2-3b":                 {3.2, 3.2, 28, 8, 128, 3072, 131072},
	"llama-3-8b":                   {8.03, 8.03, 32, 8, 128, 4096, 8192},
	"llama-3.1-8b":                 {8.03, 8.03, 32, 8, 128, 4096, 131072},
	"llama-3-70b":                  {70.6, 70.6, 80, 8, 128, 8192, 8192},
	"llama-3.1-70b":                {70.6, 70.6, 80, 8, 128, 8192, 131072},
	"llama-3.3-70b":                {70.6, 70.6, 80, 8, 128, 8192, 131072},
	"llama-3.1-405b":               {405.8, 405.8, 126, 8, 128, 16384, 131072},
	"llama-4-scout":                {109, 17, 48, 8, 128, 5120, 262144},
	"llama-4-maverick":             {400, 17, 48, 8, 128, 5120, 262144},
	"mistral-7b":                   {7.25, 7.25, 32, 8, 128, 4096, 32768},
	"mixtral-8x7b":                 {46.7, 12.9, 32, 8, 128, 4096, 32768},
	"mixtral-8x22b":                {141, 39, 56, 8, 128, 6144, 65536},
	"qwen2.5-0.5b":                 {0.49, 0.49, 24, 2, 64, 896, 32768},
	"qwen2.5-7b":                   {7.6, 7.6, 28, 4, 128, 3584, 32768},
	"qwen2.5-14b":                  {14.7, 14.7, 48, 8, 128, 5120, 32768},
	"qwen2.5-32b":                  {32.8, 32.8, 64, 8, 128, 5120, 32768},
	"qwen2.5-72b":                  {72.7, 72.7, 80, 8, 128, 8192, 32768},
	"qwen3-0.6b":                   {0.6, 0.6, 28, 8, 128, 1024, 40960},
	"qwen3-8b":                     {8.2, 8.2, 36, 8, 128, 4096, 40960},
	"qwen3-32b":                    {32.8, 32.8, 64, 8, 128, 5120, 40960},
	"qwen3-30b-a3b":                {30.5, 3.3, 48, 4, 128, 2048, 40960},
	"qwen3-235b-a22b":              {235, 22, 94, 4, 128, 4096, 40960},
	"deepseek-r1":                  {671, 37, 61, 1, 576, 7168, 163840},
	"deepseek-v3":                  {671, 37, 61, 1, 576, 7168, 163840},
	"deepseek-r1-distill-llama-8b": {8.03, 8.03, 32, 8, 128, 4096, 131072},
	"deepseek-r1-distill-qwen-32b": {32.8, 32.8, 64, 8, 128, 5120, 131072},
	"gpt-oss-20b":                  {21, 3.6, 24, 8, 64, 2880, 131072},
	"gpt-oss-120b":                 {117, 5.1, 36, 8, 64, 2880, 131072},
	"gemma-2-9b":                   {9.2, 9.2, 42, 8, 256, 3584, 8192},
	"gemma-2-27b":                  {27.2, 27.2, 46, 16, 128, 4608, 8192},
	"gemma-3-27b":                  {27.4, 27.4, 62, 16, 128, 5376, 131072},
	"phi-3-mini":                   {3.8, 3.8, 32, 32, 96, 3072, 4096},
	"phi-4":                        {14.7, 14.7, 40, 10, 128, 5120, 16384},
	"nemotron-70b":                 {70.6, 70.6, 80, 8, 128, 8192, 131072},
	"falcon-40b":                   {40, 40, 60, 8, 64, 8192, 2048},
	"opt-125m":                     {0.125, 0.125, 12, 12, 64, 768, 2048},
	"gpt2":                         {0.124, 0.124, 12, 12, 64, 768, 1024},
	"tinyllama-1.1b":               {1.1, 1.1, 22, 4, 64, 2048, 2048},
	"bert-large":                   {0.34, 0.34, 24, 16, 64, 1024, 512},
	"bert-base":                    {0.11, 0.11, 12, 12, 64, 768, 512},
	"resnet50":                     {0.026, 0.026, 0, 0, 0, 0, 0},
	"stable-diffusion-xl":          {3.5, 3.5, 0, 0, 0, 0, 0},
	"flux.1-dev":                   {12, 12, 0, 0, 0, 0, 0},
	"whisper-large-v3":             {1.55, 1.55, 32, 20, 64, 1280, 448},
}

var reParams = regexp.MustCompile(`(?i)(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)b|(\d+(?:\.\d+)?)\s*b(?:[^a-z]|$)`)

func normalize(s string) string {
	s = strings.ToLower(s)
	if i := strings.LastIndex(s, "/"); i >= 0 {
		s = s[i+1:]
	}
	s = strings.TrimSuffix(s, ".gguf")
	r := strings.NewReplacer("meta-", "", "_", "-", ":", "-", "instruct", "", "-chat", "", "-hf", "")
	return r.Replace(s)
}

// ParseModel resolves an HF id / path / NIM name into an architecture.
func ParseModel(name string) LLM {
	if name == "" {
		name = "facebook/opt-125m" // vLLM default model
	}
	n := normalize(name)
	m := LLM{Name: name, WeightB: 2}
	best := ""
	for k := range catalog {
		kk := strings.ReplaceAll(k, "llama-", "llama")
		nn := strings.ReplaceAll(n, "llama-", "llama")
		if strings.Contains(nn, kk) && len(k) > len(best) {
			best = k
		}
	}
	if best != "" {
		a := catalog[best]
		m.ParamsB, m.ActiveB, m.Layers, m.KVHeads, m.HeadDim, m.Hidden, m.MaxCtx = a.params, a.active, a.layers, a.kvh, a.hd, a.hidden, a.ctx
		m.Known = true
	} else {
		m.ParamsB = 7
		if mm := reParams.FindStringSubmatch(n); mm != nil {
			if mm[1] != "" {
				e, _ := strconv.ParseFloat(mm[1], 64)
				p, _ := strconv.ParseFloat(mm[2], 64)
				m.ParamsB = e * p * 0.78
			} else {
				m.ParamsB, _ = strconv.ParseFloat(mm[3], 64)
			}
		}
		m.ActiveB = m.ParamsB
		// rough scaling laws for unknown dense transformers
		switch {
		case m.ParamsB < 2:
			m.Layers, m.Hidden = 22, 2048
		case m.ParamsB < 10:
			m.Layers, m.Hidden = 32, 4096
		case m.ParamsB < 40:
			m.Layers, m.Hidden = 60, 6144
		case m.ParamsB < 100:
			m.Layers, m.Hidden = 80, 8192
		default:
			m.Layers, m.Hidden = 126, 16384
		}
		m.KVHeads, m.HeadDim, m.MaxCtx = 8, 128, 32768
	}
	switch {
	case strings.Contains(n, "nvfp4") || strings.Contains(n, "fp4"):
		m.Quant, m.WeightB = "nvfp4", 0.56
	case strings.Contains(n, "fp8"):
		m.Quant, m.WeightB = "fp8", 1.02
	case strings.Contains(n, "awq"):
		m.Quant, m.WeightB = "awq", 0.56
	case strings.Contains(n, "gptq"):
		m.Quant, m.WeightB = "gptq", 0.56
	case strings.Contains(n, "int8") || strings.Contains(n, "w8a8"):
		m.Quant, m.WeightB = "int8", 1.02
	case strings.Contains(n, "q4") || strings.Contains(n, "int4") || strings.Contains(n, "bnb-4bit"):
		m.Quant, m.WeightB = "int4", 0.56
	}
	if strings.HasPrefix(name, "deepseek-ai/DeepSeek-R1") || strings.HasPrefix(name, "deepseek-ai/DeepSeek-V3") {
		if !strings.Contains(n, "distill") && m.Quant == "" {
			m.Quant, m.WeightB = "fp8", 1.0 // native FP8 checkpoint
		}
	}
	if strings.Contains(n, "gpt-oss") && m.Quant == "" {
		m.Quant, m.WeightB = "mxfp4", 0.55
	}
	return m
}

// ApplyQuant overrides checkpoint precision from an engine flag.
func (m *LLM) ApplyQuant(q string) {
	switch strings.ToLower(q) {
	case "":
	case "fp8", "modelopt", "fbgemm_fp8":
		m.Quant, m.WeightB = "fp8", 1.02
	case "awq", "awq_marlin", "gptq", "gptq_marlin", "int4", "bitsandbytes", "bnb":
		m.Quant, m.WeightB = strings.ToLower(q), 0.56
	case "nvfp4", "modelopt_fp4", "fp4":
		m.Quant, m.WeightB = "nvfp4", 0.56
	case "int8", "w8a8", "smoothquant":
		m.Quant, m.WeightB = "int8", 1.02
	}
}

// WeightsMiB is the checkpoint footprint.
func (m LLM) WeightsMiB() float64 { return m.ParamsB * 1e9 * m.WeightB / (1 << 20) }

// KVBytesPerToken for a given KV dtype width.
func (m LLM) KVBytesPerToken(kvBytes float64) float64 {
	if m.Layers == 0 {
		return 0
	}
	if m.KVHeads == 1 && m.HeadDim == 576 { // MLA latent cache
		return float64(m.Layers) * 576 * kvBytes
	}
	return 2 * float64(m.Layers*m.KVHeads*m.HeadDim) * kvBytes
}
