package sim

import (
	"testing"

	"gpusim/internal/hw"
)

func devs(model string, n int, prof string) []DevView {
	m, _ := hw.Lookup(model)
	var out []DevView
	for i := 0; i < n; i++ {
		d := DevView{UUID: "GPU-" + string(rune('a'+i)), Index: i, CapacityMiB: m.MemoryMiB, FreeMiB: m.MemoryMiB, ModelKey: m.Key, Compute: 7, Share: 1}
		if prof != "" {
			p := m.Profile(prof)
			d.MIG, d.Profile, d.CapacityMiB, d.FreeMiB, d.Compute = true, prof, p.MemoryMiB, p.MemoryMiB, p.Compute
		}
		out = append(out, d)
	}
	return out
}

func vllm(model string, tp int, extra ...string) Spec {
	args := append([]string{"serve", model, "--tensor-parallel-size", itoa(tp)}, extra...)
	return ParseSpec("vllm/vllm-openai:v0.11.2", nil, args, map[string]string{}, nil)
}

func itoa(i int) string { return string(rune('0' + i)) }

func TestInferencePlans(t *testing.T) {
	cases := []struct {
		name string
		spec Spec
		devs []DevView
		ok   bool
	}{
		{"8B on H100", vllm("meta-llama/Llama-3.1-8B-Instruct", 1), devs("H100", 1, ""), true},
		{"8B on H100 MIG 1g.10gb (128k ctx)", vllm("meta-llama/Llama-3.1-8B-Instruct", 1), devs("H100", 1, "1g.10gb"), false},
		{"8B on H100 MIG 3g.40gb", vllm("meta-llama/Llama-3.1-8B-Instruct", 1, "--max-model-len", "8192"), devs("H100", 1, "3g.40gb"), true},
		{"70B on 1xH100", vllm("meta-llama/Llama-3.3-70B-Instruct", 1), devs("H100", 1, ""), false},
		{"70B tp4 on H100", vllm("meta-llama/Llama-3.3-70B-Instruct", 4), devs("H100", 4, ""), true},
		{"70B tp2 asked, 1 GPU", vllm("meta-llama/Llama-3.3-70B-Instruct", 2), devs("H100", 1, ""), false},
		{"70B on 1xB300", vllm("meta-llama/Llama-3.3-70B-Instruct", 1), devs("B300", 1, ""), true},
		{"NVFP4 on H100", vllm("nvidia/Llama-3.3-70B-Instruct-FP4", 1), devs("H100", 1, ""), false},
		{"NVFP4 on B200", vllm("nvidia/Llama-3.3-70B-Instruct-FP4", 1), devs("B200", 1, ""), true},
		{"DeepSeek-R1 on 8xH100", vllm("deepseek-ai/DeepSeek-R1", 8), devs("H100", 8, ""), false},
		{"DeepSeek-R1 on 8xH200", vllm("deepseek-ai/DeepSeek-R1", 8), devs("H200", 8, ""), true},
		{"405B FP8 tp8 H100", vllm("meta-llama/Llama-3.1-405B-Instruct-FP8", 8), devs("H100", 8, ""), true},
	}
	for _, c := range cases {
		p := PlanInference(c.spec, c.devs)
		if p.OK != c.ok {
			t.Errorf("%s: ok=%v want %v (%v) weights/gpu=%.1fGiB kv=%.1fGiB tokens=%d", c.name, p.OK, c.ok, p.Error, p.WeightsMiB/1024, p.KVMiB/1024, p.KVTokens)
		} else {
			t.Logf("%-36s ok=%-5v mem/gpu=%6.1fGiB weights/gpu=%6.1fGiB kv=%6.1fGiB tokens=%8d peak=%6.0ftok/s %v", c.name, p.OK, float64(p.PerDeviceMiB)/1024, p.WeightsMiB/1024, p.KVMiB/1024, p.KVTokens, p.PeakTokPerSec, p.Error)
		}
	}
}

func TestTrainingPlans(t *testing.T) {
	tr := func(args ...string) Spec {
		return ParseSpec("nvcr.io/nvidia/pytorch:25.10-py3", []string{"torchrun"}, args, map[string]string{}, nil)
	}
	cases := []struct {
		name string
		spec Spec
		devs []DevView
		ok   bool
	}{
		{"8B full DDP on 1xH100", tr("train.py", "--model_name_or_path", "meta-llama/Llama-3.1-8B"), devs("H100", 1, ""), false},
		{"8B FSDP on 8xH100", tr("--nproc_per_node", "8", "train.py", "--model_name_or_path", "meta-llama/Llama-3.1-8B", "--fsdp", "full_shard", "--gradient_checkpointing"), devs("H100", 8, ""), true},
		{"8B LoRA on 1xH100", tr("train.py", "--model_name_or_path", "meta-llama/Llama-3.1-8B", "--use_peft", "--gradient_checkpointing"), devs("H100", 1, ""), true},
		{"70B QLoRA on 1xH200", tr("train.py", "--model_name_or_path", "meta-llama/Llama-3.3-70B", "--qlora", "--gradient_checkpointing", "--per_device_train_batch_size", "1"), devs("H200", 1, ""), true},
	}
	for _, c := range cases {
		p := PlanTraining(c.spec, c.devs)
		if p.OK != c.ok {
			t.Errorf("%s: ok=%v want %v (%v)", c.name, p.OK, c.ok, p.Error)
		} else {
			t.Logf("%-28s ok=%-5v mem/gpu=%6.1fGiB step=%.2fs tok/s=%.0f %v", c.name, p.OK, float64(p.PerDeviceMiB)/1024, p.StepSeconds, p.PeakTokPerSec, p.Error)
		}
	}
}

func TestMigLayouts(t *testing.T) {
	for _, k := range []string{"H100", "H200", "B200", "B300"} {
		m := hw.Models[k]
		if err := m.ValidateLayout(map[string]int{m.Mig[0].Name: 7}); err != nil {
			t.Errorf("%s all-1g: %v", k, err)
		}
		if err := m.ValidateLayout(map[string]int{m.Mig[0].Name: 2, m.Mig[3].Name: 1, m.Mig[4].Name: 1}); err != nil {
			t.Errorf("%s balanced: %v", k, err)
		}
		if err := m.ValidateLayout(map[string]int{m.Mig[4].Name: 3}); err == nil {
			t.Errorf("%s: 3x3g should not fit", k)
		}
		var names []string
		for _, p := range m.Mig {
			names = append(names, p.Name)
		}
		t.Logf("%s MIG profiles: %v", k, names)
	}
}
