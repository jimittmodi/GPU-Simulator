package controller

import (
	"encoding/json"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func vllmPod(ann map[string]string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vllm", Namespace: "default", Annotations: ann},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: "vllm", Image: "vllm/vllm-openai:v0.11.2",
			Args:      []string{"--model", "meta-llama/Llama-3.1-8B-Instruct"},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}},
		}}},
	}
}

// patched applies the webhook's "add" operations to a copy of the pod spec.
func patched(t *testing.T, ops []map[string]any) corev1.PodSpec {
	t.Helper()
	var spec corev1.PodSpec
	for _, op := range ops {
		b, _ := json.Marshal(op["value"])
		var err error
		switch op["path"] {
		case "/spec/containers":
			err = json.Unmarshal(b, &spec.Containers)
		case "/spec/initContainers":
			err = json.Unmarshal(b, &spec.InitContainers)
		case "/spec/volumes":
			err = json.Unmarshal(b, &spec.Volumes)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	return spec
}

func TestPodPatchReplaceImage(t *testing.T) {
	t.Setenv("WORKLOAD_IMAGE", "docker.io/gpusim/gpusim:test")
	t.Setenv("WORKLOAD_IMAGE_MODE", "")
	spec := patched(t, (&Controller{ns: "gpusim"}).podPatch(vllmPod(nil)))
	ct := spec.Containers[0]
	if ct.Image != "docker.io/gpusim/gpusim:test" || ct.Command[0] != "/usr/bin/gpusim" {
		t.Fatalf("image %s command %v", ct.Image, ct.Command)
	}
	if len(spec.InitContainers) != 0 {
		t.Fatalf("unexpected init containers %v", spec.InitContainers)
	}
}

func TestPodPatchKeepImage(t *testing.T) {
	t.Setenv("WORKLOAD_IMAGE", "docker.io/gpusim/gpusim:test")
	for _, tc := range []struct {
		name, mode string
		ann        map[string]string
	}{
		{"chart default", "keep", nil},
		{"pod annotation", "replace", map[string]string{"gpusim.io/workload-image": "keep"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("WORKLOAD_IMAGE_MODE", tc.mode)
			spec := patched(t, (&Controller{ns: "gpusim"}).podPatch(vllmPod(tc.ann)))
			ct := spec.Containers[0]
			if ct.Image != "vllm/vllm-openai:v0.11.2" {
				t.Errorf("image replaced: %s", ct.Image)
			}
			if len(ct.Command) != 2 || ct.Command[0] != "/gpusim/gpusim" || ct.Command[1] != "workload" {
				t.Errorf("command %v", ct.Command)
			}
			if len(spec.InitContainers) != 1 || spec.InitContainers[0].Image != "docker.io/gpusim/gpusim:test" {
				t.Fatalf("init containers %v", spec.InitContainers)
			}
			if len(spec.Volumes) != 1 || spec.Volumes[0].EmptyDir == nil {
				t.Errorf("volumes %v", spec.Volumes)
			}
			found := false
			for _, m := range ct.VolumeMounts {
				found = found || (m.Name == injectVolume && m.MountPath == injectDir)
			}
			if !found {
				t.Errorf("gpusim volume not mounted: %v", ct.VolumeMounts)
			}
		})
	}
}
