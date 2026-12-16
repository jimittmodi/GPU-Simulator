package operands

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"gpusim/internal/hw"
	"gpusim/internal/kube"
)

const validationsDir = "/run/nvidia/validations"

func vlog(msg string, a ...any) {
	fmt.Printf("time=%q level=info msg=%q\n", time.Now().UTC().Format(time.RFC3339), fmt.Sprintf(msg, a...))
}

// Validator implements `nvidia-validator` (COMPONENT env selects the check).
func Validator(args []string) int {
	comp := os.Getenv("COMPONENT")
	wait := os.Getenv("WITH_WAIT") == "true"
	_ = os.MkdirAll(validationsDir, 0o755)
	var err error
	for {
		switch comp {
		case "driver":
			err = validateDriver()
		case "toolkit":
			err = validateToolkit()
		case "cuda":
			err = validateWorkload("cuda")
		case "plugin":
			err = validatePlugin()
		case "nvidia-fs", "gdrcopy", "mofed", "vfio-pci", "vgpu-manager", "vgpu-devices", "cc-manager":
			err = nil
		default:
			fmt.Printf("unsupported component %q\n", comp)
			return 1
		}
		if err == nil {
			return 0
		}
		vlog("%s validation failed: %v", comp, err)
		if !wait {
			return 1
		}
		time.Sleep(5 * time.Second)
	}
}

func writeStatus(name, content string) error {
	p := filepath.Join(validationsDir, name)
	return os.WriteFile(p, []byte(content), 0o644)
}

func validateDriver() error {
	root := "/run/nvidia/driver"
	if _, err := os.Stat(filepath.Join(root, "usr/bin/nvidia-smi")); err != nil {
		return fmt.Errorf("driver container is not ready (no %s/usr/bin/nvidia-smi)", root)
	}
	vlog("Attempting to validate a driver container installation")
	vlog("running command chroot with args [%s nvidia-smi]", root)
	out, err := exec.Command("chroot", root, "nvidia-smi").CombinedOutput()
	fmt.Print(string(out))
	if err != nil {
		return fmt.Errorf("nvidia-smi failed: %v", err)
	}
	// /dev/char symlinks like the real validator creates
	if st, err := os.Stat("/host-dev-char"); err == nil && st.IsDir() {
		if snap, err := hw.Load(""); err == nil {
			for _, g := range snap.Hardware.GPUs {
				l := filepath.Join("/host-dev-char", fmt.Sprintf("195:%d", g.Minor))
				_ = os.Symlink(fmt.Sprintf("../nvidia%d", g.Minor), l)
			}
			_ = os.Symlink("../nvidiactl", "/host-dev-char/195:255")
		}
		vlog("Successfully created symlinks under /dev/char that correspond to NVIDIA character devices")
	}
	content := strings.Join([]string{
		"IS_HOST_DRIVER=false",
		"NVIDIA_DRIVER_ROOT=/run/nvidia/driver",
		"DRIVER_ROOT_CTR_PATH=/driver-root",
		"NVIDIA_DEV_ROOT=/run/nvidia/driver",
		"DEV_ROOT_CTR_PATH=/driver-root",
		""}, "\n")
	return writeStatus("driver-ready", content)
}

func validateToolkit() error {
	vlog("Attempting to validate the toolkit installation (running nvidia-smi inside a container)")
	out, err := exec.Command("nvidia-smi").CombinedOutput()
	fmt.Print(string(out))
	if err != nil {
		return fmt.Errorf("nvidia-smi not injected into container (is the nvidia runtime configured?): %v", err)
	}
	return writeStatus("toolkit-ready", "")
}

func validatePlugin() error {
	cs, err := kube.Client()
	if err != nil {
		return err
	}
	node := os.Getenv("NODE_NAME")
	strategy := envOr("MIG_STRATEGY", "single")
	for i := 0; i < 120; i++ {
		n, err := kube.GetNode(cs, node)
		if err == nil {
			for name, q := range n.Status.Allocatable {
				rn := string(name)
				if (rn == "nvidia.com/gpu" || rn == "nvidia.com/gpu.shared" || (strategy == "mixed" && strings.HasPrefix(rn, "nvidia.com/mig-"))) && q.Value() > 0 {
					vlog("GPU resources are available on the node: %s=%s", rn, q.String())
					if os.Getenv("WITH_WORKLOAD") == "true" {
						if err := validateWorkload("plugin"); err != nil {
							return err
						}
					}
					return writeStatus("plugin-ready", "")
				}
			}
		}
		vlog("GPU resources are not yet discovered by the node, retry: %d", i)
		time.Sleep(5 * time.Second)
	}
	return fmt.Errorf("timed out waiting for GPU resources on node %s", node)
}

func randSuffix() string {
	const chars = "bcdfghjklmnpqrstvwxz2456789"
	b := make([]byte, 5)
	for i := range b {
		b[i] = chars[rand.Intn(len(chars))]
	}
	return string(b)
}

func validateWorkload(kind string) error {
	cs, err := kube.Client()
	if err != nil {
		return err
	}
	ns := envOr("OPERATOR_NAMESPACE", "gpu-operator")
	node := os.Getenv("NODE_NAME")
	img := envOr("VALIDATOR_IMAGE", "gpusim/gpu-operator-validator:latest")
	rc := envOr("VALIDATOR_RUNTIME_CLASS", "nvidia")
	app := "nvidia-cuda-validator"
	if kind == "plugin" {
		app = "nvidia-device-plugin-validator"
	}
	ctx := context.Background()
	sel := fmt.Sprintf("app=%s", app)
	old, _ := cs.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{LabelSelector: sel, FieldSelector: "spec.nodeName=" + node})
	for _, p := range old.Items {
		_ = cs.CoreV1().Pods(ns).Delete(ctx, p.Name, metav1.DeleteOptions{})
	}
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: app + "-" + randSuffix(), Namespace: ns, Labels: map[string]string{"app": app, "app.kubernetes.io/part-of": "gpu-operator"}},
		Spec: corev1.PodSpec{
			NodeName: node, RestartPolicy: corev1.RestartPolicyOnFailure, RuntimeClassName: &rc,
			ServiceAccountName: "nvidia-operator-validator",
			Tolerations:        []corev1.Toleration{{Operator: corev1.TolerationOpExists}},
			InitContainers: []corev1.Container{{Name: strings.TrimPrefix(app, "nvidia-") + "n", Image: img, ImagePullPolicy: corev1.PullIfNotPresent,
				Command: []string{"sh", "-c"}, Args: []string{"vectorAdd"},
				Env: []corev1.EnvVar{{Name: "NVIDIA_VISIBLE_DEVICES", Value: "all"}}}},
			Containers: []corev1.Container{{Name: app, Image: img, ImagePullPolicy: corev1.PullIfNotPresent,
				Command: []string{"sh", "-c"}, Args: []string{"echo " + kind + " workload validation is successful"}}},
		},
	}
	pod.Spec.InitContainers[0].Name = map[string]string{"cuda": "cuda-validation", "plugin": "plugin-validation"}[kind]
	if kind == "plugin" {
		res := corev1.ResourceName("nvidia.com/gpu")
		pod.Spec.InitContainers[0].Env = nil
		pod.Spec.InitContainers[0].Resources.Limits = corev1.ResourceList{res: resource.MustParse("1")}
	}
	if _, err := cs.CoreV1().Pods(ns).Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		return fmt.Errorf("create %s pod: %v", app, err)
	}
	vlog("created %s pod %s/%s on node %s", kind, ns, pod.Name, node)
	for i := 0; i < 150; i++ {
		p, err := cs.CoreV1().Pods(ns).Get(ctx, pod.Name, metav1.GetOptions{})
		if err == nil && p.Status.Phase == corev1.PodSucceeded {
			vlog("%s workload validation is successful", kind)
			if kind == "cuda" {
				return writeStatus("cuda-ready", "")
			}
			return nil
		}
		if err == nil && p.Status.Phase == corev1.PodFailed {
			return fmt.Errorf("%s validation pod failed", kind)
		}
		time.Sleep(2 * time.Second)
	}
	return fmt.Errorf("timed out waiting for %s validation pod", kind)
}

// VectorAdd emulates the CUDA vectorAdd sample.
func VectorAdd(args []string) int {
	fmt.Println("[Vector addition of 50000 elements]")
	if !hasVisibleGPU() {
		fmt.Println("Failed to allocate device vector A (error code no CUDA-capable device is detected)!")
		return 1
	}
	fmt.Println("Copy input data from the host memory to the CUDA device")
	fmt.Println("CUDA kernel launch with 196 blocks of 256 threads")
	time.Sleep(300 * time.Millisecond)
	fmt.Println("Copy output data from the CUDA device to the host memory")
	fmt.Println("Test PASSED")
	fmt.Println("Done")
	return 0
}

func hasVisibleGPU() bool {
	if _, err := os.Stat(hw.ContainerDir + "/hardware.json"); err != nil {
		return false
	}
	for _, e := range os.Environ() {
		if strings.HasPrefix(e, "GPUSIM_VISIBLE_DEVICES=") && len(e) > len("GPUSIM_VISIBLE_DEVICES=") {
			return true
		}
		if strings.HasPrefix(e, "GPUSIM_DEVICE_") {
			return true
		}
	}
	return false
}
