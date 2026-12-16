// Package agent is the per-node "hardware": it fabricates GPUs on nodes labelled
// gpusim.io/gpu-type, creates /dev/nvidia* nodes, makes NFD see an NVIDIA PCI
// device, and reports kubelet device assignments to the controller.
package agent

import (
	"context"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	podresv1 "k8s.io/kubelet/pkg/apis/podresources/v1"

	"gpusim/internal/api"
	"gpusim/internal/hw"
	"gpusim/internal/kube"
)

const (
	labelType  = "gpusim.io/gpu-type"
	labelCount = "gpusim.io/gpu-count"
	labelPCI   = "feature.node.kubernetes.io/pci-10de.present"
)

// Device numbers used for fabricated device nodes.
const (
	MajorNvidia = 195
	MajorUVM    = 237
	MajorDXG    = 238
	// nvidia-caps gets a dynamic major from the kernel; 236 is a typical value
	MajorNvidiaCaps = 236
)

// Run is the agent main loop.
func Run() error {
	node := os.Getenv("NODE_NAME")
	if node == "" {
		return fmt.Errorf("NODE_NAME not set")
	}
	cs, err := kube.Client()
	if err != nil {
		return err
	}
	hostDir := envOr("GPUSIM_HOST_DIR", hw.HostDir) // hostPath mounted at the same path
	devDir := envOr("GPUSIM_HOST_DEV", "/host-dev")
	podResSock := envOr("GPUSIM_PODRESOURCES", "/var/lib/kubelet/pod-resources/kubelet.sock")

	var hwState *hw.NodeHardware
	for {
		n, err := kube.GetNode(cs, node)
		if err != nil {
			log.Printf("get node: %v", err)
			time.Sleep(5 * time.Second)
			continue
		}
		typ := n.Labels[labelType]
		if typ == "" {
			log.Printf("node %s has no %s label; nothing to simulate", node, labelType)
			time.Sleep(30 * time.Second)
			continue
		}
		m, err := hw.Lookup(typ)
		if err != nil {
			log.Printf("%v", err)
			time.Sleep(30 * time.Second)
			continue
		}
		count, _ := strconv.Atoi(n.Labels[labelCount])
		if count <= 0 {
			count = 8
		}
		if count > 16 {
			count = 16
		}
		hwState = hw.NewNodeHardware(node, m, count)
		break
	}
	if err := hw.WriteJSON(filepath.Join(hostDir, "hardware.json"), hwState); err != nil {
		return err
	}
	log.Printf("fabricated %d x %s on node %s", len(hwState.GPUs), hwState.Model.Name, node)
	for _, g := range hwState.GPUs {
		log.Printf("  GPU %d: %s (%s)", g.Index, g.UUID, g.PCIBusID)
	}
	makeDevNodes(devDir, len(hwState.GPUs))
	if err := hw.WriteSysfs(hostDir, hwState); err != nil {
		log.Printf("write simulated sysfs: %v", err)
	}
	if err := hw.WriteProcfs(hostDir, len(hwState.GPUs)); err != nil {
		log.Printf("write simulated procfs: %v", err)
	}

	nextLabel, nextURL := time.Time{}, time.Time{}
	for {
		if time.Now().After(nextLabel) {
			ensureLabels(cs, node)
			nextLabel = time.Now().Add(30 * time.Second)
		}
		if time.Now().After(nextURL) {
			writeControllerURL(cs, hostDir)
			nextURL = time.Now().Add(60 * time.Second)
		}
		snap, err := hw.Load(hostDir)
		if err != nil {
			log.Printf("load hardware: %v", err)
			time.Sleep(5 * time.Second)
			continue
		}
		// state for gpusim's libnvidia-ml.so, used by NVIDIA's real operand images
		if err := hw.WriteNVML(hostDir, snap); err != nil {
			log.Printf("write %s: %v", hw.NVMLStateFile, err)
		}
		allocs, err := listAllocations(podResSock)
		if err != nil {
			log.Printf("pod-resources: %v", err)
		}
		rep := api.NodeReport{Node: node, Hardware: snap.Hardware, Mig: snap.Mig, Driver: snap.Driver,
			Allocations: allocs, Time: time.Now()}
		if err := api.Post("/api/v1/nodes/report", rep); err != nil {
			log.Printf("report to controller: %v", err)
		}
		time.Sleep(2 * time.Second)
	}
}

func envOr(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func mknod(path string, major, minor uint32) {
	if _, err := os.Stat(path); err == nil {
		return
	}
	dev := int((major << 8) | (minor & 0xff) | ((minor &^ 0xff) << 12))
	if err := syscall.Mknod(path, syscall.S_IFCHR|0o666, dev); err != nil {
		log.Printf("mknod %s: %v", path, err)
	}
}

func makeDevNodes(dir string, n int) {
	if _, err := os.Stat(dir); err != nil {
		log.Printf("host /dev not mounted at %s; skipping device nodes", dir)
		return
	}
	for i := 0; i < n; i++ {
		mknod(filepath.Join(dir, fmt.Sprintf("nvidia%d", i)), MajorNvidia, uint32(i))
	}
	mknod(filepath.Join(dir, "nvidiactl"), MajorNvidia, 255)
	mknod(filepath.Join(dir, "nvidia-modeset"), MajorNvidia, 254)
	mknod(filepath.Join(dir, "nvidia-uvm"), MajorUVM, 0)
	mknod(filepath.Join(dir, "nvidia-uvm-tools"), MajorUVM, 1)
	// The GPU Operator's init containers accept /dev/dxg as proof of a loaded
	// GPU stack (WSL2 path). /sys/module/nvidia cannot be faked node-wide.
	mknod(filepath.Join(dir, "dxg"), MajorDXG, 0)
	// MIG capability devices, numbered as in /proc/driver/nvidia-caps/mig-minors
	caps := filepath.Join(dir, "nvidia-caps")
	_ = os.MkdirAll(caps, 0o755)
	for m := 1; m <= hw.MigMinorsMax(n); m++ {
		mknod(filepath.Join(caps, fmt.Sprintf("nvidia-cap%d", m)), MajorNvidiaCaps, uint32(m))
	}
	log.Printf("created /dev/nvidia[0-%d], /dev/nvidiactl, /dev/nvidia-uvm, /dev/nvidia-caps, /dev/dxg", n-1)
}

func ensureLabels(cs *kubernetes.Clientset, node string) {
	n, err := kube.GetNode(cs, node)
	if err != nil {
		return
	}
	want := map[string]string{labelPCI: "true", "gpusim.io/simulated": "true"}
	patch := map[string]*string{}
	for k, v := range want {
		if n.Labels[k] != v {
			patch[k] = kube.S(v)
		}
	}
	if len(patch) > 0 {
		if err := kube.PatchNodeLabels(cs, node, patch); err != nil {
			log.Printf("label node: %v", err)
		} else {
			log.Printf("labelled node %s: %s=true (simulated NVIDIA PCI device)", node, labelPCI)
		}
	}
}

func writeControllerURL(cs *kubernetes.Clientset, dir string) {
	ns := envOr("POD_NAMESPACE", "gpusim")
	ctx, cancel := kube.Ctx(5 * time.Second)
	defer cancel()
	svc, err := cs.CoreV1().Services(ns).Get(ctx, "gpusim-controller", metav1.GetOptions{})
	if err != nil || svc.Spec.ClusterIP == "" {
		return
	}
	url := fmt.Sprintf("http://%s:8080\n", svc.Spec.ClusterIP)
	p := filepath.Join(dir, "controller.url")
	if b, _ := os.ReadFile(p); string(b) != url {
		_ = os.WriteFile(p, []byte(url), 0o644)
	}
}

func listAllocations(sock string) ([]api.Allocation, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	conn, err := grpc.NewClient("passthrough:///pod-resources", grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", sock)
		}))
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	resp, err := podresv1.NewPodResourcesListerClient(conn).List(ctx, &podresv1.ListPodResourcesRequest{})
	if err != nil {
		return nil, err
	}
	var out []api.Allocation
	for _, p := range resp.PodResources {
		for _, c := range p.Containers {
			for _, d := range c.Devices {
				if !strings.HasPrefix(d.ResourceName, "nvidia.com/") {
					continue
				}
				out = append(out, api.Allocation{Namespace: p.Namespace, Pod: p.Name, Container: c.Name,
					Resource: d.ResourceName, DeviceIDs: d.DeviceIds})
			}
		}
	}
	return out, nil
}
