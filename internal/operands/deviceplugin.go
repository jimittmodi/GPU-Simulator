package operands

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"

	"gpusim/internal/hw"
)

const (
	dpDir      = pluginapi.DevicePluginPath // /var/lib/kubelet/device-plugins/
	cdiKind    = "k8s.device-plugin.nvidia.com/gpu"
	cdiDir     = "/var/run/cdi"
	toolkitBin = "/usr/local/nvidia/toolkit/gpusim"
)

func dplog(format string, a ...any) {
	fmt.Printf("I%s %d %s\n", time.Now().Format("0102 15:04:05.000000"), os.Getpid(), fmt.Sprintf(format, a...))
}

// DevicePlugin implements `nvidia-device-plugin`.
func DevicePlugin(args []string) int {
	dplog("Starting FS watcher for %s", dpDir)
	dplog("Starting OS watcher.")
	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	term := make(chan os.Signal, 1)
	signal.Notify(term, syscall.SIGTERM, syscall.SIGINT)
	for {
		servers, sig, err := startPlugins()
		if err != nil {
			dplog("error starting plugins: %v", err)
			if os.Getenv("FAIL_ON_INIT_ERROR") != "false" {
				return 1
			}
		}
		restart := false
		for !restart {
			select {
			case <-hup:
				dplog("Received SIGHUP, restarting.")
				restart = true
			case s := <-term:
				dplog("Received signal \"%v\", shutting down.", s)
				stopAll(servers)
				return 0
			case <-time.After(5 * time.Second):
				if cur := hardwareSignature(); cur != sig {
					dplog("Detected change in GPU configuration (MIG reconfiguration), restarting.")
					restart = true
				} else if !kubeletAlive() {
					dplog("inotify: %skubelet.sock created, restarting.", dpDir)
					time.Sleep(2 * time.Second)
					restart = true
				}
			}
		}
		stopAll(servers)
	}
}

var kubeletIno uint64

func kubeletAlive() bool {
	var st syscall.Stat_t
	if err := syscall.Stat(pluginapi.KubeletSocket, &st); err != nil {
		return false
	}
	if kubeletIno == 0 {
		kubeletIno = st.Ino
	}
	if st.Ino != kubeletIno {
		kubeletIno = st.Ino
		return false
	}
	return true
}

func hardwareSignature() string {
	snap, err := hw.Load("")
	if err != nil {
		return ""
	}
	b, _ := json.Marshal(snap.Mig)
	cfg, _ := os.ReadFile(os.Getenv("CONFIG_FILE"))
	return string(b) + string(cfg)
}

func stopAll(ss []*pluginServer) {
	for _, s := range ss {
		s.stop()
	}
}

func startPlugins() ([]*pluginServer, string, error) {
	var snap *hw.Snapshot
	var err error
	for i := 0; i < 30; i++ {
		if snap, err = hw.Load(""); err == nil && snap.Driver != nil {
			break
		}
		if err == nil {
			err = fmt.Errorf("NVML not initialized: driver not loaded")
		}
		time.Sleep(2 * time.Second)
	}
	if err != nil {
		return nil, "", fmt.Errorf("failed to initialize NVML: %v", err)
	}
	sig := hardwareSignature()
	cfg, path, err := LoadDPConfig()
	if err != nil {
		return nil, sig, err
	}
	cj, _ := json.MarshalIndent(map[string]any{"version": "v1", "flags": map[string]any{
		"migStrategy": cfg.Flags.MigStrategy, "failOnInitError": true, "plugin": map[string]any{
			"passDeviceSpecs": os.Getenv("PASS_DEVICE_SPECS") == "true", "deviceListStrategy": strings.Split(envOr("DEVICE_LIST_STRATEGY", "envvar"), ","),
			"deviceIDStrategy": envOr("DEVICE_ID_STRATEGY", "uuid"), "cdiAnnotationPrefix": envOr("CDI_ANNOTATION_PREFIX", "cdi.k8s.io/")}},
		"resources": map[string]any{"gpus": []map[string]string{{"pattern": "*", "name": "nvidia.com/gpu"}}},
		"sharing":   cfg.Sharing}, "", "  ")
	if path != "" {
		dplog("Loading configuration from %s", path)
	}
	dplog("\nRunning with config:\n%s", string(cj))
	dplog("Retrieving plugins.")
	resources, err := BuildResources(snap, cfg)
	if err != nil {
		return nil, sig, err
	}
	if err := writeCDISpec(snap); err != nil {
		dplog("warning: unable to write CDI spec: %v", err)
	}
	var servers []*pluginServer
	for _, r := range resources {
		s := &pluginServer{res: r, snap: snap}
		if err := s.start(); err != nil {
			stopAll(servers)
			return nil, sig, err
		}
		servers = append(servers, s)
	}
	if len(servers) == 0 {
		dplog("No devices found. Waiting indefinitely.")
	}
	return servers, sig, nil
}

type pluginServer struct {
	pluginapi.UnimplementedDevicePluginServer
	res    *Resource
	snap   *hw.Snapshot
	srv    *grpc.Server
	socket string
	stopCh chan struct{}
	once   sync.Once
}

func (s *pluginServer) start() error {
	name := strings.ReplaceAll(strings.TrimPrefix(s.res.Name, "nvidia.com/"), "/", "-")
	s.socket = filepath.Join(dpDir, "nvidia-"+name+".sock")
	_ = os.Remove(s.socket)
	l, err := net.Listen("unix", s.socket)
	if err != nil {
		return err
	}
	s.stopCh = make(chan struct{})
	s.srv = grpc.NewServer()
	pluginapi.RegisterDevicePluginServer(s.srv, s)
	go s.srv.Serve(l)
	dplog("Starting GRPC server for '%s'", s.res.Name)
	dplog("Starting to serve '%s' on %s", s.res.Name, s.socket)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	conn, err := grpc.NewClient("passthrough:///kubelet", grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", pluginapi.KubeletSocket)
		}))
	if err != nil {
		return err
	}
	defer conn.Close()
	_, err = pluginapi.NewRegistrationClient(conn).Register(ctx, &pluginapi.RegisterRequest{
		Version: pluginapi.Version, Endpoint: filepath.Base(s.socket), ResourceName: s.res.Name,
		Options: &pluginapi.DevicePluginOptions{},
	})
	if err != nil {
		return fmt.Errorf("could not register device plugin: %v", err)
	}
	dplog("Registered device plugin for '%s' with Kubelet (%d devices)", s.res.Name, len(s.res.IDs))
	return nil
}

func (s *pluginServer) stop() {
	s.once.Do(func() {
		close(s.stopCh)
		s.srv.Stop()
		_ = os.Remove(s.socket)
	})
}

func (s *pluginServer) GetDevicePluginOptions(context.Context, *pluginapi.Empty) (*pluginapi.DevicePluginOptions, error) {
	return &pluginapi.DevicePluginOptions{}, nil
}

func (s *pluginServer) ListAndWatch(_ *pluginapi.Empty, stream pluginapi.DevicePlugin_ListAndWatchServer) error {
	var devs []*pluginapi.Device
	for _, id := range s.res.IDs {
		d := &pluginapi.Device{ID: id, Health: pluginapi.Healthy}
		for _, hd := range s.res.Devices {
			if hd.UUID == StripReplica(id) {
				d.Topology = &pluginapi.TopologyInfo{Nodes: []*pluginapi.NUMANode{{ID: int64(hd.GPUIndex / 4)}}}
			}
		}
		devs = append(devs, d)
	}
	if err := stream.Send(&pluginapi.ListAndWatchResponse{Devices: devs}); err != nil {
		return err
	}
	<-s.stopCh
	return nil
}

func (s *pluginServer) Allocate(_ context.Context, req *pluginapi.AllocateRequest) (*pluginapi.AllocateResponse, error) {
	resp := &pluginapi.AllocateResponse{}
	strategies := envOr("DEVICE_LIST_STRATEGY", "envvar")
	for _, cr := range req.ContainerRequests {
		if s.res.Replicas > 1 && s.res.FailMulti && len(cr.DevicesIds) > 1 {
			return nil, fmt.Errorf("request for '%s: %d' too large: maximum request size for shared resources is 1", s.res.Name, len(cr.DevicesIds))
		}
		seen := map[string]bool{}
		var uuids []string
		for _, id := range cr.DevicesIds {
			u := StripReplica(id)
			if !seen[u] {
				seen[u] = true
				uuids = append(uuids, u)
			}
		}
		car := &pluginapi.ContainerAllocateResponse{Envs: map[string]string{
			"GPUSIM_VISIBLE_DEVICES": strings.Join(uuids, ","),
		}}
		if strings.Contains(strategies, "envvar") || !strings.Contains(strategies, "cdi") {
			car.Envs["NVIDIA_VISIBLE_DEVICES"] = strings.Join(uuids, ",")
		}
		if strings.Contains(strategies, "cdi-cri") {
			for _, u := range uuids {
				car.CdiDevices = append(car.CdiDevices, &pluginapi.CDIDevice{Name: cdiKind + "=" + u})
			}
		} else if strings.Contains(strategies, "cdi-annotations") {
			var names []string
			for _, u := range uuids {
				names = append(names, cdiKind+"="+u)
			}
			car.Annotations = map[string]string{envOr("CDI_ANNOTATION_PREFIX", "cdi.k8s.io/") + "nvidia-device-plugin_" + randSuffix(): strings.Join(names, ",")}
		}
		if !strings.Contains(strategies, "cdi") && os.Getenv("PASS_DEVICE_SPECS") == "true" {
			car.Devices = append(car.Devices,
				&pluginapi.DeviceSpec{ContainerPath: "/dev/nvidiactl", HostPath: "/dev/nvidiactl", Permissions: "rw"},
				&pluginapi.DeviceSpec{ContainerPath: "/dev/nvidia-uvm", HostPath: "/dev/nvidia-uvm", Permissions: "rw"})
			for _, hd := range s.res.Devices {
				if seen[hd.UUID] {
					p := fmt.Sprintf("/dev/nvidia%d", hd.GPUIndex)
					car.Devices = append(car.Devices, &pluginapi.DeviceSpec{ContainerPath: p, HostPath: p, Permissions: "rw"})
				}
			}
		}
		if s.res.Strategy == "mps" {
			car.Envs["CUDA_MPS_PIPE_DIRECTORY"] = "/mps/nvidia.com/gpu/pipe"
		}
		dplog("Allocate %s %v -> %v", s.res.Name, cr.DevicesIds, uuids)
		resp.ContainerResponses = append(resp.ContainerResponses, car)
	}
	return resp, nil
}

func (s *pluginServer) GetPreferredAllocation(context.Context, *pluginapi.PreferredAllocationRequest) (*pluginapi.PreferredAllocationResponse, error) {
	return &pluginapi.PreferredAllocationResponse{}, nil
}

func (s *pluginServer) PreStartContainer(context.Context, *pluginapi.PreStartContainerRequest) (*pluginapi.PreStartContainerResponse, error) {
	return &pluginapi.PreStartContainerResponse{}, nil
}

// EnvKey is the per-device marker env var injected through CDI.
func EnvKey(uuid string) string {
	return "GPUSIM_DEVICE_" + strings.NewReplacer("-", "_").Replace(strings.ToUpper(uuid))
}

func writeCDISpec(snap *hw.Snapshot) error {
	type devNode struct {
		Path        string `json:"path"`
		Type        string `json:"type"`
		Major       int    `json:"major"`
		Minor       int    `json:"minor"`
		Permissions string `json:"permissions,omitempty"`
	}
	type mount struct {
		HostPath      string   `json:"hostPath"`
		ContainerPath string   `json:"containerPath"`
		Options       []string `json:"options"`
	}
	type edits struct {
		Env         []string  `json:"env,omitempty"`
		DeviceNodes []devNode `json:"deviceNodes,omitempty"`
		Mounts      []mount   `json:"mounts,omitempty"`
	}
	type device struct {
		Name           string `json:"name"`
		ContainerEdits edits  `json:"containerEdits"`
	}
	spec := struct {
		CDIVersion     string   `json:"cdiVersion"`
		Kind           string   `json:"kind"`
		Devices        []device `json:"devices"`
		ContainerEdits edits    `json:"containerEdits"`
	}{CDIVersion: "0.5.0", Kind: cdiKind}
	for _, d := range snap.Hardware.Devices(snap.Mig) {
		spec.Devices = append(spec.Devices, device{Name: d.UUID, ContainerEdits: edits{
			Env:         []string{EnvKey(d.UUID) + "=" + d.UUID},
			DeviceNodes: []devNode{{Path: fmt.Sprintf("/dev/nvidia%d", d.GPUIndex), Type: "c", Major: 195, Minor: d.GPUIndex, Permissions: "rw"}},
		}})
	}
	spec.ContainerEdits = edits{
		Env: []string{"GPUSIM_NODE=" + snap.Hardware.Node, "NVIDIA_VISIBLE_DEVICES=void"},
		DeviceNodes: []devNode{{Path: "/dev/nvidiactl", Type: "c", Major: 195, Minor: 255, Permissions: "rw"},
			{Path: "/dev/nvidia-uvm", Type: "c", Major: 237, Minor: 0, Permissions: "rw"}},
		Mounts: []mount{
			{HostPath: toolkitBin, ContainerPath: "/usr/bin/nvidia-smi", Options: []string{"ro", "nosuid", "nodev", "bind"}},
			{HostPath: hw.HostDir, ContainerPath: hw.ContainerDir, Options: []string{"ro", "nosuid", "nodev", "rbind"}},
		},
	}
	b, _ := json.MarshalIndent(spec, "", "  ")
	_ = os.MkdirAll(cdiDir, 0o755)
	p := filepath.Join(cdiDir, "k8s.device-plugin.nvidia.com-gpu.json")
	if err := os.WriteFile(p+".tmp", b, 0o644); err != nil {
		return err
	}
	dplog("Generated CDI spec %s for %d device(s)", p, len(spec.Devices))
	return os.Rename(p+".tmp", p)
}
