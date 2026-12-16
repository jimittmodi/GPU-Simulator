// Package operands implements drop-in fakes for the GPU Operator's operand
// containers (driver, toolkit, validator, device plugin, GFD, MIG manager,
// DCGM exporter). Each honours the same on-node contract as the real image.
package operands

import (
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"gpusim/internal/hw"
)

func logf(format string, a ...any) { fmt.Printf(format+"\n", a...) }

func envOr(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func scaled(sec float64) time.Duration {
	f, err := strconv.ParseFloat(os.Getenv("GPUSIM_TIME_SCALE"), 64)
	if err != nil || f <= 0 {
		f = 1
	}
	return time.Duration(sec / f * float64(time.Second))
}

func waitSignal() os.Signal {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
	return <-ch
}

func kernelRelease() string {
	var u syscall.Utsname
	if syscall.Uname(&u) != nil {
		return "unknown"
	}
	b := make([]byte, 0, 65)
	for _, c := range u.Release {
		if c == 0 {
			break
		}
		b = append(b, byte(c))
	}
	return string(b)
}

// DriverVersion is baked into the fake driver image at build time.
func DriverVersion() string { return envOr("GPUSIM_DRIVER_VERSION", "595.91.07") }

// Driver implements `nvidia-driver <cmd>`.
func Driver(args []string) int {
	cmd := "init"
	if len(args) > 0 {
		cmd = args[0]
	}
	switch cmd {
	case "init":
		return driverInit()
	case "reload_nvidia_peermem":
		waitSignal()
		return 0
	case "probe_nvidia_peermem":
		return 0
	default:
		logf("nvidia-driver (gpusim): unsupported command %q", cmd)
		return 0
	}
}

func driverInit() int {
	ver := DriverVersion()
	kver := kernelRelease()
	root := "/run/nvidia/driver"
	dir := filepath.Join("/run/nvidia", "gpusim")

	logf("DRIVER_ARCH is %s", map[string]string{"arm64": "aarch64", "amd64": "x86_64"}[goarch()])
	logf("Creating directory NVIDIA-Linux-%s-%s", map[string]string{"arm64": "aarch64", "amd64": "x86_64"}[goarch()], ver)
	logf("Verifying archive integrity... OK")
	logf("Uncompressing NVIDIA Accelerated Graphics Driver for Linux-%s %s.......", goarch(), ver)
	logf("")
	logf("WARNING: Unable to determine the default X library path. The path /tmp/null/lib will be used, but this path was not detected in the ldconfig(8) cache, and no directory exists at this path, so it is likely that libraries installed there will not be found by the loader.")
	logf("")
	logf("========== NVIDIA Software Installer ==========")
	logf("")
	logf("Starting installation of NVIDIA driver version %s for Linux kernel version %s", ver, kver)
	logf("")
	step := func(msg string, sec float64) {
		logf("%s", msg)
		time.Sleep(scaled(sec))
	}
	step("Stopping NVIDIA persistence daemon...", 0.3)
	step("Unloading NVIDIA driver kernel modules...", 0.3)
	step("Unmounting NVIDIA driver rootfs...", 0.2)
	step("Checking NVIDIA driver packages...", 0.5)
	step("Updating the package cache...", 2)

	// wait for the simulated hardware published by the gpusim node agent
	var snap *hw.Snapshot
	for i := 0; ; i++ {
		s, err := hw.Load(dir)
		if err == nil {
			snap = s
			break
		}
		if i%10 == 0 {
			logf("Waiting for NVIDIA GPUs to be detected (gpusim node agent has not published hardware yet: %v)", err)
		}
		time.Sleep(2 * time.Second)
	}
	model := snap.Hardware.Model
	step("Resolving Linux kernel version...", 0.5)
	step("Proceeding with Linux kernel version "+kver, 0.2)
	step("Installing Linux kernel headers...", 3)
	step("Installing Linux kernel module files...", 2)
	step("Generating Linux kernel version string...", 0.5)
	modType := envOr("KERNEL_MODULE_TYPE", "auto")
	if modType == "auto" {
		modType = "open"
	}
	step(fmt.Sprintf("Compiling NVIDIA driver kernel modules (%s kernel modules)...", modType), 6)
	step("Relinking NVIDIA driver kernel modules...", 1)
	step(fmt.Sprintf("Building NVIDIA driver package nvidia-modules-%s...", kver), 2)
	step("Installing NVIDIA driver kernel modules...", 2)
	logf("")
	logf("WARNING: The nvidia-drm module will not be installed. As a result, DRM-KMS will not function with this installation of the NVIDIA driver.")
	logf("")
	step("Parsing kernel module parameters...", 0.2)
	step("Loading ipmi and i2c_core kernel modules...", 0.5)
	step("Loading NVIDIA driver kernel modules...", 1)
	logf("+ modprobe nvidia")

	if !hw.DriverAtLeast(ver, model.MinDriver) {
		g := snap.Hardware.GPUs[0]
		logf("modprobe: ERROR: could not insert 'nvidia': No such device")
		logf("NVRM: The NVIDIA GPU %s (PCI ID: 10de:%s)", g.PCIBusID, strings.ToLower(model.DeviceID[2:6]))
		logf("NVRM: installed in this system is not supported by the")
		logf("NVRM: NVIDIA %s driver release.", ver)
		logf("NVRM: Please see 'Appendix A - Supported NVIDIA GPU Products'")
		logf("NVRM: in this release's README, available on the operating system")
		logf("NVRM: specific graphics driver download page at www.nvidia.com.")
		logf("NVRM: %s requires driver >= %s.", model.Name, model.MinDriver)
		return 1
	}
	if model.Family == "blackwell" && strings.EqualFold(modType, "proprietary") {
		logf("modprobe: ERROR: could not insert 'nvidia': No such device")
		logf("NVRM: The NVIDIA GPU %s installed in this system requires use of the NVIDIA open kernel modules.", snap.Hardware.GPUs[0].PCIBusID)
		return 1
	}
	logf("+ modprobe nvidia-uvm")
	logf("+ modprobe nvidia-modeset")
	if err := fakeModules(ver); err != nil {
		logf("warning: could not fake /sys/module/nvidia: %v", err)
	}
	if err := hw.SaveDriver(dir, &hw.Driver{Version: ver, CUDA: hw.CUDAForDriver(ver)}); err != nil {
		logf("error: %v", err)
		return 1
	}
	step("Starting NVIDIA persistence daemon...", 0.5)
	logf("Mounting NVIDIA driver rootfs...")
	_ = os.MkdirAll(root, 0o755)
	if err := syscall.Mount("/", root, "", syscall.MS_BIND|syscall.MS_REC, ""); err != nil {
		logf("error: mount --rbind / %s: %v", root, err)
		return 1
	}
	_ = syscall.Mount("", root, "", syscall.MS_SHARED|syscall.MS_REC, "")
	logf("Done, now waiting for signal")
	if model.Family == "blackwell" || len(snap.Hardware.GPUs) == 8 {
		logf("Starting NVIDIA fabric manager daemon for NVSwitch/NVLink (%s)...", model.NVLink)
	}

	sig := waitSignal()
	logf("Caught signal %v", sig)
	logf("Stopping NVIDIA persistence daemon...")
	logf("Unloading NVIDIA driver kernel modules...")
	_ = os.Remove(filepath.Join(dir, "driver.json"))
	logf("Unmounting NVIDIA driver rootfs...")
	_ = syscall.Unmount(root, syscall.MNT_DETACH)
	return 0
}

func fakeModules(ver string) error {
	if err := syscall.Mount("tmpfs", "/sys/module", "tmpfs", 0, "mode=755"); err != nil {
		return err
	}
	for _, m := range []string{"nvidia", "nvidia_uvm", "nvidia_modeset"} {
		d := filepath.Join("/sys/module", m)
		_ = os.MkdirAll(d, 0o755)
		_ = os.WriteFile(filepath.Join(d, "initstate"), []byte("live\n"), 0o644)
		_ = os.WriteFile(filepath.Join(d, "refcnt"), []byte("0\n"), 0o644)
		_ = os.WriteFile(filepath.Join(d, "version"), []byte(ver+"\n"), 0o644)
	}
	return nil
}

// DriverManager implements `driver-manager <cmd>` (k8s-driver-manager init container).
func DriverManager(args []string) int {
	logf("Getting current value of the 'nvidia.com/gpu.deploy.operator-validator' node label")
	logf("Current value of 'nvidia.com/gpu.deploy.operator-validator=true'")
	logf("Getting current value of the 'nvidia.com/gpu.deploy.container-toolkit' node label")
	logf("Current value of 'nvidia.com/gpu.deploy.container-toolkit=true'")
	logf("Uninstalling NVIDIA driver kernel modules...")
	logf("NVIDIA driver kernel modules are not loaded (gpusim: fresh node)")
	logf("Unloading NVIDIA driver kernel modules...")
	logf("Unmounting NVIDIA driver rootfs...")
	logf("Checking if NVIDIA driver rootfs is mounted")
	_ = syscall.Unmount("/run/nvidia/driver", syscall.MNT_DETACH)
	logf("Rescheduling all GPU clients on the current node by enabling their component-specific nodeSelector labels")
	return 0
}
