package hw

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRenderNVML(t *testing.T) {
	m, err := Lookup("H100")
	if err != nil {
		t.Fatal(err)
	}
	hw := NewNodeHardware("node-a", m, 2)
	s := &Snapshot{Hardware: hw, Mig: &MigState{Config: "all-1g.10gb", GPUs: map[int]MigGPU{
		1: BuildMigGPU(m, hw.GPUs[1].UUID, map[string]int{"1g.10gb": 2}),
	}}}

	out := RenderNVML(s)
	if strings.Contains(out, "\ndriver\t") {
		t.Fatalf("driver line present before the driver is loaded:\n%s", out)
	}
	s.Driver = &Driver{Version: "595.91.07", CUDA: "13.2"}
	out = RenderNVML(s)
	for _, want := range []string{
		"driver\t595.91.07\t13020\n",
		"migconfig\tall-1g.10gb\n",
		"model\tH100\tNVIDIA H100 80GB HBM3\thopper\t81559\t132\t9\t0\t",
		"profile\t1g.10gb\t0\t19\t1\t1\t7\t",
		"profile\t7g.80gb\t4\t0\t7\t8\t1\t",
		"gpu\t0\t" + hw.GPUs[0].UUID + "\t",
		"mig\t1\t1\t0\t0\t1g.10gb\t" + MigUUID(hw.GPUs[1].UUID, 1) + "\n",
		"mig\t1\t2\t0\t1\t1g.10gb\t" + MigUUID(hw.GPUs[1].UUID, 2) + "\n",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestNVMLProfileEnum(t *testing.T) {
	m, _ := Lookup("H100")
	want := map[string]int{"1g.10gb": 0, "1g.10gb+me": 7, "1g.20gb": 9, "2g.20gb": 1, "3g.40gb": 2, "4g.40gb": 3, "7g.80gb": 4}
	for name, e := range want {
		p := m.Profile(name)
		if p == nil {
			t.Fatalf("no profile %s", name)
		}
		if got := NVMLProfileEnum(*p); got != e {
			t.Errorf("%s: enum %d, want %d", name, got, e)
		}
	}
}

func TestWriteSysfs(t *testing.T) {
	m, _ := Lookup("H100")
	dir := t.TempDir()
	if err := WriteSysfs(dir, NewNodeHardware("n", m, 2)); err != nil {
		t.Fatal(err)
	}
	for f, want := range map[string]string{
		"sysfs/bus/pci/devices/0000:18:00.0/vendor": "0x10de\n",
		"sysfs/bus/pci/devices/0000:18:00.0/device": "0x2330\n",
		"sysfs/bus/pci/devices/0000:2a:00.0/class":  "0x030200\n",
		"sysfs/dmi/id/product_name":                 "gpusim-h100-hgx\n",
	} {
		b, err := os.ReadFile(filepath.Join(dir, f))
		if err != nil || string(b) != want {
			t.Errorf("%s = %q (%v), want %q", f, b, err, want)
		}
	}
}

func TestWriteProcfs(t *testing.T) {
	dir := t.TempDir()
	if err := WriteProcfs(dir, 8); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(dir, "procfs/driver/nvidia-caps/mig-minors"))
	s := string(b)
	// the NVIDIA driver's numbering
	for _, want := range []string{"config 1\n", "monitor 2\n", "gpu0/gi0/access 3\n", "gpu0/gi0/ci0/access 4\n",
		"gpu0/gi1/access 12\n", "gpu1/gi0/access 138\n", "gpu7/gi14/ci7/access 1082\n"} {
		if !strings.Contains(s, want) {
			t.Errorf("mig-minors lacks %q", want)
		}
	}
	if MigMinorsMax(8) != 1082 {
		t.Errorf("MigMinorsMax(8) = %d", MigMinorsMax(8))
	}
}

func TestMigGIFromMinor(t *testing.T) {
	for _, c := range []struct{ gpu, gi int }{{0, 0}, {0, 1}, {4, 7}, {7, 14}} {
		g, gi, ok := MigGIFromMinor(migGIMinor(c.gpu, c.gi))
		if !ok || g != c.gpu || gi != c.gi {
			t.Errorf("minor of gpu%d/gi%d -> %d/%d %v", c.gpu, c.gi, g, gi, ok)
		}
	}
	if _, _, ok := MigGIFromMinor(migGIMinor(1, 2) + 1); ok {
		t.Error("a compute-instance minor mapped to a GPU instance")
	}
}
