package operands

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"gpusim/internal/api"
	"gpusim/internal/hw"
	"gpusim/internal/metrics"
)

// DCGMExporter implements a dcgm-exporter compatible /metrics endpoint for
// this node, backed by the gpusim controller.
func DCGMExporter(args []string) int {
	listen := envOr("DCGM_EXPORTER_LISTEN", ":9400")
	node := os.Getenv("NODE_NAME")
	fmt.Printf("time=%q level=INFO msg=\"Starting dcgm-exporter\" Version=4.7.0-4.9.0 (gpusim)\n", time.Now().UTC().Format(time.RFC3339))
	fmt.Printf("time=%q level=INFO msg=\"Kubernetes metrics collection enabled!\"\n", time.Now().UTC().Format(time.RFC3339))
	client := &http.Client{Timeout: 3 * time.Second}
	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		if _, err := hw.Load(""); err != nil {
			http.Error(w, "NVML not available", 503)
			return
		}
		fmt.Fprintln(w, "OK")
	})
	http.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		n := node
		if n == "" {
			if snap, err := hw.Load(""); err == nil {
				n = snap.Hardware.Node
			}
		}
		resp, err := client.Get(api.BaseURL() + "/api/v1/nodes/" + n + "/metrics")
		if err == nil && resp.StatusCode == 200 {
			defer resp.Body.Close()
			io.Copy(w, resp.Body)
			return
		}
		if resp != nil {
			resp.Body.Close()
		}
		snap, err := hw.Load("")
		if err != nil {
			http.Error(w, err.Error(), 503)
			return
		}
		io.WriteString(w, metrics.Render([]*api.NodeState{api.IdleState(snap)}))
	})
	fmt.Printf("time=%q level=INFO msg=\"Starting webserver\" address=%s\n", time.Now().UTC().Format(time.RFC3339), listen)
	if err := http.ListenAndServe(listen, nil); err != nil {
		fmt.Println("error:", err)
		return 1
	}
	return 0
}
