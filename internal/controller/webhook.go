package controller

import (
	"crypto/rand"
	"crypto/rsa"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"log"
	"math/big"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	admissionv1 "k8s.io/api/admission/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"gpusim/internal/kube"
	"gpusim/internal/sim"
)

func serveWebhook(c *Controller) error {
	svc := envOr("SERVICE_NAME", "gpusim-controller")
	ns := c.ns
	caPEM, certPEM, keyPEM, err := selfSigned([]string{svc, svc + "." + ns, svc + "." + ns + ".svc", svc + "." + ns + ".svc.cluster.local"})
	if err != nil {
		return err
	}
	cert, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		return err
	}
	go func() {
		// keep the CA bundle in place (helm upgrades reset it)
		name := envOr("WEBHOOK_CONFIG_NAME", "gpusim-webhook")
		installed := false
		for i := 0; ; i++ {
			err := patchCABundle(c, name, caPEM)
			if err == nil && !installed {
				log.Printf("installed CA bundle into MutatingWebhookConfiguration %s", name)
				installed = true
			} else if err != nil && i%10 == 0 {
				log.Printf("waiting for MutatingWebhookConfiguration %s: %v", name, err)
			}
			if installed {
				time.Sleep(30 * time.Second)
			} else {
				time.Sleep(3 * time.Second)
			}
		}
	}()
	mux := http.NewServeMux()
	mux.HandleFunc("/mutate-pods", c.mutate)
	srv := &http.Server{Addr: envOr("WEBHOOK_LISTEN", ":8443"), Handler: mux, TLSConfig: &tls.Config{Certificates: []tls.Certificate{cert}}}
	log.Printf("admission webhook listening on %s", srv.Addr)
	return srv.ListenAndServeTLS("", "")
}

func selfSigned(dns []string) (caPEM, certPEM, keyPEM []byte, err error) {
	caKey, _ := rsa.GenerateKey(rand.Reader, 2048)
	ca := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "gpusim-webhook-ca"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().AddDate(10, 0, 0), IsCA: true,
		KeyUsage: x509.KeyUsageCertSign | x509.KeyUsageDigitalSignature, BasicConstraintsValid: true}
	caDER, err := x509.CreateCertificate(rand.Reader, ca, ca, &caKey.PublicKey, caKey)
	if err != nil {
		return
	}
	key, _ := rsa.GenerateKey(rand.Reader, 2048)
	leaf := &x509.Certificate{SerialNumber: big.NewInt(2), Subject: pkix.Name{CommonName: dns[len(dns)-2]}, DNSNames: dns,
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().AddDate(10, 0, 0),
		KeyUsage: x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
	der, err := x509.CreateCertificate(rand.Reader, leaf, ca, &key.PublicKey, caKey)
	if err != nil {
		return
	}
	caPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER})
	certPEM = pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM = pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	return
}

func patchCABundle(c *Controller, name string, ca []byte) error {
	ctx, cancel := kube.Ctx(10 * time.Second)
	defer cancel()
	cfg, err := c.cs.AdmissionregistrationV1().MutatingWebhookConfigurations().Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return err
	}
	same := true
	for _, wh := range cfg.Webhooks {
		if string(wh.ClientConfig.CABundle) != string(ca) {
			same = false
		}
	}
	if same {
		return nil
	}
	var ops []map[string]any
	for i := range cfg.Webhooks {
		ops = append(ops, map[string]any{"op": "add", "path": fmt.Sprintf("/webhooks/%d/clientConfig/caBundle", i), "value": ca})
	}
	b, _ := json.Marshal(ops)
	_, err = c.cs.AdmissionregistrationV1().MutatingWebhookConfigurations().Patch(ctx, name, types.JSONPatchType, b, metav1.PatchOptions{})
	return err
}

// ---------------------------------------------------------------------------

func (c *Controller) mutate(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var review admissionv1.AdmissionReview
	if err := json.Unmarshal(body, &review); err != nil || review.Request == nil {
		http.Error(w, "bad AdmissionReview", 400)
		return
	}
	resp := &admissionv1.AdmissionResponse{UID: review.Request.UID, Allowed: true}
	var pod corev1.Pod
	if err := json.Unmarshal(review.Request.Object.Raw, &pod); err == nil {
		if pod.Namespace == "" {
			pod.Namespace = review.Request.Namespace
		}
		if ops := c.podPatch(&pod); len(ops) > 0 {
			b, _ := json.Marshal(ops)
			pt := admissionv1.PatchTypeJSONPatch
			resp.Patch, resp.PatchType = b, &pt
		}
	}
	review.Response = resp
	review.Request = nil
	writeJSON(w, review)
}

var hamiKeys = []corev1.ResourceName{"nvidia.com/gpumem", "nvidia.com/gpumem-percentage", "nvidia.com/gpucores"}

func parseMiB(v string) int {
	if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
		return n
	}
	if q, err := resource.ParseQuantity(v); err == nil {
		return int(q.Value() / (1 << 20))
	}
	return 0
}

// fractionRequest detects Run:ai-style annotations or HAMi-style resources.
func fractionRequest(p *corev1.Pod) (*FractionRequest, int) {
	ann := p.Annotations
	frac, _ := strconv.ParseFloat(firstOf(ann["gpu-fraction"], ann["gpusim.io/gpu-fraction"]), 64)
	mem := parseMiB(firstOf(ann["gpu-memory"], ann["gpusim.io/gpu-memory"]))
	if frac > 0 || mem > 0 {
		if frac >= 1 {
			return nil, -1
		}
		return &FractionRequest{Fraction: frac, MemoryMiB: mem, Container: p.Spec.Containers[0].Name, Source: "runai-annotation"}, 0
	}
	for i, ct := range p.Spec.Containers {
		get := func(k corev1.ResourceName) int {
			if q, ok := ct.Resources.Limits[k]; ok {
				return int(q.Value())
			}
			if q, ok := ct.Resources.Requests[k]; ok {
				return int(q.Value())
			}
			return 0
		}
		m, pct, cores := get(hamiKeys[0]), get(hamiKeys[1]), get(hamiKeys[2])
		if m > 0 || pct > 0 || (cores > 0 && cores < 100) {
			return &FractionRequest{MemoryMiB: m, MemPct: pct, CoresPct: cores, Container: ct.Name, Source: "hami-resources"}, i
		}
	}
	return nil, -1
}

func firstOf(v ...string) string {
	for _, s := range v {
		if s != "" {
			return s
		}
	}
	return ""
}

func requestsGPU(ct corev1.Container) bool {
	for k := range ct.Resources.Limits {
		if strings.HasPrefix(string(k), "nvidia.com/") {
			return true
		}
	}
	for k := range ct.Resources.Requests {
		if strings.HasPrefix(string(k), "nvidia.com/") {
			return true
		}
	}
	return false
}

// "keep" workload-image mode: where the gpusim binary is placed in the pod.
const (
	injectVolume = "gpusim-bin"
	injectDir    = "/gpusim"
)

func (c *Controller) podPatch(p *corev1.Pod) []map[string]any {
	if p.Namespace == c.ns || p.Labels["app"] == reservationApp {
		return nil
	}
	ann := map[string]string{}
	for k, v := range p.Annotations {
		ann[k] = v
	}
	containers := make([]corev1.Container, len(p.Spec.Containers))
	copy(containers, p.Spec.Containers)
	var ops []map[string]any
	changedCtr := false

	fr, fidx := fractionRequest(p)
	if fr != nil {
		ct := &containers[fidx]
		for _, rl := range []corev1.ResourceList{ct.Resources.Limits, ct.Resources.Requests} {
			for _, k := range append(hamiKeys, "nvidia.com/gpu") {
				delete(rl, k)
			}
		}
		fieldEnv := func(name, key string) corev1.EnvVar {
			return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: fmt.Sprintf("metadata.annotations['%s']", key)}}}
		}
		ct.Env = append(ct.Env, fieldEnv("NVIDIA_VISIBLE_DEVICES", annGPUUUIDs), fieldEnv("GPUSIM_GPU_MEMORY_MIB", annMemoryMiB),
			fieldEnv("GPUSIM_GPU_FRACTION", annFractionApplied), fieldEnv("CUDA_DEVICE_MEMORY_LIMIT", annMemoryMiB))
		b, _ := json.Marshal(fr)
		ann[annRequest] = string(b)
		ann[annContainer] = ct.Name
		changedCtr = true
		gates := append(append([]corev1.PodSchedulingGate{}, p.Spec.SchedulingGates...), corev1.PodSchedulingGate{Name: gateName})
		ops = append(ops, map[string]any{"op": "add", "path": "/spec/schedulingGates", "value": gates})
		if p.Spec.RuntimeClassName == nil {
			ops = append(ops, map[string]any{"op": "add", "path": "/spec/runtimeClassName", "value": envOr("NVIDIA_RUNTIME_CLASS", "nvidia")})
		}
		tol := append(append([]corev1.Toleration{}, p.Spec.Tolerations...), corev1.Toleration{Key: "nvidia.com/gpu", Operator: corev1.TolerationOpExists, Effect: corev1.TaintEffectNoSchedule})
		ops = append(ops, map[string]any{"op": "add", "path": "/spec/tolerations", "value": tol})
	}

	// workload emulation: run the gpusim emulator in place of the GPU app,
	// either in the gpusim image ("replace", light) or inside the original
	// image ("keep": the real vLLM/NIM/... image is pulled and started, with
	// gpusim copied in by an init container)
	mode := envOr("SIMULATE_WORKLOADS", "known")
	keepImage := firstOf(ann["gpusim.io/workload-image"], os.Getenv("WORKLOAD_IMAGE_MODE")) == "keep"
	injected := false
	force := ann["gpusim.io/simulate"]
	if mode != "off" && force != "false" {
		for i := range containers {
			ct := &containers[i]
			isGPU := requestsGPU(*ct) || (fr != nil && ct.Name == fr.Container)
			if !isGPU {
				continue
			}
			toks := sim.Tokenize(ct.Command, ct.Args)
			kind, engine := sim.DetectEngine(ct.Image, toks)
			if force != "true" && (kind == "" || mode == "annotated") {
				continue
			}
			if force == "true" && engine == "" {
				engine = "generic"
			}
			oc, _ := json.Marshal(ct.Command)
			oa, _ := json.Marshal(ct.Args)
			ann["gpusim.io/original-image."+ct.Name] = ct.Image
			ct.Env = append(ct.Env,
				corev1.EnvVar{Name: "GPUSIM_ORIG_IMAGE", Value: ct.Image},
				corev1.EnvVar{Name: "GPUSIM_ORIG_COMMAND", Value: string(oc)},
				corev1.EnvVar{Name: "GPUSIM_ORIG_ARGS", Value: string(oa)},
				corev1.EnvVar{Name: "GPUSIM_ENGINE", Value: firstOf(ann["gpusim.io/engine"], engine)},
				corev1.EnvVar{Name: "GPUSIM_MODEL", Value: ann["gpusim.io/model"]},
				corev1.EnvVar{Name: "GPUSIM_SYNTHETIC_RPS", Value: firstOf(ann["gpusim.io/synthetic-rps"], os.Getenv("SYNTHETIC_RPS"))},
				corev1.EnvVar{Name: "GPUSIM_TIME_SCALE", Value: envOr("TIME_SCALE", "1")},
				corev1.EnvVar{Name: "GPUSIM_MAX_TRAIN_SECONDS", Value: firstOf(ann["gpusim.io/duration"], os.Getenv("MAX_TRAIN_SECONDS"))},
				corev1.EnvVar{Name: "GPUSIM_CONTROLLER_URL", Value: envOr("CONTROLLER_URL", "http://gpusim-controller."+c.ns+".svc:8080")},
				corev1.EnvVar{Name: "GPUSIM_CONTAINER_NAME", Value: ct.Name},
				corev1.EnvVar{Name: "GPUSIM_POD_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}},
				corev1.EnvVar{Name: "GPUSIM_POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}},
			)
			if keepImage {
				ct.Command = []string{injectDir + "/gpusim", "workload"}
				ct.VolumeMounts = append(ct.VolumeMounts, corev1.VolumeMount{Name: injectVolume, MountPath: injectDir, ReadOnly: true})
				injected = true
			} else {
				ct.Image = envOr("WORKLOAD_IMAGE", "docker.io/gpusim/gpusim:latest")
				ct.ImagePullPolicy = corev1.PullIfNotPresent
				ct.Command = []string{"/usr/bin/gpusim", "workload"}
			}
			for _, pr := range []**corev1.Probe{&ct.LivenessProbe, &ct.ReadinessProbe, &ct.StartupProbe} {
				if *pr != nil && (*pr).Exec != nil {
					*pr = nil
				}
			}
			changedCtr = true
			how := "gpusim image"
			if keepImage {
				how = "original image"
			}
			log.Printf("webhook: %s/%s container %s: emulating %s (%s, in the %s)", p.Namespace, firstOf(p.Name, p.GenerateName), ct.Name, engine, ann["gpusim.io/original-image."+ct.Name], how)
		}
	}
	if injected {
		// gpusim is a static binary: it runs in any image (Ubuntu, UBI, distroless)
		inits := append(append([]corev1.Container{}, p.Spec.InitContainers...), corev1.Container{
			Name:            "gpusim-inject",
			Image:           envOr("WORKLOAD_IMAGE", "docker.io/gpusim/gpusim:latest"),
			ImagePullPolicy: corev1.PullIfNotPresent,
			Command:         []string{"cp", "/usr/bin/gpusim", injectDir + "/gpusim"},
			VolumeMounts:    []corev1.VolumeMount{{Name: injectVolume, MountPath: injectDir}},
		})
		vols := append(append([]corev1.Volume{}, p.Spec.Volumes...), corev1.Volume{Name: injectVolume,
			VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
		ops = append(ops,
			map[string]any{"op": "add", "path": "/spec/initContainers", "value": inits},
			map[string]any{"op": "add", "path": "/spec/volumes", "value": vols})
	}
	if !changedCtr && len(ops) == 0 {
		return nil
	}
	if changedCtr {
		ops = append(ops, map[string]any{"op": "add", "path": "/spec/containers", "value": containers})
	}
	ops = append(ops, map[string]any{"op": "add", "path": "/metadata/annotations", "value": ann})
	return ops
}
