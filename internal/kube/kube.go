// Package kube has small Kubernetes helpers shared by the components.
package kube

import (
	"context"
	"encoding/json"
	"os"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

// Client returns an in-cluster client, falling back to KUBECONFIG.
func Client() (*kubernetes.Clientset, error) {
	cfg, err := rest.InClusterConfig()
	if err != nil {
		kc := os.Getenv("KUBECONFIG")
		if kc == "" {
			kc = clientcmd.RecommendedHomeFile
		}
		cfg, err = clientcmd.BuildConfigFromFlags("", kc)
		if err != nil {
			return nil, err
		}
	}
	cfg.QPS, cfg.Burst = 20, 40
	return kubernetes.NewForConfig(cfg)
}

// Ctx returns a context with timeout.
func Ctx(d time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), d)
}

// PatchNodeLabels sets (value != nil) or removes (nil) labels.
func PatchNodeLabels(cs *kubernetes.Clientset, node string, labels map[string]*string) error {
	body, _ := json.Marshal(map[string]any{"metadata": map[string]any{"labels": labels}})
	ctx, cancel := Ctx(15 * time.Second)
	defer cancel()
	_, err := cs.CoreV1().Nodes().Patch(ctx, node, types.MergePatchType, body, metav1.PatchOptions{})
	return err
}

// GetNode fetches a node.
func GetNode(cs *kubernetes.Clientset, node string) (*corev1.Node, error) {
	ctx, cancel := Ctx(15 * time.Second)
	defer cancel()
	return cs.CoreV1().Nodes().Get(ctx, node, metav1.GetOptions{})
}

// S returns a pointer to s.
func S(s string) *string { return &s }

// Event records a Kubernetes event on an object (best effort).
func Event(cs *kubernetes.Clientset, ns string, ref corev1.ObjectReference, reason, msg, typ string) {
	ctx, cancel := Ctx(5 * time.Second)
	defer cancel()
	now := metav1.Now()
	if ns == "" {
		ns = "default"
	}
	_, _ = cs.CoreV1().Events(ns).Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{GenerateName: ref.Name + ".", Namespace: ns},
		InvolvedObject: ref, Reason: reason, Message: msg, Type: typ,
		Source:         corev1.EventSource{Component: "gpusim"},
		FirstTimestamp: now, LastTimestamp: now, Count: 1,
	}, metav1.CreateOptions{})
}
