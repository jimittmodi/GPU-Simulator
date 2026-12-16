REGISTRY        ?= docker.io/gpusim
VERSION         ?= 0.1.0
DRIVER_VERSIONS ?= 595.91.07 580.95.05 570.195.03 550.163.01 535.274.02
DRIVER_OS       ?= debian12 ubuntu22.04 ubuntu24.04 rhel9.6
CLUSTER         ?= gpusim
OPERATOR_VER    ?= v26.7.3
PLATFORMS       ?= linux/amd64,linux/arm64
COLIMA_CPU      ?= 6
COLIMA_MEMORY   ?= 16
SKIP_DEPS       ?=

.PHONY: deps doctor test images kind-load cluster install uninstall clean push up reload smoke-test

# Check prerequisites and install or repair what is missing (Homebrew/colima on macOS).
deps:
	@COLIMA_CPU=$(COLIMA_CPU) COLIMA_MEMORY=$(COLIMA_MEMORY) hack/deps.sh --install

# Check prerequisites only; changes nothing.
doctor:
	@COLIMA_CPU=$(COLIMA_CPU) COLIMA_MEMORY=$(COLIMA_MEMORY) hack/deps.sh

test:
	docker run --rm -v "$(CURDIR)":/src -w /src -v gomodcache:/go/pkg/mod -v gobuildcache:/root/.cache/go-build \
	  golang:1.26-alpine sh -c 'go vet ./... && go test ./...'

images:
	docker build --target gpusim        -t $(REGISTRY)/gpusim:$(VERSION) --build-arg VERSION=$(VERSION) .
	docker build --target dcgm-exporter -t $(REGISTRY)/dcgm-exporter:$(VERSION) --build-arg VERSION=$(VERSION) .
	for v in $(DRIVER_VERSIONS); do \
	  docker build --target driver --build-arg VERSION=$(VERSION) --build-arg DRIVER_VERSION=$$v -t $(REGISTRY)/driver:$$v . || exit 1; \
	  for os in $(DRIVER_OS); do docker tag $(REGISTRY)/driver:$$v $(REGISTRY)/driver:$$v-$$os; done; \
	done

push:
	docker buildx build --platform $(PLATFORMS) --target gpusim -t $(REGISTRY)/gpusim:$(VERSION) --push .
	docker buildx build --platform $(PLATFORMS) --target dcgm-exporter -t $(REGISTRY)/dcgm-exporter:$(VERSION) --push .
	for v in $(DRIVER_VERSIONS); do \
	  docker buildx build --platform $(PLATFORMS) --target driver --build-arg DRIVER_VERSION=$$v \
	    $$(for os in $(DRIVER_OS); do printf -- '-t $(REGISTRY)/driver:%s-%s ' $$v $$os; done) --push . || exit 1; \
	done

cluster:
	kind get clusters | grep -qx $(CLUSTER) || kind create cluster --name $(CLUSTER) --config hack/kind-config.yaml

kind-load: images
	kind load docker-image --name $(CLUSTER) $(REGISTRY)/gpusim:$(VERSION) $(REGISTRY)/dcgm-exporter:$(VERSION) \
	  $$(for v in $(DRIVER_VERSIONS); do echo $(REGISTRY)/driver:$$v-debian12; done)

install:
	helm upgrade --install gpusim charts/gpusim -n gpusim --create-namespace \
	  --set image.repository=$(REGISTRY)/gpusim --set image.tag=$(VERSION) --wait
	helm repo add nvidia https://helm.ngc.nvidia.com/nvidia >/dev/null 2>&1 || true
	helm repo update nvidia >/dev/null
	helm upgrade --install gpu-operator nvidia/gpu-operator --version $(OPERATOR_VER) -n gpu-operator --create-namespace \
	  -f deploy/gpu-operator-values.yaml \
	  --set driver.repository=$(REGISTRY) --set toolkit.repository=$(REGISTRY) --set devicePlugin.repository=$(REGISTRY) \
	  --set gfd.repository=$(REGISTRY) --set migManager.repository=$(REGISTRY) --set validator.repository=$(REGISTRY) \
	  --set dcgmExporter.repository=$(REGISTRY) --set driver.manager.repository=$(REGISTRY) \
	  --set toolkit.version=$(VERSION) --set devicePlugin.version=$(VERSION) --set gfd.version=$(VERSION) \
	  --set migManager.version=$(VERSION) --set validator.version=$(VERSION) --set dcgmExporter.version=$(VERSION) \
	  --set driver.manager.version=$(VERSION)

# SKIP_DEPS=1 skips the prerequisite step.
up: $(if $(SKIP_DEPS),,deps) cluster kind-load install

uninstall:
	-helm uninstall gpu-operator -n gpu-operator
	-helm uninstall gpusim -n gpusim

clean:
	kind delete cluster --name $(CLUSTER)

# Dev loop: rebuild, load into kind and restart every pod running gpusim code.
reload: kind-load
	kubectl -n gpusim rollout restart deploy/gpusim-controller ds/gpusim-agent
	kubectl -n gpu-operator delete pod -l 'app in (nvidia-driver-daemonset,nvidia-mig-manager,nvidia-device-plugin-daemonset,gpu-feature-discovery,nvidia-dcgm-exporter,nvidia-container-toolkit-daemonset,nvidia-operator-validator)' --wait=false

smoke-test:
	hack/smoke-test.sh
