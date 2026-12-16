#!/usr/bin/env bash
# Checks everything `make up` needs and, with --install, fixes what it can.
#
#   hack/deps.sh            check only, change nothing      (make doctor)
#   hack/deps.sh --install  install / repair what is missing (make deps, run by make up)
#
# Automatic fixes use Homebrew and colima on macOS. On Linux the script only
# checks and prints the command to run, because fixes there need sudo and the
# package manager varies.
#
# Environment: COLIMA_CPU (6), COLIMA_MEMORY in GiB (16), MIN_KIND (0.31.0).
# Written for the bash 3.2 that ships with macOS.
set -uo pipefail
cd "$(dirname "$0")/.." 2>/dev/null || true

MODE=check
[ "${1:-}" = "--install" ] && MODE=install

COLIMA_CPU=${COLIMA_CPU:-6}
COLIMA_MEMORY=${COLIMA_MEMORY:-16}
MIN_KIND=${MIN_KIND:-0.31.0}     # first kind release whose default node image is Kubernetes 1.35
MIN_CPU=4
MIN_MEM_GIB=8
INOTIFY_INSTANCES=512            # kind's recommendation for multi-node clusters
INOTIFY_WATCHES=524288

OS=$(uname -s)
DOCKER_CFG_DIR=${DOCKER_CONFIG:-$HOME/.docker}
DOCKER_CFG=$DOCKER_CFG_DIR/config.json
FAILED=0
WARNED=0

ok()   { printf '  \033[32m✔\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; WARNED=1; }
bad()  { printf '  \033[31m✘\033[0m %s\n' "$*"; FAILED=1; }
fix()  { printf '  \033[36m→\033[0m %s\n' "$*"; }
hint() { printf '      %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

# ver_ge A B: true when version A >= B (numeric x.y.z, leading "v" ignored)
ver_ge() {
  local a=${1#v} b=${2#v}
  [ "$(printf '%s\n%s\n' "$b" "$a" | sort -t. -k1,1n -k2,2n -k3,3n | head -1)" = "$b" ]
}

can_brew() { [ "$MODE" = install ] && [ "$OS" = Darwin ] && have brew; }

brew_do() { # verb formula
  fix "brew $1 $2"
  brew "$1" "$2" >/dev/null 2>&1
}

# need_tool <command> <brew formula> <install docs URL>
need_tool() {
  local cmd=$1 formula=$2 url=$3
  if have "$cmd"; then
    ok "$cmd ($(command -v "$cmd"))"
    return 0
  fi
  if can_brew && brew_do install "$formula" && have "$cmd"; then
    ok "$cmd installed"
    return 0
  fi
  bad "$cmd not found"
  if [ "$OS" = Darwin ]; then hint "brew install $formula"; else hint "see $url"; fi
  return 1
}

echo "== gpusim prerequisites ($MODE mode)"

# --- Project folder ----------------------------------------------------------
# macOS privacy protection (TCC) blocks terminals from Documents, Desktop and
# Downloads until the app is allowed. Every later step would fail obscurely.
if ! ls . >/dev/null 2>&1; then
  bad "cannot read the project folder ($PWD): Operation not permitted"
  if [ "$OS" = Darwin ]; then
    hint "macOS is blocking this terminal app from the folder. Either:"
    hint "  System Settings > Privacy & Security > Files & Folders: allow your terminal app,"
    hint "  then quit it (Cmd+Q) and reopen; or reset it and click Allow when asked:"
    hint "  tccutil reset All <bundle id>   (VS Code: com.microsoft.VSCode)"
  fi
  exit 1
fi
ok "project folder is readable"

# --- Package manager ----------------------------------------------------------
if [ "$OS" = Darwin ]; then
  if have brew; then
    ok "Homebrew ($(brew --prefix))"
  elif [ "$MODE" = install ]; then
    warn "Homebrew not found: missing tools will be reported, not installed (https://brew.sh)"
  fi
fi

# --- CLI tools ----------------------------------------------------------------
need_tool docker  docker          https://docs.docker.com/engine/install/
need_tool kubectl kubernetes-cli  https://kubernetes.io/docs/tasks/tools/
need_tool helm    helm            https://helm.sh/docs/intro/install/
if need_tool kind kind https://kind.sigs.k8s.io/docs/user/quick-start/#installation; then
  kv=$(kind version 2>/dev/null | grep -Eo 'v[0-9]+\.[0-9]+\.[0-9]+' | head -1)
  if [ -n "$kv" ] && ! ver_ge "$kv" "$MIN_KIND"; then
    if can_brew && brew_do upgrade kind; then
      ok "kind upgraded to $(kind version | grep -Eo 'v[0-9.]+' | head -1)"
    else
      bad "kind $kv is older than v$MIN_KIND (needed for Kubernetes 1.35 node images)"
      hint "brew upgrade kind   (or download a newer release)"
    fi
  else
    ok "kind ${kv:-?} >= v$MIN_KIND"
  fi
fi

if ! have docker; then
  echo "Docker CLI is missing; skipping the remaining Docker checks."
  exit 1
fi

# --- Docker credential helper ---------------------------------------------------
# A leftover "credsStore" (for example "desktop" after Docker Desktop is removed)
# makes every pull fail, even of public images.
if [ -f "$DOCKER_CFG" ]; then
  cs=$(sed -n 's/.*"credsStore"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$DOCKER_CFG" | head -1)
  if [ -z "$cs" ]; then
    ok "Docker credential store: none configured"
  elif have "docker-credential-$cs"; then
    ok "Docker credential store: $cs"
  elif [ "$cs" = osxkeychain ] && can_brew && brew_do install docker-credential-helper && have docker-credential-osxkeychain; then
    ok "installed docker-credential-osxkeychain"
  elif [ "$MODE" = install ] && have python3; then
    cp "$DOCKER_CFG" "$DOCKER_CFG.bak-$cs"
    fix "removing \"credsStore\": \"$cs\" from $DOCKER_CFG (helper docker-credential-$cs is missing; backup: $DOCKER_CFG.bak-$cs)"
    if python3 - "$DOCKER_CFG" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p))
c.pop("credsStore", None)
json.dump(c, open(p, "w"), indent=2)
PY
    then ok "Docker credential store removed (public pulls work; docker login stores in config.json)"
    else bad "could not edit $DOCKER_CFG"; fi
  else
    bad "Docker config uses credsStore \"$cs\" but docker-credential-$cs is not installed (every pull fails)"
    hint "remove the \"credsStore\" line from $DOCKER_CFG, or install the helper"
  fi
fi

# --- Docker engine ----------------------------------------------------------------
docker_up() { docker info >/dev/null 2>&1; }
if docker_up; then
  ok "Docker engine reachable (context: $(docker context show 2>/dev/null || echo default))"
elif [ "$OS" = Darwin ]; then
  if ! have colima && [ -d /Applications/Docker.app ]; then
    bad "Docker engine not running"
    hint "start Docker Desktop, or: brew install colima && colima start --cpu $COLIMA_CPU --memory $COLIMA_MEMORY"
  elif [ "$MODE" = install ] && { have colima || { can_brew && brew_do install colima; }; }; then
    fix "colima start --cpu $COLIMA_CPU --memory $COLIMA_MEMORY"
    if colima start --cpu "$COLIMA_CPU" --memory "$COLIMA_MEMORY" && docker_up; then
      ok "Docker engine started (colima)"
    else
      bad "colima did not start; see 'colima status' and 'colima start' output above"
    fi
  else
    bad "Docker engine not running"
    hint "brew install colima && colima start --cpu $COLIMA_CPU --memory $COLIMA_MEMORY"
  fi
else
  bad "Docker engine not reachable"
  hint "sudo systemctl start docker   (and add yourself to the docker group)"
fi

if ! docker_up; then
  echo "Docker engine is not available; skipping the remaining checks."
  exit 1
fi

# --- BuildKit (buildx) ----------------------------------------------------------------
# The Dockerfile uses BuildKit features ($BUILDPLATFORM, cache mounts). The legacy
# builder fails with: failed to parse platform : "" is an invalid OS component.
if docker buildx version >/dev/null 2>&1; then
  ok "docker buildx ($(docker buildx version 2>/dev/null | awk '{print $2}'))"
elif can_brew && brew_do install docker-buildx; then
  mkdir -p "$DOCKER_CFG_DIR/cli-plugins"
  fix "linking docker-buildx into $DOCKER_CFG_DIR/cli-plugins"
  ln -sfn "$(brew --prefix)/opt/docker-buildx/bin/docker-buildx" "$DOCKER_CFG_DIR/cli-plugins/docker-buildx"
  if docker buildx version >/dev/null 2>&1; then ok "docker buildx installed"; else bad "docker buildx still not found by docker"; fi
else
  bad "docker buildx (BuildKit) not available: image builds fail"
  if [ "$OS" = Darwin ]; then
    hint "brew install docker-buildx && ln -sfn \$(brew --prefix)/opt/docker-buildx/bin/docker-buildx $DOCKER_CFG_DIR/cli-plugins/docker-buildx"
  else
    hint "install your distribution's docker-buildx-plugin package"
  fi
fi

# --- Engine resources ---------------------------------------------------------------
ncpu=$(docker info --format '{{.NCPU}}' 2>/dev/null || echo 0)
mem=$(docker info --format '{{.MemTotal}}' 2>/dev/null || echo 0)
mem_gib=$(( mem / 1073741824 ))
if [ "$ncpu" -lt "$MIN_CPU" ] || [ "$mem_gib" -lt "$((MIN_MEM_GIB - 1))" ]; then
  warn "Docker engine has $ncpu CPUs / ${mem_gib} GiB; the 5-node cluster wants >= $MIN_CPU CPUs / $MIN_MEM_GIB GiB"
  have colima && hint "colima stop && colima start --cpu $COLIMA_CPU --memory $COLIMA_MEMORY"
else
  ok "Docker engine resources: $ncpu CPUs, ${mem_gib} GiB"
fi

# --- inotify limits -----------------------------------------------------------------
# kind nodes share the engine's kernel. Too few inotify instances make kubelet and
# pods fail with "too many open files" on multi-node clusters.
read_sysctl() { # name -> value, read where the kind nodes run
  if [ "$OS" = Linux ]; then
    cat "/proc/sys/fs/inotify/$1" 2>/dev/null
  elif have colima && colima status >/dev/null 2>&1; then
    colima ssh -- cat "/proc/sys/fs/inotify/$1" 2>/dev/null
  fi
}
inst=$(read_sysctl max_user_instances)
watches=$(read_sysctl max_user_watches)
if [ -z "$inst" ]; then
  warn "could not read inotify limits of the Docker engine; if pods fail with 'too many open files', raise fs.inotify.max_user_instances to $INOTIFY_INSTANCES"
elif [ "$inst" -ge "$INOTIFY_INSTANCES" ] && [ "${watches:-0}" -ge "$INOTIFY_WATCHES" ]; then
  ok "inotify limits: instances=$inst watches=$watches"
else
  want="fs.inotify.max_user_instances=$(( inst > INOTIFY_INSTANCES ? inst : INOTIFY_INSTANCES )) fs.inotify.max_user_watches=$(( ${watches:-0} > INOTIFY_WATCHES ? ${watches:-0} : INOTIFY_WATCHES ))"
  if [ "$MODE" = install ] && [ "$OS" = Darwin ] && have colima; then
    fix "colima ssh -- sudo sysctl -w $want   (resets when colima restarts; make up re-applies it)"
    if colima ssh -- sudo sysctl -w $want >/dev/null; then ok "inotify limits raised"; else bad "could not raise inotify limits"; fi
  else
    bad "inotify limits too low (instances=$inst watches=$watches): pods will fail with 'too many open files'"
    if [ "$OS" = Linux ]; then hint "sudo sysctl -w $want"; else hint "colima ssh -- sudo sysctl -w $want"; fi
  fi
fi

echo
if [ "$FAILED" = 1 ]; then
  echo "Some prerequisites are missing (see ✘ above)."
  [ "$MODE" = check ] && echo "Run 'make deps' to install or fix what can be done automatically."
  exit 1
fi
[ "$WARNED" = 1 ] && echo "Prerequisites OK, with warnings." || echo "All prerequisites OK."
