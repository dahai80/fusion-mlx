#!/usr/bin/env bash
# star.sh — fusion-mlx lifecycle manager (start/stop/restart/status/log/tune/doctor)
# Keeps fusion-mlx at peak performance on Apple Silicon

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="${PROJ_DIR}/.venv"
ACTIVATE="${VENV}/bin/activate"
LOG_DIR="${HOME}/.fusion-mlx/logs"
SETTINGS="${HOME}/.fusion-mlx/settings.json"
PORT=11434
HOST="${FUSION_HOST:-127.0.0.1}"
HF_MIRROR_DEFAULT="https://hf-mirror.com"

# #1804: pin loopback out of any proxy. macOS SystemConfiguration proxies
# (e.g. Clash on 127.0.0.1:7897) are honored by Python's urllib.getproxies()
# and httpx trust_env even with no proxy env vars set — loopback traffic to
# the server then routes through the proxy (intermittent 503/hang, health
# probes ~1.3s vs 0.01s). curl is unaffected, which made it look flaky.
# Exported at script scope so every child (serve, watchdog, tune, doctor)
# inherits it; clients on other stacks need the same two lines.
export no_proxy="127.0.0.1,localhost,::1"
export NO_PROXY="127.0.0.1,localhost,::1"

# OPS-P3-4 (#0907 audit): start.sh hardcoded --log-level INFO, so the
# settings.json server.log_level field (written by `tune` and the admin
# panel) was dead — an operator who set log_level=DEBUG in settings got
# reset to INFO on every start. Resolve it here so the settings value
# takes effect (validated against the CLI's 4 allowed levels, default INFO).
_resolve_log_level() {
    local level="INFO"
    if [[ -f "${SETTINGS}" ]]; then
        local raw
        raw=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); print(d.get('server',{}).get('log_level','INFO'))" 2>/dev/null || echo "INFO")
        case "${raw}" in
            DEBUG|debug) level="DEBUG" ;;
            INFO|info) level="INFO" ;;
            WARNING|warning) level="WARNING" ;;
            ERROR|error) level="ERROR" ;;
            *) level="INFO" ;;
        esac
    fi
    echo "${level}"
}

# ── Colors ──────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'

log_info()  { printf "${GREEN}[INFO]${NC}  %s\n" "$*"; }
log_warn()  { printf "${YELLOW}[WARN]${NC}  %s\n" "$*"; }
log_error() { printf "${RED}[ERROR]${NC} %s\n" "$*"; }
log_step()  { printf "${CYAN}[STEP]${NC}  %s\n" "$*"; }

# ── Read mirror config from settings.json ────────────────────────────
# Priority: HF_MIRROR env var > settings.json huggingface.endpoint > default
resolve_hf_mirror() {
    if [[ -n "${HF_MIRROR:-}" ]]; then
        log_info "HF mirror from env: ${HF_MIRROR}"
        return 0
    fi
    if [[ -f "${SETTINGS}" ]]; then
        local endpoint
        endpoint=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); print(d.get('huggingface',{}).get('endpoint',''))" 2>/dev/null || echo "")
        if [[ -n "${endpoint}" ]]; then
            HF_MIRROR="${endpoint}"
            log_info "HF mirror from config: ${HF_MIRROR}"
            return 0
        fi
    fi
    HF_MIRROR="${HF_MIRROR_DEFAULT}"
    log_info "HF mirror from default: ${HF_MIRROR}"
}

# ── Read API key from settings.json ─────────────────────────────────
# #1492: the env var is NOT an operator input — settings.json auth.api_key
# is the only operator-facing key source. The export below (into the server
# process) is internal sidecar transport so --model-dir launches keep the
# bearer out of argv/ps.
resolve_api_key() {
    API_KEY_SOURCE="none"
    if [[ -f "${SETTINGS}" ]]; then
        local key
        # #2034: json null (Keychain-migrated settings) used to print the
        # string "None" and pass the -n check; coerce null/None to empty.
        key=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); v=d.get('auth',{}).get('api_key') or d.get('api_key') or ''; print(v if isinstance(v,str) else '')" 2>/dev/null || echo "")
        if [[ -n "${key}" ]]; then
            API_KEY="${key}"
            API_KEY_SOURCE="settings"
            return 0
        fi
    fi
    # #2176: Keychain lookup is now the DEFAULT, not a FUSION_KEYCHAIN=on
    # opt-in. The old `== "on"` gate was dead code — no start.sh path ever
    # sets FUSION_KEYCHAIN, so after #770 clears plaintext from settings.json
    # every restart regenerated a first-run key instead of reusing the stored
    # one (observed as ~5k gateway 401s/day, fusion-gateway#1008). Opt out
    # explicitly with FUSION_KEYCHAIN=off. Same service/account as
    # fusion_mlx.admin.keychain. The credential is never logged (only
    # API_KEY_SOURCE: settings/keychain/none).
    if [[ "${FUSION_KEYCHAIN:-}" != "off" ]] && command -v security >/dev/null 2>&1; then
        local kc
        kc=$(security find-generic-password -s fusion-mlx.api-key -a fusion-mlx -w 2>/dev/null || echo "")
        if [[ -n "${kc}" ]]; then
            API_KEY="${kc}"
            API_KEY_SOURCE="keychain"
            return 0
        fi
    fi
    API_KEY=""
}

# ── curl with optional auth ─────────────────────────────────────────
auth_curl() {
    if is_uds; then
        local sock
        sock="$(uds_socket)"
        if [[ -n "${API_KEY:-}" ]]; then
            curl -sf --unix-socket "${sock}" -H "Authorization: Bearer ${API_KEY}" "$@"
        else
            curl -sf --unix-socket "${sock}" "$@"
        fi
    else
        if [[ -n "${API_KEY:-}" ]]; then
            curl -sf -H "Authorization: Bearer ${API_KEY}" "$@"
        else
            curl -sf "$@"
        fi
    fi
}

# ── UDS listen mode (#351) ───────────────────────────────────────────
# FUSION_HOST=unix:/path/to.sock -> listen on a Unix Domain Socket so
# only a process with filesystem access to the socket can reach MLX
# (physical isolation on top of the #349/#350 auth chain). Default TCP
# loopback is unchanged.
is_uds() { [[ "${HOST}" == unix:* ]]; }
uds_socket() { echo "${HOST#unix:}"; }

base_url() {
    if is_uds; then
        echo "http://localhost"
    else
        echo "http://${HOST}:${PORT}"
    fi
}

health_curl() {
    if is_uds; then
        curl -sf --unix-socket "$(uds_socket)" http://localhost/health
    else
        curl -sf "http://${HOST}:${PORT}/health"
    fi
}

# R-17 (#811): readiness probe. /health always returns 200 (even while
# preloading), so wait_healthy reported success with zero models ready and
# downstream failover misjudged the node as serving. /health/ready returns
# 503 during preload and 200 once the pool is up, so this is the correct
# gate for "server is actually accepting inference".
ready_curl() {
    if is_uds; then
        curl -sf --unix-socket "$(uds_socket)" http://localhost/health/ready
    else
        curl -sf "http://${HOST}:${PORT}/health/ready"
    fi
}

host_port_args() {
    if is_uds; then
        echo "--host ${HOST}"
    else
        echo "--host ${HOST} --port ${PORT}"
    fi
}

# ── Activate venv ───────────────────────────────────────────────────
ensure_venv() {
    if [[ ! -f "${ACTIVATE}" ]]; then
        log_error "Virtualenv not found at ${VENV}"
        exit 1
    fi
    source "${ACTIVATE}"
}

# ── Check if server is running ──────────────────────────────────────
# OP-899: ps scan can false-negative when setproctitle argv is collapsed
# or server.json is stale. Fall back to lsof on the listen port so a
# genuinely stuck server is still reachable for stop/restart.
is_running() {
    if is_uds; then
        fusion-mlx ps 2>/dev/null | /usr/bin/grep -Fq "$(uds_socket)" && return 0
        lsof "$(uds_socket)" 2>/dev/null | /usr/bin/grep -q "LISTEN" && return 0
        return 1
    fi
    if fusion-mlx ps 2>/dev/null | /usr/bin/grep -q "${PORT}"; then
        return 0
    fi
    lsof -iTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null | tail -n +2 | /usr/bin/grep -q . && return 0
    return 1
}

get_pid() {
    local pid=""
    if is_uds; then
        pid=$(fusion-mlx ps 2>/dev/null | /usr/bin/grep -F "$(uds_socket)" | awk '{print $1}' | head -1)
    else
        pid=$(fusion-mlx ps 2>/dev/null | /usr/bin/grep "${PORT}" | awk '{print $1}' | head -1)
    fi
    if [[ -z "${pid}" ]]; then
        pid=$(lsof -iTCP:"${PORT}" -sTCP:LISTEN -t 2>/dev/null | head -1)
    fi
    echo "${pid}"
}

# ── Wait for healthy ────────────────────────────────────────────────
wait_healthy() {
    local timeout="${1:-60}"
    local elapsed=0
    while (( elapsed < timeout )); do
        if ready_curl >/dev/null 2>&1; then
            log_info "Server is ready (took ${elapsed}s)"
            return 0
        fi
        sleep 2
        (( elapsed += 2 ))
    done
    log_error "Server did not become ready within ${timeout}s"
    return 1
}

# ── Preflight checks ────────────────────────────────────────────────
preflight() {
    log_step "Preflight checks"
    ensure_venv

    # Check port conflict: only block if a NON-fusion process holds the port.
    # The server process may show as "fusion-mlx-server" (setproctitle) or
    # "python"/"Python" (binary name) depending on whether setproctitle is
    # installed — match both so a restart never false-flags itself.
    local _occupants
    _occupants=$(lsof -iTCP:"${PORT}" -sTCP:LISTEN -P -n 2>/dev/null | tail -n +2 || true)
    if [[ -n "${_occupants}" ]] && ! echo "${_occupants}" | /usr/bin/grep -qiE "fusion-mlx|python"; then
        log_warn "Port ${PORT} occupied by another process:"
        echo "${_occupants}" | head -3
        log_error "Free port ${PORT} first, or change PORT in this script"
        exit 1
    fi

    # #1447: port-registry self-check — fail at start when this service's
    # port is not registered, instead of being caught later by CI check-ports.
    # Missing registry file = warn + continue (standalone deploy); the
    # check itself can be bypassed with FUSION_SKIP_REGISTRY_CHECK=1.
    local SERVICE="fusion-mlx"
    local REGISTRY="${FUSION_REGISTRY:-$HOME/fusion/architecture/port-registry.yaml}"
    if [ ! -f "$REGISTRY" ]; then
        log_warn "port-registry.yaml not found at $REGISTRY — registry self-check skipped"
    elif ! /usr/bin/grep -A3 "^  ${SERVICE}:" "$REGISTRY" 2>/dev/null | /usr/bin/grep -q "port: $PORT$"; then
        if [ "${FUSION_SKIP_REGISTRY_CHECK:-}" != "1" ]; then
            log_error "port $PORT for ${SERVICE} not registered in $REGISTRY — refusing to start"
            exit 1
        fi
        log_warn "registry check bypassed (FUSION_SKIP_REGISTRY_CHECK=1)"
    fi

    # Ensure log directory
    mkdir -p "${LOG_DIR}"

    # Resolve HF mirror from config, then set env
    resolve_hf_mirror
    resolve_api_key
    export HF_ENDPOINT="${HF_MIRROR}"
    export HUGGINGFACE_HUB_CACHE="${HOME}/.fusion-mlx/models"

    # #1220: union-web shell registration. Optional settings.json block
    # {"shell": {"gateway_url": ..., "gateway_admin_key": ...}} — env vars
    # win. Present gateway_url + key makes the server register web/manifest
    # with the gateway and heartbeat (fusion_mlx/shell_registry.py).
    if [[ -z "${FUSION_SHELL_GATEWAY_URL:-}" && -f "${SETTINGS:-}" ]]; then
        shell_gw=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('shell',{}).get('gateway_url',''))" 2>/dev/null || echo "")
        [[ -n "${shell_gw}" ]] && export FUSION_SHELL_GATEWAY_URL="${shell_gw}"
    fi
    if [[ -z "${FUSION_GATEWAY_ADMIN_KEY:-}" && -f "${SETTINGS:-}" ]]; then
        shell_key=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('shell',{}).get('gateway_admin_key',''))" 2>/dev/null || echo "")
        [[ -n "${shell_key}" ]] && export FUSION_GATEWAY_ADMIN_KEY="${shell_key}"
    fi
    if [[ -n "${FUSION_SHELL_GATEWAY_URL:-}" && -n "${FUSION_GATEWAY_ADMIN_KEY:-}" ]]; then
        log_info "Union-web shell registration enabled (gateway=${FUSION_SHELL_GATEWAY_URL})"
    fi

    # Abort-KV re-seed: persist aborted requests' live KV to disk so a
    # client retry (new request_id, same prompt) can re-seed instead of
    # re-prefilling. Optional settings.json block
    # {"kv_checkpoint": {"interval": 256}} — env var wins; 0/absent = off.
    if [[ -z "${FUSION_MLX_KV_CHECKPOINT_INTERVAL:-}" && -f "${SETTINGS:-}" ]]; then
        kv_ckpt=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('kv_checkpoint',{}).get('interval',''))" 2>/dev/null || echo "")
        [[ -n "${kv_ckpt}" ]] && export FUSION_MLX_KV_CHECKPOINT_INTERVAL="${kv_ckpt}"
    fi
    # M9 agent-facing KV segment drop (arXiv 2610.28577). Optional
    # settings.json key {"kv_drop_api": true} — env var wins; absent = off.
    # The route 404s without this, so the flag must survive restarts.
    if [[ -z "${FUSION_MLX_KV_DROP_API:-}" && -f "${SETTINGS:-}" ]]; then
        kv_drop=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); v=d.get('kv_drop_api', False); print('1' if (v is True or (isinstance(v,dict) and v.get('enabled'))) else '')" 2>/dev/null || echo "")
        [[ -n "${kv_drop}" ]] && export FUSION_MLX_KV_DROP_API="${kv_drop}"
    fi
    if [[ -z "${FUSION_MLX_GENERATE_TIMEOUT_S:-}" && -f "${SETTINGS:-}" ]]; then
        gen_to=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('generate_timeout_s',''))" 2>/dev/null || echo "")
        [[ -n "${gen_to}" ]] && export FUSION_MLX_GENERATE_TIMEOUT_S="${gen_to}"
    fi
    # #1332: image worker load-hang fast-fail window (default 120s). A cold
    # image model load under heavy co-resident LLM load can legitimately
    # exceed 120s on this box. Optional settings.json key
    # {"image_load_timeout_s": 300}; env var wins. <= 0 disables the window.
    if [[ -z "${FUSION_IMAGE_LOAD_TIMEOUT:-}" && -f "${SETTINGS:-}" ]]; then
        img_lt=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('image_load_timeout_s',''))" 2>/dev/null || echo "")
        [[ -n "${img_lt}" ]] && export FUSION_IMAGE_LOAD_TIMEOUT="${img_lt}"
    fi

    # SSD reconstruct cap — with the #1286 batch-eval tiered store,
    # reconstruct (~11k tok/s) beats re-prefill (~175 tok/s) by ~65x, so the
    # server default is unlimited (0). Optional settings.json key
    # {"ssd_reconstruct_max_tokens": 0}; 0 or negative means no cap, and the
    # env var wins. Only set a positive cap if this box measured a slower
    # reconstruct path.
    if [[ -z "${FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS:-}" && -f "${SETTINGS:-}" ]]; then
        ssd_cap=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('ssd_reconstruct_max_tokens',''))" 2>/dev/null || echo "")
        [[ -n "${ssd_cap}" ]] && export FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS="${ssd_cap}"
    fi

    # #1456: guard mode — defer SIGTERM while jobs are in flight. Optional
    # settings.json block {"guard_mode": {"enabled": true, "max_defer_sec": 900}};
    # env vars win. Absent/false = off.
    if [[ -z "${FUSION_MLX_GUARD_MODE:-}" && -f "${SETTINGS:-}" ]]; then
        gm=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); g=d.get('guard_mode',{}); print('1' if (g.get('enabled') if isinstance(g,dict) else g) else '')" 2>/dev/null || echo "")
        [[ -n "${gm}" ]] && export FUSION_MLX_GUARD_MODE="${gm}"
    fi
    if [[ -z "${FUSION_MLX_GUARD_MAX_DEFER_SEC:-}" && -f "${SETTINGS:-}" ]]; then
        gmd=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('guard_mode',{}).get('max_defer_sec','') if isinstance(d.get('guard_mode'),dict) else '')" 2>/dev/null || echo "")
        [[ -n "${gmd}" ]] && export FUSION_MLX_GUARD_MAX_DEFER_SEC="${gmd}"
    fi

    # #1459: heavy admission safety line — daemon-spawned processes (supervisor/
    # launchd, env_n=0) can't pass inline env, and settings.json
    # {"memory": {"heavy_admission_safety_line": 0.99}} was inert with no
    # mapping here. Env var wins; admission.py clamps 0.5-0.99.
    if [[ -z "${FUSION_MLX_HEAVY_ADMISSION_LINE:-}" && -f "${SETTINGS:-}" ]]; then
        hal=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); m=d.get('memory',{}); print(m.get('heavy_admission_safety_line','') if isinstance(m,dict) else '')" 2>/dev/null || echo "")
        [[ -n "${hal}" ]] && export FUSION_MLX_HEAVY_ADMISSION_LINE="${hal}"
    fi

    # #1606: prefix-cache metastability admission guard. Optional settings.json
    # block {"admission_guard": {"enabled": true, "hit_rate_floor": 0.3,
    # "queue_depth": 8}}; env vars win. Absent/true = guard on (default).
    if [[ -z "${FUSION_MLX_ADMISSION_GUARD:-}" && -f "${SETTINGS:-}" ]]; then
        ag=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); g=d.get('admission_guard',{}); print('0' if (g.get('enabled') is False if isinstance(g,dict) else False) else '')" 2>/dev/null || echo "")
        [[ -n "${ag}" ]] && export FUSION_MLX_ADMISSION_GUARD="${ag}"
    fi
    if [[ -z "${FUSION_MLX_ADMISSION_GUARD_FLOOR:-}" && -f "${SETTINGS:-}" ]]; then
        agf=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('admission_guard',{}).get('hit_rate_floor','') if isinstance(d.get('admission_guard'),dict) else '')" 2>/dev/null || echo "")
        [[ -n "${agf}" ]] && export FUSION_MLX_ADMISSION_GUARD_FLOOR="${agf}"
    fi
    if [[ -z "${FUSION_MLX_ADMISSION_GUARD_QUEUE_DEPTH:-}" && -f "${SETTINGS:-}" ]]; then
        agq=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('admission_guard',{}).get('queue_depth','') if isinstance(d.get('admission_guard'),dict) else '')" 2>/dev/null || echo "")
        [[ -n "${agq}" ]] && export FUSION_MLX_ADMISSION_GUARD_QUEUE_DEPTH="${agq}"
    fi

    # #398: start.sh is the standalone launcher (loopback, no gateway
    # injecting X-Fusion-Route). Default to route-guard warn-only so
    # local /v1/* calls are not rejected. Gateway deployments inject the
    # header at the gateway and can override with FUSION_ROUTE_WARN_ONLY=false.
    if [[ -z "${FUSION_ROUTE_WARN_ONLY:-}" ]]; then
        export FUSION_ROUTE_WARN_ONLY=true
        log_info "Standalone mode: FUSION_ROUTE_WARN_ONLY=true (no gateway; override with =false if behind a gateway)"
    fi

    log_info "Preflight OK (port=${PORT}, HF mirror=${HF_MIRROR}, api_key=$([ -n "${API_KEY}" ] && echo "set" || echo "none"), api_key_source=${API_KEY_SOURCE:-none})"
}

# ── Parse start args ─────────────────────────────────────────────────
# start.sh accepts:
#   start.sh start [options] [<model>] [--spec-decode-flags...]
# Internal options: --watchdog, --preload <list>
# Everything else (model + spec-decode flags) passes through to
# `fusion-mlx serve`. When a <model> is given positionally or via
# --model, start.sh drops --model-dir (mutually exclusive with the
# positional model in the CLI) and boots that single model directly.
_parse_start_args() {
    local watchdog=""
    local preload=""
    local model=""
    local extra=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --watchdog)
                watchdog="--watchdog"
                shift
                ;;
            --preload)
                if [[ -z "${2:-}" || "${2}" == --* ]]; then
                    log_error "--preload requires a comma-separated model list"
                    exit 1
                fi
                preload="$2"
                shift 2
                ;;
            --model)
                if [[ -z "${2:-}" || "${2}" == --* ]]; then
                    log_error "--model requires a value"
                    exit 1
                fi
                model="$2"
                shift 2
                ;;
            # spec-decode / model flags that take a value
            --dflash-drafter-path|--dflash2-drafter-path|--dspark-drafter-path|\
            --dspine-drafter-path|--dspine-block-size|\
            --dflash2-block-size|--dflash2-draft-bits|--dspark-draft-quant-bits|\
            --mtp-num-draft-tokens|--spec-decode|--specprefill-draft-model|\
            --draft-model|--served-model-name|--cloud-model|--embedding-model|\
            --kv-cache-dtype|--lsa-map|\
            --webhook-url|--webhook-secret|--webhook-timeout)
                if [[ -z "${2:-}" || "${2}" == --* ]]; then
                    log_error "$1 requires a value"
                    exit 1
                fi
                extra+=("$1" "$2")
                shift 2
                ;;
            # boolean spec-decode flags (no value)
            --enable-dflash|--enable-dflash2|--enable-dspark|--enable-mtp|--enable-lsa|\
            --no-spec-decode|--force-spec-decode|--mtp-optimistic|--mtp-sidecar|\
            --suffix-decoding|--disable-prefix-cache|--kv-cache-turboquant|\
            --paged-ssd-turboquant|--no-mllm|--text-only)
                extra+=("$1")
                shift
                ;;
            --suffix-max-draft|--suffix-boost-threshold|--suffix-boost-ratio|\
            --suffix-static-tokens|--spec-decode)
                if [[ -z "${2:-}" || "${2}" == --* ]]; then
                    log_error "$1 requires a value"
                    exit 1
                fi
                extra+=("$1" "$2")
                shift 2
                ;;
            --*)
                log_error "Unknown start option: $1"
                exit 1
                ;;
            *)
                # positional model
                if [[ -z "${model}" ]]; then
                    model="$1"
                    shift
                else
                    log_error "Multiple positional models not supported (got '$1', already have '${model}')"
                    exit 1
                fi
                ;;
        esac
    done
    START_WATCHDOG="${watchdog}"
    START_PRELOAD="${preload}"
    START_MODEL="${model}"
    START_EXTRA_ARGS=("${extra[@]+"${extra[@]}"}")
}

# ── start ───────────────────────────────────────────────────────────
# #2083: serialize concurrent `start` invocations. Two cold starts both
# passed the is_running check before the server came up and loaded the
# same model twice, exhausting unified memory. Atomic mkdir lock + PID
# liveness check (portable: macOS ships neither flock(1) nor a usable
# fcntl helper; a dead owner's lock is reclaimed as stale).
acquire_start_lock() {
    local lock_dir="${FUSION_MLX_RUNTIME_DIR:-${HOME}/.fusion-mlx}"
    local lock_path="${lock_dir}/start.lock"
    mkdir -p "${lock_dir}" 2>/dev/null || true
    local wait_s="${FUSION_MLX_START_LOCK_WAIT:-120}"
    local deadline=$((SECONDS + wait_s))
    while ! mkdir "${lock_path}" 2>/dev/null; do
        local owner
        owner=$(cat "${lock_path}/pid" 2>/dev/null || true)
        if [[ -z "${owner}" ]] || ! kill -0 "${owner}" 2>/dev/null; then
            log_warn "Removing stale start lock (owner pid=${owner:-unknown} dead)"
            rm -rf "${lock_path}"
            continue
        fi
        if (( SECONDS >= deadline )); then
            log_warn "Start lock still held after ${wait_s}s (owner pid=${owner}) — refusing to double-load models (#2083)"
            return 1
        fi
        sleep 1
    done
    echo "$$" > "${lock_path}/pid"
    return 0
}

do_start() {
    _parse_start_args "$@"

    if ! acquire_start_lock; then
        if is_running; then
            log_warn "Server already running on ${HOST} (PID $(get_pid))"
            wait_healthy 10
            return 0
        fi
        return 1
    fi

    preflight

    if is_running; then
        log_warn "Server already running on ${HOST} (PID $(get_pid))"
        wait_healthy 10
        return 0
    fi

    log_step "Starting fusion-mlx on port ${PORT}"

    # Read model_dir from settings if available (only used in discovery mode)
    local model_dir="${HOME}/.fusion-mlx/models"
    if [[ -f "${SETTINGS}" ]]; then
        local md
        md=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); print(d.get('model',{}).get('model_dir','${model_dir}'))" 2>/dev/null || echo "${model_dir}")
        model_dir="${md}"
    fi

    # Model selection: CLI <model>/--model > settings.json default_model >
    # settings.json model.default > discovery mode (--model-dir). When a
    # model is given, --model-dir is dropped (mutually exclusive in the CLI
    # serve parser). The top-level "default_model" field is the canonical
    # one (_cli_base._settings_default_model reads it); "model.default" is
    # a legacy alias kept for back-compat.
    local serve_model="${START_MODEL}"
    if [[ -z "${serve_model}" && -f "${SETTINGS}" ]]; then
        serve_model=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); print(d.get('default_model','') or d.get('model',{}).get('default',''))" 2>/dev/null || echo "")
    fi
    if [[ -n "${serve_model}" ]]; then
        log_info "Model: ${serve_model}"
    else
        log_info "Discovery mode (model-dir=${model_dir})"
    fi
    if [[ ${#START_EXTRA_ARGS[@]} -gt 0 ]]; then
        log_info "Extra serve args: ${START_EXTRA_ARGS[*]}"
    fi

    # OPS-P3-4 (#0907 audit): honor settings.json server.log_level so the
    # field written by `tune` and the admin panel is not dead on boot.
    local log_level
    log_level=$(_resolve_log_level)
    log_info "Log level: ${log_level}"

    # Resolve preload models: CLI --preload > settings.json models.preload
    local preload_models="${START_PRELOAD}"
    if [[ -z "${preload_models}" && -f "${SETTINGS}" ]]; then
        local sp
        sp=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); p=d.get('model',{}).get('preload',''); print(p if isinstance(p,str) else ','.join(p) if isinstance(p,list) else '')" 2>/dev/null || echo "")
        preload_models="${sp}"
    fi

    # Export PRELOAD_MODELS env var for the Python server to read
    if [[ -n "${preload_models}" ]]; then
        export PRELOAD_MODELS="${preload_models}"
        log_info "Preload models: ${preload_models}"
    fi

    if [[ -n "${START_WATCHDOG}" ]]; then
        _run_with_watchdog "${model_dir}" "${serve_model}"
    else
        local api_key_arg=""
        if [[ -n "${API_KEY}" ]]; then
            api_key_arg="--api-key ${API_KEY}"
            export FUSION_MLX_API_KEY="${API_KEY}"
        fi
        # Build the serve command. <model> (positional) and --model-dir
        # are mutually exclusive in the CLI — pick one based on whether a
        # model was specified. Spec-decode flags from START_EXTRA_ARGS
        # pass through verbatim.
        local model_or_dir
        if [[ -n "${serve_model}" ]]; then
            model_or_dir="${serve_model}"
        else
            model_or_dir="--model-dir ${model_dir}"
        fi
        # #1801: profile-aware chunked-prefill size. 32k-context prefill at
        # 4096-token chunks trips the macOS interactivity watchdog
        # (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) on
        # display-attached Macs; headless hosts tolerate the larger chunk
        # (fewer prefill round-trips, faster TTFT). START_EXTRA_ARGS still
        # wins: a later --chunked-prefill-tokens overrides this default.
        local chunk_tokens=4096
        if ioreg -r -c IODisplayConnect 2>/dev/null | grep -q IODisplayConnect; then
            chunk_tokens=512
            log_info "Display attached: chunked-prefill-tokens=${chunk_tokens} (interactivity-safe default)"
        else
            log_info "Headless host: chunked-prefill-tokens=${chunk_tokens}"
        fi
        # Redirect serve stdout+stderr to server.log so the detached
        # process never holds a dead tty. Without this, tqdm (writes to
        # stderr) crashes once the launching terminal closes -> image
        # generation 500 (#501). show_log/show_errors already tail this
        # file.
        # #1176 Bug 4: rotate the previous log instead of truncating.
        # Truncation destroyed the crash trace before diagnosis. Keep the
        # last restart's log as server.log.prev for post-mortem.
        # #1505: keep timestamped copies too — a double restart overwrites
        # .prev and destroys the only evidence of a mid-run crash.
        if [[ -f "${LOG_DIR}/server.log" ]]; then
            mv "${LOG_DIR}/server.log" "${LOG_DIR}/server.log.prev"
            cp "${LOG_DIR}/server.log.prev" \
               "${LOG_DIR}/server.log.$(date +%Y%m%d-%H%M%S).prev"
        fi
        fusion-mlx serve \
            ${model_or_dir} \
            --log-level "${log_level}" \
            --enable-prefix-cache \
            --continuous-batching \
            --chunked-prefill-tokens "${chunk_tokens}" \
            --max-cache-blocks 4096 \
            $(host_port_args) \
            ${api_key_arg} \
            ${START_EXTRA_ARGS[@]+"${START_EXTRA_ARGS[@]}"} \
            > "${LOG_DIR}/server.log" 2>&1 &
    fi

    local serve_pid=$!
    log_info "Server PID: ${serve_pid}"

    # With preload, increase health timeout (models can take 10-30s each)
    # #1524: operator override for the readiness deadline. On oversubscribed
    # hosts process init + model load can exceed the default long before the
    # server is slow — R-16 then kills a boot that was seconds from ready.
    local health_timeout
    if [[ -n "${FUSION_MLX_START_READY_TIMEOUT:-}" ]]; then
        health_timeout="${FUSION_MLX_START_READY_TIMEOUT}"
        log_info "Readiness timeout overridden to ${health_timeout}s (FUSION_MLX_START_READY_TIMEOUT)"
    else
        health_timeout=120
        if [[ -n "${preload_models}" ]]; then
            local model_count
            model_count=$(echo "${preload_models}" | tr ',' '\n' | wc -l | tr -d ' ')
            health_timeout=$(( 120 + model_count * 60 ))
            log_info "Extended health timeout to ${health_timeout}s for ${model_count} preload models"
        fi
    fi

    if wait_healthy "${health_timeout}"; then
        log_info "Fusion-MLX v$(fusion-mlx version 2>/dev/null | /usr/bin/grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1) started successfully"
        # #1432: opt-in web module bridge bring-up. Without the bridge the
        # gateway shell renders the module "offline" while the engine is
        # healthy. Off by default; gated on web/dist being built. Bridge
        # failure must never fail the engine start.
        if [[ "${FUSION_MLX_WEB_AUTOSTART:-0}" == "1" ]]; then
            if [[ -f "${PROJ_DIR}/web/dist/index.html" ]]; then
                log_info "FUSION_MLX_WEB_AUTOSTART=1 — bringing up web module bridge"
                do_web start || log_warn "Web bridge autostart failed (engine unaffected); see ${LOG_DIR}/web.log"
            else
                log_warn "FUSION_MLX_WEB_AUTOSTART=1 but web/dist not built — skipping bridge (cd web && bun install && bun run build)"
            fi
        fi
        show_status
    else
        log_error "Start failed. Check logs: ${LOG_DIR}/server.log"
        tail -20 "${LOG_DIR}/server.log" 2>/dev/null || true
        # R-16 (#811): kill the half-initialized serve child so it does not
        # keep holding port 11434 + loaded model weights after the operator
        # believes start failed. Without this the next `start` reports
        # "already running" against a zombie pre-init server.
        if [[ -n "${serve_pid:-}" ]] && kill -0 "${serve_pid}" 2>/dev/null; then
            log_warn "Killing orphaned serve process ${serve_pid}"
            kill -TERM "${serve_pid}" 2>/dev/null || true
            local _k
            for _k in $(seq 1 15); do
                kill -0 "${serve_pid}" 2>/dev/null || break
                sleep 1
            done
            kill -0 "${serve_pid}" 2>/dev/null && kill -KILL "${serve_pid}" 2>/dev/null || true
        fi
        _stop_watchdog_parent
        exit 1
    fi
}

# ── stop ────────────────────────────────────────────────────────────
do_stop() {
    ensure_venv
    if ! is_running; then
        log_warn "Server not running on port ${PORT}"
        # Still try to reap a lingering watchdog parent so it does not
        # relaunch a server the operator just stopped (#810 P0).
        _stop_watchdog_parent
        return 0
    fi

    local pid
    pid=$(get_pid)
    log_step "Stopping fusion-mlx (PID ${pid})"

    # Graceful: SIGTERM the serve child.
    # E-16 (#811): the graceful window was 15s, shorter than the server's own
    # shutdown (pool drain ~10s + per-engine unload + mx.clear_cache + SSE
    # generator drain up to 10s). SIGKILL fired mid-drain truncated streaming
    # responses and lost prefix-cache persistence. Bump to 45s so a multi-
    # model unload completes; a genuinely stuck process still hits SIGKILL.
    kill -TERM "${pid}" 2>/dev/null || true
    local waited=0
    while (( waited < 45 )); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            break
        fi
        sleep 1
        (( waited += 1 ))
    done

    if kill -0 "${pid}" 2>/dev/null; then
        # Force: SIGKILL
        log_warn "Graceful shutdown timed out, force killing..."
        kill -KILL "${pid}" 2>/dev/null || true
        sleep 1
        log_info "Server force-stopped"
    fi

    # #1499: the ps/pidfile PID can be a wrapper while the real listener is
    # a detached child (parent 1). "Stopped" must mean NOBODY holds the
    # port — sweep remaining fusion/python listeners until the port is free,
    # then report leftovers loudly instead of claiming graceful success.
    if ! is_uds; then
        local leftover="" lpid="" rounds=0
        while (( rounds < 5 )); do
            # #1501: lsof exits 1 when nothing matches; under pipefail that
            # fails the assignment and set -e aborts the clean path. An empty
            # sweep result is a success value, so neutralize the status.
            leftover=$(lsof -iTCP:"${PORT}" -sTCP:LISTEN -t 2>/dev/null | tr '\n' ' ' || true)
            if [[ -z "${leftover// /}" ]]; then
                break
            fi
            for lpid in ${leftover}; do
                # Never kill a foreign service that grabbed the port.
                if ps -p "${lpid}" -o command= 2>/dev/null | /usr/bin/grep -qiE "fusion-mlx|python"; then
                    log_warn "Port ${PORT} still held by leftover fusion PID ${lpid} — stopping it"
                    kill -TERM "${lpid}" 2>/dev/null || true
                else
                    log_warn "Port ${PORT} held by foreign PID ${lpid} — leaving it alone"
                fi
            done
            sleep 2
            leftover=$(lsof -iTCP:"${PORT}" -sTCP:LISTEN -t 2>/dev/null | tr '\n' ' ' || true)
            for lpid in ${leftover}; do
                if ps -p "${lpid}" -o command= 2>/dev/null | /usr/bin/grep -qiE "fusion-mlx|python"; then
                    log_warn "Force killing leftover listener PID ${lpid}"
                    kill -KILL "${lpid}" 2>/dev/null || true
                fi
            done
            sleep 1
            (( rounds += 1 ))
        done
        leftover=$(lsof -iTCP:"${PORT}" -sTCP:LISTEN -t 2>/dev/null | tr '\n' ' ' || true)
        if [[ -n "${leftover// /}" ]]; then
            log_error "Port ${PORT} still held after stop by PID(s): ${leftover} — manual cleanup required"
            return 1
        fi
    fi

    log_info "Server stopped gracefully"

    # Reap the watchdog parent so it does not immediately relaunch the
    # serve child we just stopped (#810 P0). Must run AFTER the child is
    # down so the watchdog's own exit is observed cleanly.
    _stop_watchdog_parent
}

# Kill the watchdog supervisor process (``bash start.sh start --watchdog``)
# if present. The watchdog parent argv lacks ``serve``/port so fusion-mlx ps
# never lists it — a plain do_stop only killed the child and the watchdog
# loop relaunched it instantly. Match by cmdline containing start.sh + --watchdog.
_stop_watchdog_parent() {
    local wpids
    wpids=$(pgrep -f 'start\.sh.*--watchdog' 2>/dev/null || true)
    if [[ -z "${wpids}" ]]; then
        return 0
    fi
    log_info "Stopping watchdog supervisor (PID ${wpids//$'\n'/, })"
    # SIGTERM so the watchdog loop's clean-exit branch (exit_code 143) fires
    # and it breaks instead of looping.
    for wpid in ${wpids}; do
        kill -TERM "${wpid}" 2>/dev/null || true
    done
    local wwaited=0
    while (( wwaited < 5 )); do
        local remaining=0
        for wpid in ${wpids}; do
            if kill -0 "${wpid}" 2>/dev/null; then
                remaining=1
                break
            fi
        done
        (( remaining == 0 )) && break
        sleep 1
        (( wwaited += 1 ))
    done
    for wpid in ${wpids}; do
        if kill -0 "${wpid}" 2>/dev/null; then
            kill -KILL "${wpid}" 2>/dev/null || true
        fi
    done
}

# ── restart ─────────────────────────────────────────────────────────
do_restart() {
    log_step "Restarting fusion-mlx"
    do_stop
    sleep 2
    do_start "$@"
}

# ── status ──────────────────────────────────────────────────────────
show_status() {
    ensure_venv

    echo ""
    printf "${BLUE}━━━ Fusion-MLX Status ━━━${NC}\n"
    echo ""

    local rc=0
    if is_running; then
        local pid
        pid=$(get_pid)
        printf "${GREEN}● Running${NC}  PID=%s  ADDR=%s\n" "${pid}" "${HOST}"

        # Quick health check
        local health
        health=$(health_curl 2>/dev/null || echo "unreachable")
        printf "  Health: %s\n" "${health}"

        # Memory usage. RSS alone excludes Metal wired buffers (IOAccelerator),
        # which hold MLX weights/KV on Apple Silicon and dwarf RSS once a
        # large model is loaded (#1799). phys_footprint includes them.
        local rss wired
        rss=$(ps -o rss= -p "${pid}" 2>/dev/null | awk '{printf "%.1f GB", $1/1024/1024}')
        wired=$(footprint "${pid}" 2>/dev/null | grep -m1 "Footprint:" | sed -E 's/.*Footprint: ([0-9.]+ [A-Z]+).*/\1/')
        if [[ -n "${wired}" ]]; then
            printf "  Memory: %s (RSS) / %s (incl. Metal wired)\n" "${rss:-unknown}" "${wired}"
        else
            printf "  Memory: %s (RSS — excludes Metal wired buffers, not a capacity indicator for loaded models)\n" "${rss:-unknown}"
        fi

        # Uptime
        local uptime
        uptime=$(ps -o etime= -p "${pid}" 2>/dev/null | xargs || echo "unknown")
        printf "  Uptime: %s\n" "${uptime}"

        # Effective config (#1801): "what actually ran" without log
        # spelunking — the server logs one summary line at startup.
        local eff
        eff=$(grep -m1 "Effective config:" "${LOG_DIR}/server.log" 2>/dev/null | sed 's/^.*Effective config: //')
        if [[ -n "${eff}" ]]; then
            printf "  Effective config: %s\n" "${eff}"
        fi

        # Models loaded
        resolve_api_key
        local models
        models=$(auth_curl "$(base_url)/v1/models" \
            | python3 -c "import sys,json; d=json.load(sys.stdin); [print(f'    - {m[\"id\"]}') for m in d.get('data',[])]" 2>/dev/null || echo "    (unable to list)")
        printf "  Models:\n%s\n" "${models}"
    else
        printf "${RED}● Stopped${NC}\n"
        rc=1
    fi

    # Disk usage
    local cache_size
    cache_size=$(du -sh "${HOME}/.fusion-mlx/models" 2>/dev/null | awk '{print $1}' || echo "N/A")
    local log_size
    log_size=$(du -sh "${LOG_DIR}" 2>/dev/null | awk '{print $1}' || echo "N/A")
    printf "\n  Cache: %s  Logs: %s\n" "${cache_size}" "${log_size}"

    # Web module bridge state (#1432): shell sidebar reads it via the gateway;
    # a down bridge renders "offline" in the UI even when the engine is fine.
    local wp
    wp=$(web_pid 2>/dev/null || echo "")
    if [[ -n "${wp}" ]]; then
        printf "  Web bridge: ${GREEN}running${NC} on :${WEB_PORT} (PID ${wp})\n"
    else
        printf "  Web bridge: ${YELLOW}not running${NC} on :${WEB_PORT} (shell integration offline; '$0 web start' to bring up)\n"
    fi
    echo ""
    return "${rc}"
}

# ── log ─────────────────────────────────────────────────────────────
show_log() {
    local logfile="${LOG_DIR}/server.log"
    if [[ ! -f "${logfile}" ]]; then
        log_error "No log file at ${logfile}"
        return 1
    fi
    local lines="${1:-50}"
    if [[ "${lines}" == "-f" ]]; then
        tail -f "${logfile}"
    else
        tail -n "${lines}" "${logfile}"
    fi
}

# ── errors ──────────────────────────────────────────────────────────
show_errors() {
    local logfile="${LOG_DIR}/server.log"
    if [[ ! -f "${logfile}" ]]; then
        log_error "No log file at ${logfile}"
        return 1
    fi
    /usr/bin/grep -h "ERROR\|CRITICAL" "${logfile}" 2>/dev/null \
        | /usr/bin/grep -v "MagicMock\|simulated\|test_\|kaboom\|fatal test" \
        | tail -20
}

# ── tune — optimize settings for current hardware ───────────────────
do_tune() {
    log_step "Tuning for current hardware"

    local total_mem_gb
    total_mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
    # Memory guard: 87.5% of total RAM (leave room for OS + other apps)
    local ceiling_gb=$(( total_mem_gb * 7 / 8 ))

    log_info "Total RAM: ${total_mem_gb} GB → memory ceiling: ${ceiling_gb} GB"

    if [[ ! -f "${SETTINGS}" ]]; then
        log_warn "No settings.json found, creating defaults"
        mkdir -p "$(dirname "${SETTINGS}")"
        python3 -c "
import json
json.dump({
    'version': '1.0',
    'server': {'port': ${PORT}, 'host': '127.0.0.1', 'log_level': 'INFO', 'auto_start_on_launch': True},
    'model': {'model_dir': '${HOME}/.fusion-mlx/models', 'model_dirs': ['${HOME}/.fusion-mlx/models']},
    'huggingface': {'endpoint': '${HF_MIRROR_DEFAULT}'},
    'sampling': {'temperature': 0.25, 'repetition_penalty': 1.05, 'max_context_window': 131072, 'max_tokens': 8192},
    'cache': {'enabled': True, 'hot_cache_only': True, 'hot_cache_max_size': '20GB', 'initial_cache_blocks': 384},
    'idle_timeout': {'idle_timeout_seconds': 180},
    'scheduler': {'max_concurrent_requests': 4, 'chunked_prefill': True},
    'memory': {'memory_guard_tier': 'custom', 'memory_guard_custom_ceiling_gb': ${ceiling_gb}, 'prefill_memory_guard': True}
}, open('${SETTINGS}', 'w'), indent=4)
"
        log_info "Created ${SETTINGS} with tuned defaults"
    else
        # Patch existing settings
        python3 -c "
import json
with open('${SETTINGS}') as f:
    s = json.load(f)
# Tune memory
mem = s.setdefault('memory', {})
mem['memory_guard_tier'] = 'custom'
mem['memory_guard_custom_ceiling_gb'] = ${ceiling_gb}
mem['prefill_memory_guard'] = True
# Tune cache
cache = s.setdefault('cache', {})
cache.setdefault('enabled', True)
cache.setdefault('initial_cache_blocks', 384)
# Tune scheduler
sched = s.setdefault('scheduler', {})
sched.setdefault('max_concurrent_requests', 4)
sched.setdefault('chunked_prefill', True)
# HF mirror
hf = s.setdefault('huggingface', {})
hf['endpoint'] = '${HF_MIRROR_DEFAULT}'
with open('${SETTINGS}', 'w') as f:
    json.dump(s, f, indent=4)
print(f'Tuned: memory ceiling=${ceiling_gb}GB, cache enabled, chunked prefill, HF mirror')
"
        log_info "Settings tuned in ${SETTINGS}"
    fi
}

# ── clean — rotate old logs, clear stale caches ─────────────────────
do_clean() {
    log_step "Cleaning up"

    # Rotate logs older than 7 days
    if [[ -d "${LOG_DIR}" ]]; then
        local count
        count=$(find "${LOG_DIR}" -name "*.log.*" -mtime +7 -delete -print 2>/dev/null | wc -l | tr -d ' ')
        log_info "Deleted ${count} old log files (7+ days)"
    fi

    # Clear __pycache__
    find "${PROJ_DIR}/fusion_mlx" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    log_info "Cleared __pycache__"

    # Trim launchd error log if > 5MB
    local err_log="${LOG_DIR}/launchd.err.log"
    if [[ -f "${err_log}" ]]; then
        local size
        size=$(stat -f%z "${err_log}" 2>/dev/null || echo 0)
        if (( size > 5242880 )); then
            tail -1000 "${err_log}" > "${err_log}.tmp" && mv "${err_log}.tmp" "${err_log}"
            log_info "Trimmed launchd.err.log (was $(( size / 1048576 )) MB)"
        fi
    fi

    log_info "Clean done"
}

# ── watchdog supervisor ─────────────────────────────────────────────
_run_with_watchdog() {
    local model_dir="$1"
    local serve_model="${2:-}"
    # PRELOAD_MODELS is already exported in the environment
    local backoff=1
    local max_backoff=30
    local crash_count=0
    local max_crashes=5
    local window=300
    local crash_timestamps=()

    log_info "Starting in watchdog mode (auto-restart on crash)"

    while true; do
        local now
        now=$(date +%s)

        # Prune old crash timestamps outside the window
        local fresh=()
        # set -u 下空数组 "${arr[@]}" 展开报 unbound (issue #560), 用 ${arr[@]+"..."} 安全展开.
        for ts in ${crash_timestamps[@]+"${crash_timestamps[@]}"}; do
            if (( now - ts < window )); then
                fresh+=("$ts")
            fi
        done
        crash_timestamps=(${fresh[@]+"${fresh[@]}"})
        crash_count=${#crash_timestamps[@]}

        if (( crash_count >= max_crashes )); then
            log_error "Too many crashes (${crash_count} in ${window}s), stopping watchdog"
            log_error "Check logs: ${LOG_DIR}/server.log"
            exit 1
        fi

        log_info "Launching fusion-mlx (attempt $((crash_count + 1)))..."
        local api_key_arg=""
        if [[ -n "${API_KEY:-}" ]]; then
            api_key_arg="--api-key ${API_KEY}"
        fi
        # OPS-P3-4 (#0907 audit): honor settings.json server.log_level here too.
        local log_level
        log_level=$(_resolve_log_level)
        # Model vs discovery: <model> positional and --model-dir are
        # mutually exclusive. Spec-decode flags pass through verbatim.
        local model_or_dir
        if [[ -n "${serve_model}" ]]; then
            model_or_dir="${serve_model}"
        else
            model_or_dir="--model-dir ${model_dir}"
        fi
        # #1801: profile-aware chunked-prefill size. 32k-context prefill at
        # 4096-token chunks trips the macOS interactivity watchdog
        # (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) on
        # display-attached Macs; headless hosts tolerate the larger chunk
        # (fewer prefill round-trips, faster TTFT). START_EXTRA_ARGS still
        # wins: a later --chunked-prefill-tokens overrides this default.
        local chunk_tokens=4096
        if ioreg -r -c IODisplayConnect 2>/dev/null | grep -q IODisplayConnect; then
            chunk_tokens=512
            log_info "Display attached: chunked-prefill-tokens=${chunk_tokens} (interactivity-safe default)"
        else
            log_info "Headless host: chunked-prefill-tokens=${chunk_tokens}"
        fi
        # Redirect to server.log (same tty-detach fix as do_start, #501).
        # #1176 Bug 4: rotate previous log instead of truncating.
        # #1505: timestamped copy survives double-restart overwrites.
        if [[ -f "${LOG_DIR}/server.log" ]]; then
            mv "${LOG_DIR}/server.log" "${LOG_DIR}/server.log.prev"
            cp "${LOG_DIR}/server.log.prev" \
               "${LOG_DIR}/server.log.$(date +%Y%m%d-%H%M%S).prev"
        fi
        fusion-mlx serve \
            ${model_or_dir} \
            --log-level "${log_level}" \
            --enable-prefix-cache \
            --continuous-batching \
            --chunked-prefill-tokens "${chunk_tokens}" \
            --max-cache-blocks 4096 \
            $(host_port_args) \
            ${api_key_arg} \
            ${START_EXTRA_ARGS[@]+"${START_EXTRA_ARGS[@]}"} \
            > "${LOG_DIR}/server.log" 2>&1

        local exit_code=$?

        # Clean exit (SIGTERM=143 or explicit exit 0): the serve process is
        # already gone, so wait_healthy would always fail here — do NOT gate
        # clean-exit detection on a health probe of a dead server (#810 P0).
        # Previously a graceful `start.sh stop` was misjudged as a crash and
        # the watchdog restarted the server the operator just asked to stop.
        if (( exit_code == 0 || exit_code == 143 )); then
            log_info "Server exited cleanly (code=${exit_code})"
            break
        fi

        # Unexpected exit — record crash and backoff
        crash_timestamps+=("$(date +%s)")
        log_warn "Server exited unexpectedly (code=${exit_code}), restarting in ${backoff}s..."
        sleep "${backoff}"
        backoff=$(( backoff * 2 ))
        if (( backoff > max_backoff )); then
            backoff=${max_backoff}
        fi
    done
}

# ── launchd install/uninstall ──────────────────────────────────────
_LAUNCHD_PLIST="${HOME}/Library/LaunchAgents/com.fusion-mlx.server.plist"
_LAUNCHD_LABEL="com.fusion-mlx.server"

do_install_launchd() {
    if [[ -f "${_LAUNCHD_PLIST}" ]]; then
        log_warn "LaunchAgent already installed at ${_LAUNCHD_PLIST}"
        log_info "Use 'start.sh uninstall-launchd' to remove first"
        return 0
    fi

    resolve_hf_mirror

    local model_dir="${HOME}/.fusion-mlx/models"
    if [[ -f "${SETTINGS}" ]]; then
        local md
        md=$(python3 -c "import json; d=json.load(open('${SETTINGS}')); print(d.get('model',{}).get('model_dir','${model_dir}'))" 2>/dev/null || echo "${model_dir}")
        model_dir="${md}"
    fi

    mkdir -p "$(dirname "${_LAUNCHD_PLIST}")"
    mkdir -p "${LOG_DIR}"

    # EnvironmentVariables below must be pure XML (key/string pairs only).
    # Do NOT put # comments inside the <dict> — XML has no # comment syntax
    # and plutil/launchctl reject them. FUSION_TTS_TIMEOUT=600 raises the
    # mlx-audio generate() ceiling (default 180s) so TTS under GPU contention
    # with LLM/FLUX.2 does not return 503 on short text. Override via env.
    # FUSION_IMAGE_TIMEOUT=1800 raises the image-gen ceiling (default 600s)
    # so Qwen-Image 2048x1152 30-step under contention does not time out.
    cat > "${_LAUNCHD_PLIST}" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${_LAUNCHD_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${PROJ_DIR}/start.sh</string>
        <string>start</string>
        <string>--watchdog</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${PROJ_DIR}</string>
    # OP-899: RunAtLoad=false + KeepAlive=false. launchd only starts the
    # server on explicit `launchctl start` (or `start.sh start`); no
    # login auto-start, no crash respawn. With KeepAlive=true a crash or
    # SIGTERM during manual stop triggered instant respawn, and if the
    # operator also ran `start.sh start`, two servers briefly raced for
    # port 11434 (historical logs: "already running" + duplicate SIGTERM
    # of stale PIDs). Manual lifecycle only — start.sh start/stop.
    <key>RunAtLoad</key>
    <false/>
    <key>KeepAlive</key>
    <false/>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/launchd.out.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/launchd.err.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HF_ENDPOINT</key>
        <string>${HF_MIRROR}</string>
        <key>HF_MIRROR</key>
        <string>${HF_MIRROR}</string>
        <key>HUGGINGFACE_HUB_CACHE</key>
        <string>${HOME}/.fusion-mlx/models</string>
        <key>PRELOAD_MODELS</key>
        <string>${PRELOAD_MODELS:-}</string>
        <key>FUSION_TTS_TIMEOUT</key>
        <string>${FUSION_TTS_TIMEOUT:-600}</string>
        <key>FUSION_IMAGE_TIMEOUT</key>
        <string>${FUSION_IMAGE_TIMEOUT:-1800}</string>
    </dict>
</dict>
</plist>
PLIST

    launchctl load "${_LAUNCHD_PLIST}" 2>/dev/null || true
    log_info "LaunchAgent installed and loaded: ${_LAUNCHD_PLIST}"
    log_info "Server will auto-start on login and restart on crash"
}

do_uninstall_launchd() {
    if [[ ! -f "${_LAUNCHD_PLIST}" ]]; then
        log_warn "No LaunchAgent found at ${_LAUNCHD_PLIST}"
        return 0
    fi

    launchctl unload "${_LAUNCHD_PLIST}" 2>/dev/null || true
    rm -f "${_LAUNCHD_PLIST}"
    log_info "LaunchAgent uninstalled"
}

# ── doctor ──────────────────────────────────────────────────────────
key_auth_check() {
    # #2081: the configured key must authenticate against the RUNNING
    # server; key drift 401'd the gateway for 11+ hours with no surfaced
    # error. Match the caller config against the sha256_8 the server logs
    # at boot (never log the key itself).
    resolve_api_key
    if [[ -z "${API_KEY:-}" ]]; then
        log_warn "doctor: no API key configured (settings.json auth.api_key empty; Keychain empty/unavailable; FUSION_KEYCHAIN=off disables lookup) (#2176)"
        return 0
    fi
    local code
    if is_uds; then
        code=$(curl -s -o /dev/null -w '%{http_code}' --unix-socket "$(uds_socket)" -H "Authorization: Bearer ${API_KEY}" http://localhost/v1/models 2>/dev/null || echo 000)
    else
        code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${API_KEY}" "http://${HOST}:${PORT}/v1/models" 2>/dev/null || echo 000)
    fi
    local fp
    fp=$(printf '%s' "${API_KEY}" | shasum -a 256 | cut -c1-8)
    if [[ "${code}" == "200" ]]; then
        log_info "doctor: configured API key authenticates (sha256_8=${fp})"
    elif [[ "${code}" == "401" ]]; then
        log_warn "doctor: configured API key REJECTED by running server (401) — key drift; align settings.json/Keychain with the server's effective key (match key_sha256_8=${fp} against the server boot log)"
    else
        log_warn "doctor: could not verify API key against running server (http_code=${code})"
    fi
    return 0
}

do_doctor() {
    ensure_venv
    fusion-mlx doctor 2>&1 || true
    key_auth_check
}

# ── Web module bridge (#1276) ───────────────────────────────────────
WEB_PORT="${FUSION_MLX_WEB_PORT:-11471}"
web_pid() {
    lsof -tiTCP:"${WEB_PORT}" -sTCP:LISTEN -t 2>/dev/null | head -1
}

do_web() {
    ensure_venv
    local sub="${1:-start}"
    case "${sub}" in
        start)
            if [[ -n "$(web_pid)" ]]; then
                log_warn "Web bridge already running on :${WEB_PORT} (PID $(web_pid))"
                return 0
            fi
            if [[ ! -f "${PROJ_DIR}/web/dist/index.html" ]]; then
                log_error "web/dist not built — run: cd ${PROJ_DIR}/web && bun install && bun run build"
                return 1
            fi
            # Shell registry envs: same settings.json fallback as do_start's
            # preflight (engine re-exports them; the bridge process needs its
            # own copy to run the registration loop).
            if [[ -z "${FUSION_SHELL_GATEWAY_URL:-}" && -f "${SETTINGS:-}" ]]; then
                shell_gw=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('shell',{}).get('gateway_url',''))" 2>/dev/null || echo "")
                [[ -n "${shell_gw}" ]] && export FUSION_SHELL_GATEWAY_URL="${shell_gw}"
            fi
            if [[ -z "${FUSION_GATEWAY_ADMIN_KEY:-}" && -f "${SETTINGS:-}" ]]; then
                shell_key=$(python3 -c "import json; d=json.load(open('${SETTINGS:-}')); print(d.get('shell',{}).get('gateway_admin_key',''))" 2>/dev/null || echo "")
                [[ -n "${shell_key}" ]] && export FUSION_GATEWAY_ADMIN_KEY="${shell_key}"
            fi
            log_step "Starting web module bridge on :${WEB_PORT}"
            fusion-mlx web-serve --port "${WEB_PORT}" \
                > "${LOG_DIR}/web.log" 2>&1 &
            local wp=$!
            local waited=0
            while (( waited < 15 )); do
                if curl -sf "http://127.0.0.1:${WEB_PORT}/health" > /dev/null 2>&1; then
                    log_info "Web bridge ready on :${WEB_PORT} (PID ${wp}); log: ${LOG_DIR}/web.log"
                    return 0
                fi
                sleep 1
                (( waited += 1 ))
            done
            log_error "Web bridge failed to become healthy in 15s — check ${LOG_DIR}/web.log"
            return 1
            ;;
        stop)
            local wp
            wp=$(web_pid)
            if [[ -z "${wp}" ]]; then
                log_warn "Web bridge not running on :${WEB_PORT}"
                return 0
            fi
            log_step "Stopping web bridge (PID ${wp})"
            kill -TERM "${wp}" 2>/dev/null || true
            sleep 1
            kill -0 "${wp}" 2>/dev/null && kill -KILL "${wp}" 2>/dev/null || true
            log_info "Web bridge stopped"
            ;;
        status)
            if [[ -n "$(web_pid)" ]]; then
                log_info "Web bridge running on :${WEB_PORT} (PID $(web_pid))"
                curl -sf "http://127.0.0.1:${WEB_PORT}/health" 2>/dev/null && echo
            else
                log_warn "Web bridge not running on :${WEB_PORT}"
            fi
            ;;
        *)
            log_error "Usage: $0 web [start|stop|status]"
            exit 1
            ;;
    esac
}

# ── Usage ───────────────────────────────────────────────────────────
usage() {
    cat <<'EOF'
start.sh — fusion-mlx lifecycle manager

Usage: start.sh <command> [args]

Commands:
  start [--watchdog] [--preload MODEL,MODEL,...]
                      Start fusion-mlx
                      --watchdog  Auto-restart on crash
                      --preload   Comma-separated models to preload at startup
  stop                Graceful stop (SIGTERM → SIGKILL fallback)
  restart             Stop + start (passes --preload to start)
  status              Show PID, port, memory, models, health
  log [N]             Tail server log (default 50 lines, -f to follow)
  errors              Show recent ERROR/CRITICAL from logs
  tune                Auto-tune settings.json for current hardware
  clean               Rotate old logs, clear __pycache__, trim error logs
  doctor              Run fusion-mlx doctor
  install-launchd     Install launchd LaunchAgent (auto-start + crash restart)
  uninstall-launchd   Remove launchd LaunchAgent
  help                Show this help

Environment:
  PORT            Server port (default: 11434; ignored in UDS mode)
  FUSION_HOST     Bind address (default: 127.0.0.1). Set to unix:/path/to.sock
                  for UDS listen mode (#351) - only a process with filesystem
                  access to the socket can reach MLX. TCP loopback is the default.
  FUSION_MLX_WEB_AUTOSTART
                  Set to 1 to bring up the web module bridge (:11471) together
                  with the engine (#1432). Gated on web/dist being built;
                  bridge failure never fails the engine start.
  HF_MIRROR       HuggingFace mirror override (default: read from config)
  PRELOAD_MODELS  Comma-separated models to preload (overrides --preload)

Preload Config (~/.fusion-mlx/settings.json):
  model.preload   Array or comma-string of models to preload at startup
  Priority: --preload flag > PRELOAD_MODELS env > settings.json

Mirror Config (~/.fusion-mlx/settings.json):
  huggingface.endpoint  HF mirror URL (default: https://hf-mirror.com)
  Priority: HF_MIRROR env var > settings.json > built-in default
EOF
}

# ── Main ────────────────────────────────────────────────────────────
cmd="${1:-help}"
shift || true

case "${cmd}" in
    start)             do_start "$@" ;;
    stop)              do_stop    ;;
    restart)           do_restart "$@" ;;
    status)            show_status ;;
    log)               show_log "${1:-}" ;;
    errors)            show_errors ;;
    tune)              do_tune    ;;
    clean)             do_clean   ;;
    doctor)            do_doctor  ;;
    web)               do_web "$@" ;;
    install-launchd)   do_install_launchd ;;
    uninstall-launchd) do_uninstall_launchd ;;
    help|-h|--help)    usage ;;
    *)
        log_error "Unknown command: ${cmd}"
        usage
        exit 1
        ;;
esac
