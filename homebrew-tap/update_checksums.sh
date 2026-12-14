#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:?Usage: $0 <version>}"
FORMULA="homebrew-tap/Formula/fusion-mlx.rb"

if [ ! -f "$FORMULA" ]; then
    echo "ERROR: $FORMULA not found" >&2
    exit 1
fi

log() { echo "[$(date +%H:%M:%S)] $*"; }

# Update version first so url lines reference the current release.
CURRENT_VERSION=$(grep -o 'v[0-9]\+\.[0-9]\+\.[0-9]\+' "$FORMULA" | head -1 | tr -d 'v')
if [ "$CURRENT_VERSION" != "$VERSION" ]; then
    sed -i '' "s/v${CURRENT_VERSION}/v${VERSION}/g" "$FORMULA"
    log "Version updated: ${CURRENT_VERSION} → ${VERSION}"
fi

# sha256 replacement keyed on the surrounding url/resource block, not on
# placeholder tokens (the committed template carries real values, so a
# placeholder sed silently no-ops and repins nothing — root cause of #1964).
set_url_sha() {
    local url="$1"
    local sha="$2"
    python3 - "$FORMULA" "$url" "$sha" <<'PY'
import re, sys
path, url, sha = sys.argv[1:4]
s = open(path).read()
pat = re.compile(r'(url "' + re.escape(url) + r'"\n\s*sha256 ")[0-9a-f]{64}')
s2, n = pat.subn(lambda m: m.group(1) + sha, s)
if n != 1:
    print(f"ERROR: expected exactly 1 sha256 after url {url}, found {n}", file=sys.stderr)
    sys.exit(1)
open(path, "w").write(s2)
PY
    log "  ${url##*/} → ${sha:0:12}..."
}

set_resource_sha() {
    local name="$1"
    local sha="$2"
    python3 - "$FORMULA" "$name" "$sha" <<'PY'
import re, sys
path, name, sha = sys.argv[1:4]
s = open(path).read()
pat = re.compile(r'(resource "' + re.escape(name) + r'" do(?:(?!resource ")[\s\S])*?sha256 ")[0-9a-f]{64}')
s2, n = pat.subn(lambda m: m.group(1) + sha, s)
if n != 1:
    print(f"ERROR: expected exactly 1 sha256 in resource {name}, found {n}", file=sys.stderr)
    sys.exit(1)
open(path, "w").write(s2)
PY
    log "  resource ${name} → ${sha:0:12}..."
}

# Main tarball — stable release asset (deterministic git-archive tarball
# uploaded by publish.yml). GitHub's auto-generated codeload tarballs are
# regenerated over time and drift from any pinned sha (#1964).
log "Fetching release tarball SHA256 for v${VERSION}..."
TARBALL_URL="https://github.com/dahai80/fusion-mlx/releases/download/v${VERSION}/fusion-mlx-v${VERSION}.tar.gz"
TARBALL_SHA=$(curl -fsSL "$TARBALL_URL" | shasum -a 256 | cut -d' ' -f1)
if [ -z "$TARBALL_SHA" ]; then
    echo "ERROR: Could not fetch tarball from $TARBALL_URL" >&2
    echo "Make sure the stable tarball asset was uploaded for v${VERSION}." >&2
    exit 1
fi
set_url_sha "$TARBALL_URL" "$TARBALL_SHA"

# PyPI wheels — fetch url + SHA256 from PyPI JSON API
fetch_pypi_wheel() {
    local pkg="$1"
    local version="$2"
    curl -sL "https://pypi.org/pypi/${pkg}/${version}/json" \
        | python3 -c "
import json, sys
data = json.load(sys.stdin)
pick = None
fallback = None
for f in data.get('urls', []):
    fn = f['filename']
    if not fn.endswith('.whl'):
        continue
    if 'cp312-cp312-macosx_14_0_arm64' in fn:
        pick = f; break
    if 'macosx' in fn and 'arm64' in fn and ('cp312' in fn or 'abi3' in fn):
        if pick is None:
            pick = f
    if fallback is None and 'any' in fn:
        fallback = f
if pick is None:
    pick = fallback
if pick is None:
    print('', file=sys.stderr); sys.exit(1)
print(pick['url'], pick['digests']['sha256'])
" 2>/dev/null
}

# mlx
log "Fetching mlx wheel..."
MLX_WHEEL=$(fetch_pypi_wheel "mlx" "0.32.0")
if [ -n "$MLX_WHEEL" ]; then
    set_url_sha "$(echo "$MLX_WHEEL" | cut -d' ' -f1)" "$(echo "$MLX_WHEEL" | cut -d' ' -f2)"
else
    log "  WARNING: Could not fetch mlx SHA256 — update manually"
fi

# safetensors
log "Fetching safetensors wheel..."
ST_WHEEL=$(fetch_pypi_wheel "safetensors" "0.5.3")
if [ -n "$ST_WHEEL" ]; then
    set_url_sha "$(echo "$ST_WHEEL" | cut -d' ' -f1)" "$(echo "$ST_WHEEL" | cut -d' ' -f2)"
else
    log "  WARNING: Could not fetch safetensors SHA256 — update manually"
fi

# Git-pinned resources — compute SHA256 from archive
fetch_git_sha() {
    local repo="$1"
    local commit="$2"
    local archive_url="https://github.com/${repo}/archive/${commit}.tar.gz"
    curl -sL "$archive_url" | shasum -a 256 | cut -d' ' -f1
}

log "Computing git-pinned resource SHA256s..."

MLX_LM_COMMIT=$(grep -A2 'resource "mlx-lm"' "$FORMULA" | grep 'commit:' | sed 's/.*commit: "//;s/".*//')
MLX_EMB_COMMIT=$(grep -A2 'resource "mlx-embeddings"' "$FORMULA" | grep 'commit:' | sed 's/.*commit: "//;s/".*//')
MLX_VLM_COMMIT=$(grep -A2 'resource "mlx-vlm"' "$FORMULA" | grep 'commit:' | sed 's/.*commit: "//;s/".*//')
DFLASH_COMMIT=$(grep -A2 'resource "dflash-mlx"' "$FORMULA" | grep 'commit:' | sed 's/.*commit: "//;s/".*//')
MLX_AUDIO_COMMIT=$(grep -A2 'resource "mlx-audio"' "$FORMULA" | grep 'commit:' | sed 's/.*commit: "//;s/".*//')

for pair in \
    "mlx-lm:ml-explore/mlx-lm:$MLX_LM_COMMIT" \
    "mlx-embeddings:Blaizzy/mlx-embeddings:$MLX_EMB_COMMIT" \
    "mlx-vlm:Blaizzy/mlx-vlm:$MLX_VLM_COMMIT" \
    "dflash-mlx:bstnxbt/dflash-mlx:$DFLASH_COMMIT" \
    "mlx-audio:Blaizzy/mlx-audio:$MLX_AUDIO_COMMIT"
do
    name=$(echo "$pair" | cut -d: -f1)
    repo=$(echo "$pair" | cut -d: -f2)
    commit=$(echo "$pair" | cut -d: -f3)
    log "  $repo @ ${commit:0:8}..."
    sha=$(fetch_git_sha "$repo" "$commit")
    if [ -n "$sha" ]; then
        set_resource_sha "$name" "$sha"
    else
        log "  WARNING: Could not fetch SHA for $repo — update manually"
    fi
done

log "All SHA256 values populated. Formula ready."
