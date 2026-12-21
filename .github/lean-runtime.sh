#!/usr/bin/env bash
# Only the launcher, its dependencies and the US exchange metadata are needed.
# The full quantconnect/lean image includes over 10 GB of unrelated ML packages.
set -euo pipefail
mkdir -p build
image=$(python -c 'from src.lean import LEAN_IMAGE; print(LEAN_IMAGE)')
[[ "$image" == quantconnect/lean:18324 ]] || { echo "Update LEAN layer digests for $image"; exit 1; }
token=$(curl -fsSL --retry 3 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:quantconnect/lean:pull' | jq -er .token)
layer() {
    local digest=$1
    shift
    curl -fsSL --retry 3 -H "Authorization: Bearer $token" \
        "https://registry-1.docker.io/v2/quantconnect/lean/blobs/sha256:$digest" -o build/layer.tar.gz
    echo "$digest  build/layer.tar.gz" | sha256sum -c -
    tar -xzf build/layer.tar.gz -C build "$@"
}
# Preserve image overlay order. The launcher replaces some dependency DLLs.
layer d2bea5de139a2ab0137797fa2f4bdf2ccdd99223bd7828783be000d83c4be140 Lean/Launcher/bin/Debug
layer 3de31c5756134bd1f44545a77edc6ba6b957be09f0970efda1413b57fd36f4de Lean/Data/market-hours Lean/Data/symbol-properties
layer 0a1f831fbcf60a6ebf434040554f59390294cc9fb669d42a0fa24c9bd8debe00 Lean/Launcher/bin/Debug
