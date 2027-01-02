#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$ROOT/.env"
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

DUCK_IP="${DUCK_HOST:-${DUCK_IP:-}}"
DUCK_SSH_USER="${DUCK_SSH_USER:-microduck}"
DUCK_SSH_PASSWORD="${DUCK_SSH_PASSWORD:-microduck}"
CTRL_SOCK="/tmp/chocho-ctrl.sock"
GEMMA_DIR="$ROOT/models/gemma4-e4b"
LLAMA_SERVER="${LLAMA_SERVER:-$(command -v llama-server || echo /opt/homebrew/bin/llama-server)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"

echo "=== ChoCho Living Robot v2 Launcher (Gemma 4 E4B + 3D Floor-Ray YOLO + Zero-Pin Port 9443) ==="

# 1. Connection mode: Zero-Pin-Press Native Port 9443 OR optional SSH tunnels for onboard facemic/speaker
if [ -n "${DUCK_SETUP_CODE:-}" ]; then
    echo "OK: Factory setup code found in .env -> Studio connects directly to ${DUCK_IP:-microduck.local}:9443 (NO 5s pin press needed!)"
    if [ -n "$DUCK_IP" ] && nc -z -w 1 "$DUCK_IP" 22 >/dev/null 2>&1; then
        if ! ssh -S "$CTRL_SOCK" -O check "${DUCK_SSH_USER}@${DUCK_IP}" >/dev/null 2>&1; then
            rm -f "$CTRL_SOCK"
            sshpass -p "$DUCK_SSH_PASSWORD" ssh -M -S "$CTRL_SOCK" -fN \
                -o PubkeyAuthentication=no -o StrictHostKeyChecking=accept-new \
                -o ConnectTimeout=3 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
                "${DUCK_SSH_USER}@${DUCK_IP}" 2>/dev/null || true
        fi
        echo "OK: Optional SSH audio ControlMaster also active (onboard head mic & speaker ready)"
    fi
elif [ -n "$DUCK_IP" ]; then
    echo "No DUCK_SETUP_CODE in .env -> attempting SSH tunnels to $DUCK_IP (or paste your factory QR code in Studio UI to skip pinhole!)."
    if ! curl -sf http://127.0.0.1:19080/frame >/dev/null 2>&1; then
        sshpass -p "$DUCK_SSH_PASSWORD" ssh -N -f \
            -o PubkeyAuthentication=no -o StrictHostKeyChecking=accept-new \
            -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
            -L 127.0.0.1:19001:/run/robotd.sock \
            -L 127.0.0.1:19002:/run/mediad/media.sock \
            -L 127.0.0.1:19003:/run/tofd/tof.sock \
            -L 127.0.0.1:19004:/run/nfcd/nfc.sock \
            -L 127.0.0.1:19080:127.0.0.1:8080 \
            -L 127.0.0.1:18443:127.0.0.1:8443 \
            "${DUCK_SSH_USER}@${DUCK_IP}" || true
        sleep 1
    fi
    if ! ssh -S "$CTRL_SOCK" -O check "${DUCK_SSH_USER}@${DUCK_IP}" >/dev/null 2>&1; then
        rm -f "$CTRL_SOCK"
        sshpass -p "$DUCK_SSH_PASSWORD" ssh -M -S "$CTRL_SOCK" -fN \
            -o PubkeyAuthentication=no -o StrictHostKeyChecking=accept-new \
            -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
            "${DUCK_SSH_USER}@${DUCK_IP}" || true
    fi
else
    echo "Tip: copy .env.example -> .env and set DUCK_HOST (+ optional DUCK_SETUP_CODE), or configure it in Studio UI!"
fi

# 2. Start Gemma 4 E4B (Native Audio + Vision) llama-server (skipped if CHOCHO_BRAIN=minicpm_omni)
CHOCHO_BRAIN="${CHOCHO_BRAIN:-gemma4}"
MINICPM_OMNI_URL="${MINICPM_OMNI_URL:-ws://127.0.0.1:19095/backend}"
if [ "$CHOCHO_BRAIN" = "minicpm_omni" ]; then
    echo "Brain set to MiniCPM-o 5.5 Full-Duplex ($MINICPM_OMNI_URL) — skipping local Gemma 4 startup."
else
    if ! curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; then
        if [ ! -f "$GEMMA_DIR/gemma-4-E4B-it-Q4_0.gguf" ]; then
            echo "ERROR: Gemma 4 E4B model not found in $GEMMA_DIR. Run: ./scripts/download_models.py"
            exit 1
        fi
        echo "Starting Gemma 4 E4B ($LLAMA_SERVER) on port 18080..."
        "$LLAMA_SERVER" \
            -m "$GEMMA_DIR/gemma-4-E4B-it-Q4_0.gguf" \
            --mmproj "$GEMMA_DIR/mmproj-gemma-4-E4B-it-Q8_0.gguf" \
            --host 127.0.0.1 --port 18080 -c 16384 -np 2 --kv-unified -ngl 99 \
            --jinja --reasoning-budget 0 --flash-attn on \
            >"$ROOT/gemma_server.log" 2>&1 &
        for _ in $(seq 1 40); do
            if curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; then
                break
            fi
            sleep 0.5
        done
    fi
    echo "OK: Gemma 4 E4B Vision+Audio active on http://127.0.0.1:18080"
fi

# 3. Launch Living Robot v2 Studio UI
echo "Starting ChoCho Living Robot v2 Studio at http://127.0.0.1:8765"
exec "$PYTHON_BIN" "$ROOT/studio.py"
