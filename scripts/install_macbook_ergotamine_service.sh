#!/usr/bin/env bash
# Install (or uninstall) a permanent macOS LaunchAgent serving Ergotamine-Coder-26B-A3B
# via Splash on Apple Silicon (http://127.0.0.1:8001/v1) for T3 Code and local agents.
#
# Usage (run locally on Apple Silicon macOS):
#   ./scripts/install_macbook_ergotamine_service.sh
#   ./scripts/install_macbook_ergotamine_service.sh --quant Q6_K --port 8001
#   ./scripts/install_macbook_ergotamine_service.sh --source-dir /path/or/host:/dir
#   ./scripts/install_macbook_ergotamine_service.sh --uninstall
set -euo pipefail

label="com.remergentsky.ergotamine-splash"
plist="$HOME/Library/LaunchAgents/${label}.plist"
log_file="$HOME/Library/Logs/ergotamine-splash.log"
model_dir="$HOME/Models/Ergotamine-Coder-26B-A3B-GGUF"
hf_repo="RemergentSky/Ergotamine-Coder-26B-A3B-GGUF"
source_dir=""
quant="Q8_0"
served_name="Ergotamine-Coder-26B-A3B"
port="8001"
uninstall=false

while [ "$#" -gt 0 ]; do
    case "$1" in
        --quant) quant="$2"; shift 2 ;;
        --port) port="$2"; shift 2 ;;
        --model-name) served_name="$2"; shift 2 ;;
        --model-dir) model_dir="$2"; shift 2 ;;
        --hf-repo) hf_repo="$2"; shift 2 ;;
        --source-dir) source_dir="$2"; shift 2 ;;
        --uninstall) uninstall=true; shift ;;
        *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
done

case "$quant" in
    Q8_0)
        gguf_file="Ergotamine-Coder-26B-A3B.Q8_0.gguf"
        expected_sha="45779561234388aca2042e587699de00219e86a73c4771e42f54283858e13935"
        ;;
    Q6_K)
        gguf_file="Ergotamine-Coder-26B-A3B.Q6_K.gguf"
        expected_sha="7a0e033ff8fbcf27ffeaa6b61463fc8f141f840acf59c8baeaf4f906c12b5a6f"
        ;;
    Q4_K_M)
        gguf_file="Ergotamine-Coder-26B-A3B.Q4_K_M.gguf"
        expected_sha="e27850a2fe5d4af8d684eb86efd32aeed8eff8e9843b7781a6207f3bfe3ba10b"
        ;;
    *)
        echo "[ergotamine] ERROR: unsupported --quant '$quant' (expected Q8_0, Q6_K, or Q4_K_M)" >&2
        exit 2
        ;;
esac

uid_num=$(id -u)

if [ "$uninstall" = true ]; then
    launchctl bootout "gui/${uid_num}/${label}" 2>/dev/null || true
    rm -f "$plist"
    echo "[ergotamine] Uninstalled LaunchAgent ${label}."
    exit 0
fi

splash_bin=$(command -v splash || true)
if [ -z "$splash_bin" ]; then
    echo "[ergotamine] ERROR: 'splash' binary not found in PATH. Install Splash first." >&2
    exit 1
fi

mkdir -p "$model_dir" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

if [ ! -f "$model_dir/$gguf_file" ] || [ ! -f "$model_dir/chat_template.jinja" ]; then
    if [ -n "$source_dir" ]; then
        echo "[ergotamine] Syncing $gguf_file and chat_template.jinja from ${source_dir} ..."
        rsync -av --progress "${source_dir}/${gguf_file}" "${source_dir}/chat_template.jinja" "$model_dir/"
    else
        hf_bin=$(command -v hf || true)
        if [ -z "$hf_bin" ]; then
            echo "[ergotamine] ERROR: 'hf' CLI not found. Install huggingface_hub or pass --source-dir." >&2
            exit 1
        fi
        echo "[ergotamine] Downloading $gguf_file and chat_template.jinja from ${hf_repo} ..."
        HF_XET_HIGH_PERFORMANCE=1 "$hf_bin" download "$hf_repo" \
            "$gguf_file" chat_template.jinja \
            --local-dir "$model_dir"
    fi
fi

echo "[ergotamine] Verifying SHA256 of $model_dir/$gguf_file ..."
actual_sha=$(shasum -a 256 "$model_dir/$gguf_file" | awk '{print $1}')
if [ "$actual_sha" != "$expected_sha" ]; then
    echo "[ergotamine] ERROR: SHA256 mismatch ($actual_sha != $expected_sha)" >&2
    exit 1
fi
echo "[ergotamine] SHA256 verified: $actual_sha"

# Stop any prior instance of this LaunchAgent before rewriting plist
launchctl bootout "gui/${uid_num}/${label}" 2>/dev/null || true

cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${splash_bin}</string>
    <string>serve</string>
    <string>--model</string>
    <string>local/${served_name}</string>
    <string>--model-dir</string>
    <string>${model_dir}/${gguf_file}</string>
    <string>--chat-template-file</string>
    <string>${model_dir}/chat_template.jinja</string>
    <string>--language-only</string>
    <string>--served-model-name</string>
    <string>${served_name}</string>
    <string>--port</string>
    <string>${port}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${log_file}</string>
  <key>StandardErrorPath</key>
  <string>${log_file}</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>$(dirname "$splash_bin"):/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
</dict>
</plist>
EOF

launchctl bootstrap "gui/${uid_num}" "$plist"
echo "[ergotamine] Started LaunchAgent ${label}; waiting for http://127.0.0.1:${port}/v1/models ..."

for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" | grep -q "$served_name"; then
        echo "[ergotamine] READY at http://127.0.0.1:${port}/v1 (model: ${served_name})"
        echo "[ergotamine] Logs: ${log_file}"
        exit 0
    fi
    sleep 2
done

echo "[ergotamine] ERROR: Splash did not become ready within 180s. Check ${log_file}" >&2
exit 1
