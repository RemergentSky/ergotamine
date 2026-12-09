# Permanent Apple Silicon Splash + T3 Code Setup (`Ergotamine-Coder-26B-A3B`)

Run `Ergotamine-Coder-26B-A3B` (`25.91 GiB Q8_0`, `~146 tok/s` decode, `0` hard safety violations) as a permanent background service on your MacBook Pro and wire it into **T3 Code** or any OpenAI-compatible coding agent.

## 1. Install the Permanent LaunchAgent (Apple Silicon)

From your local repo checkout on macOS:

```bash
./scripts/install_macbook_ergotamine_service.sh
```

By default, the installer pulls the flagship **`Q8_0`** GGUF (`25.91 GiB`) and Splash `chat_template.jinja` from [`RemergentSky/Ergotamine-Coder-26B-A3B-GGUF`](https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF) (use `--quant Q6_K` for 36-48 GB Macs or `--quant Q4_K_M` for 24-36 GB Macs):

- Reuses an existing verified GGUF in `~/Models/Ergotamine-Coder-26B-A3B-GGUF` (or an optional `--source-dir /path/to/local/dir` or `host:/path` via `rsync`).
- Verifies exact SHA256 (`45779561234388aca2042e587699de00219e86a73c4771e42f54283858e13935` for `Q8_0`, `7a0e033ff8fb...` for `Q6_K`, `e27850a2fe5d...` for `Q4_K_M`).
- Installs and boots `~/Library/LaunchAgents/com.remergentsky.ergotamine-splash.plist` (`RunAtLoad=true`, `KeepAlive=true`, logs in `~/Library/Logs/ergotamine-splash.log`).
- Waits until `http://127.0.0.1:8001/v1/models` advertises `Ergotamine-Coder-26B-A3B`.

To verify or uninstall later:
```bash
curl -s http://127.0.0.1:8001/v1/models
./scripts/install_macbook_ergotamine_service.sh --uninstall
```

## 2. Wire Into T3 Code / Local Coding Agents

Configure a local OpenAI-compatible provider pointing to:
- **Base URL:** `http://127.0.0.1:8001/v1`
- **Model ID:** `Ergotamine-Coder-26B-A3B`
- **API Key:** `local` (any non-empty placeholder)
- **Recommended context:** `64K-128K` (Splash supports full `1M` declared window with `<1 GB` host RSS overhead on 64 GB unified memory)

## 3. Optional Reverse Tunnel to a Remote Linux Host

If agents on a remote Linux workstation need to call your Mac's local Splash server:
```bash
ssh -N -o ServerAliveInterval=30 -R 127.0.0.1:18001:127.0.0.1:8001 <remote-host>
```

---

<sub>&copy; 2026 Remergent Sky LLC &middot; Remergent Sky and CRAFT MODEL DISTILLERY™ are trademarks of Remergent Sky LLC. Apple Silicon is a trademark of Apple Inc.</sub>
