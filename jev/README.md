# `jev` — Local Jev-Compatible Decision Classifier (`Clef-Flash`)

Local **System 1** decision classifier powered by `ggml-org/Clef-Flash-GGUF` (`Clef-Flash-Q4_K_M.gguf` + `mmproj-Clef-Flash-Q8_0.gguf`) served via `llama-server`'s `/v1/systemone` endpoint on `ROCm0` (port `8091`).

Evaluates `choice`, `noul` (yes/no), and `score` questions jointly in a single forward pass (`output_tokens: 0`) with calibrated probabilities — supporting both text and images.

## Start the Server

```bash
./start-clef-flash.sh
```

- **Endpoint:** `http://127.0.0.1:8091/v1/systemone` (port `8090` was already in use on this machine; pass `--port <PORT>` to override)
- **VRAM (`card1`):** `8,879 / 12,272 MB` (~3.4 GB headroom)

## CLI & Python Usage

```bash
# Signal bot routing
python3 -m jev.cli signal "remind me about Mum's birthday on 4 May, 1 week before"

# Bluesky post + image triage
python3 -m jev.cli bluesky "Testing local Clef-Flash!" --image /path/to/chart.png

# Ad-hoc decision questions
python3 -m jev.cli ask \
  --state "Can we ship this fix before 5pm?" \
  --noul urgent:"Is this urgent?" \
  --choice team:"Which team?" :eng="Engineering",ops="Operations"
```

```python
from jev import JevClient, SIGNAL_ROUTER_QUESTIONS

client = JevClient("http://127.0.0.1:8091")
res = client.decide("add oat milk to shopping list", SIGNAL_ROUTER_QUESTIONS)
route = res.pick("route", min_prob=0.80, fallback="other")
```

## Observed Benchmark Results (`ROCm0`, RX 6750 XT)

Run via `python -m jev.benchmark`:

- **Signal Bot Router (12 cases, 4 joint questions):**
  - `route` accuracy: **12/12 (100.0%)**
  - `reminder_intent` accuracy: **12/12 (100.0%)**
  - Latency: **757.1 ms median** (`759.3 ms` mean)
- **Bluesky Text Triage (6 cases, 4 joint questions):**
  - `topic` accuracy: **6/6 (100.0%)**
  - Latency: **614.0 ms median**
- **Bluesky Multimodal Vision (2 images, 6 joint questions):**
  - `chart+text`: **2,954 ms** (`topic=ai_ml 0.87`, `image_type=chart_or_screenshot 0.98`, `image_has_text=0.92`)
  - `landscape` (PIL illustration): **2,042 ms** (`topic=personal_life 0.92`, `image_type=meme_or_art 0.90`, `image_has_text=0.00`)
