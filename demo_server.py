"""Live translation demo: local WMT14 NCM checkpoint next to a hosted GPT-style model."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import threading
import time
from pathlib import Path
import urllib.error
import urllib.request

import torch

import official_cpu
from openrouter_eval import build_messages

ROOT = Path(__file__).resolve().parent
DEMO_HTML = ROOT / "demo.html"
NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
STATE = {"lock": threading.Lock()}


def load_models(device, threads):
    torch.set_num_threads(threads)
    tokenizer, model, initial_probabilities, config, picker = official_cpu.load_checkpoint(
        ROOT / "vendor" / "ncm", ROOT / "artifacts" / "wmt14", device, threads
    )
    STATE.update(
        device=device,
        ncm_tokenizer=tokenizer,
        ncm_model=model,
        ncm_config=config,
        ncm_picker=picker,
    )


@torch.inference_mode()
def translate_ncm(source, seed):
    tokenizer = STATE["ncm_tokenizer"]
    model = STATE["ncm_model"]
    picker = STATE["ncm_picker"]
    settings = STATE["ncm_config"].generation
    ids = tokenizer.pre_tokenizer.hf_tokenizer.encode(source, add_special_tokens=False)
    ids = ids[:model.prefix_len]
    ids += [tokenizer.pre_tokenizer.pad_token_id] * (model.prefix_len - len(ids))
    prefix = torch.tensor([ids], dtype=torch.long, device=STATE["device"])
    torch.manual_seed(seed)
    _, latent = model.generate(
        None,
        prefix,
        temperature=float(settings.get("temperature", 1.0)),
        top_k=int(settings.get("top_k", 1)),
        top_p=float(settings.get("top_p", 0.0)),
        use_kv_cache=True,
        soft_decisions=bool(settings.get("soft_decisions", False)),
        soft_temperature=float(settings.get("soft_temperature", 1.0)),
        return_latent=True,
        return_trajectory=True,
    )
    steps = []
    for level, level_latent in enumerate(latent[0]):
        output_ids = picker(tokenizer.vqvae.decoder(level_latent.unsqueeze(0)))[0]
        steps.append(
            {
                "level": level + 1,
                "codes": int(model.levels[level]),
                "text": official_cpu.decode_row(tokenizer, output_ids, cut_at_eos=True),
            }
        )
    final_ids = picker(tokenizer.vqvae.decoder(latent[0, -1].unsqueeze(0)))[0]
    ids_list = final_ids.tolist()
    eos = tokenizer.pre_tokenizer.eos_token_id
    token_count = ids_list.index(eos) if eos in ids_list else len(ids_list)
    return {
        "model": "WMT14 NCM (released checkpoint)",
        "levels": [int(value) for value in model.levels],
        "steps": steps,
        "text": steps[-1]["text"],
        "tokens": token_count,
        "generator_parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer_parameters": sum(p.numel() for p in tokenizer.vqvae.parameters()),
    }


def stream_nim(source, seed, api_key, timeout=120):
    body = {
        "model": NIM_MODEL,
        "messages": build_messages(source),
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 512,
        "seed": seed,
        "stream": True,
    }
    request = urllib.request.Request(
        NIM_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"NIM HTTP {error.code}: {detail}") from error
    with response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            choices = chunk.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content


def parse_translate_request(payload):
    text = str(payload.get("text", "")).strip()
    if not 1 <= len(text) <= 2000:
        raise ValueError("text must be 1 to 2000 characters")
    try:
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise ValueError("seed must be an integer") from None
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed")
    return text, seed


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_event(self, event, data):
        frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/", "/demo.html"):
            self.send_json({"error": "not found"}, 404)
            return
        body = DEMO_HTML.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/translate":
            self.send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            text, seed = parse_translate_request(json.loads(self.rfile.read(length) or b"{}"))
        except (ValueError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, 400)
            return
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            self.send_json({"error": "NVIDIA_API_KEY is not set in the server environment"}, 500)
            return

        events = queue.Queue()

        def ncm_worker():
            try:
                with STATE["lock"]:
                    started = time.perf_counter()
                    result = translate_ncm(text, seed)
                    result["seconds"] = time.perf_counter() - started
                events.put(("ncm", result))
            except Exception as error:  # surface failures in the page instead of hanging it
                events.put(("error", {"side": "ncm", "message": str(error)}))
            finally:
                events.put(("_side_done", None))

        def nim_worker():
            try:
                started = time.perf_counter()
                for content in stream_nim(text, seed, api_key):
                    events.put(("gpt_delta", {"content": content}))
                events.put(("gpt_done", {"seconds": time.perf_counter() - started}))
            except Exception as error:
                events.put(("error", {"side": "gpt", "message": str(error)}))
            finally:
                events.put(("_side_done", None))

        for worker in (ncm_worker, nim_worker):
            threading.Thread(target=worker, daemon=True).start()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        finished = 0
        try:
            self.send_event("start", {"seed": seed, "gpt_model": NIM_MODEL})
            while finished < 2:
                kind, data = events.get()
                if kind == "_side_done":
                    finished += 1
                    continue
                self.send_event(kind, data)
            self.send_event("done", {"seed": seed, "gpt_model": NIM_MODEL})
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    load_models(device, args.threads)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Demo ready at http://{args.host}:{args.port} (device={device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
