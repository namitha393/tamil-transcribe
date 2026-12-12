"""Small local LLMs (4-bit GGUF, llama.cpp on the Mac GPU), offline, Tamil -> English,
one whole paragraph at a time, from OUR transcript — the same instructions the cloud LLM got.

  python translate_local_llm.py sarvam|gemma|qwen

Safety (this Mac has 17 GB shared memory): one model at a time; a watchdog thread stops the
server if swap grows by > 1.5 GB or free disk falls below 3 GB. The model file is deleted after
the run to save disk. Records seconds per paragraph and the server's peak memory."""
import json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
MODELS = {
    "sarvam": ("mradermacher/sarvam-translate-GGUF", "sarvam-translate.Q4_K_M.gguf", "sarvam-translate-4bit"),
    "gemma": ("google/gemma-3-4b-it-qat-q4_0-gguf", "gemma-3-4b-it-q4_0.gguf", "gemma3-4b-4bit"),
    "gemma_alt": ("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf", "gemma3-4b-4bit"),
    "qwen": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", "qwen3.5-4b-4bit"),
}
INSTRUCTIONS = (
    "You translate automatic transcripts of a spoken Tamil astrology class into English. The Tamil came from a "
    "speech-recognition model, so it has mishearings, odd word splits and punctuation guessed from pauses. A teacher "
    "explains astrology to attendees on an online call; attendees interject; English words are mixed in.\n"
    "Translate the WHOLE passage as one paragraph into natural English that conveys what the teacher means and "
    "intends (not word-for-word). Use context within the passage to interpret obviously misheard words only when "
    "the intended word is clear; otherwise write [unclear: <romanised word>]. Do not add information that is not "
    "in the Tamil. Keep astrology terms sensible: translate them or keep the term with a short gloss in brackets. "
    "Output only the English translation.")

def swap_used_mb():
    out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out); return float(m.group(1)) if m else 0.0

def disk_free_gb():
    return shutil.disk_usage(str(Path.home())).free / 1e9

def main(which):
    repo, fname, tag = MODELS[which]
    print(f"downloading {repo}/{fname} ...", flush=True)
    path = hf_hub_download(repo, fname)
    port = 8091
    server = subprocess.Popen(["llama-server", "-m", path, "--port", str(port), "-c", "4096", "-ngl", "99",
                               "--jinja", "--temp", "0", "-np", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_swap, stop, peak = swap_used_mb(), threading.Event(), {"rss_gb": 0.0}
    def watchdog():
        while not stop.is_set():
            rss = subprocess.run(["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True).stdout.strip()
            if rss: peak["rss_gb"] = max(peak["rss_gb"], int(rss) / 1e6)
            if swap_used_mb() - base_swap > 2500 or disk_free_gb() < 2:
                print("!! WATCHDOG: memory/disk pressure — stopping the model", flush=True)
                server.send_signal(signal.SIGTERM); os._exit(2)
            time.sleep(2)
    threading.Thread(target=watchdog, daemon=True).start()
    for _ in range(300):  # wait for the server
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except Exception: time.sleep(2)
    U = json.load(open(HERE / "units.json"))
    out = HERE / "out" / f"{tag}-paragraph__ours.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    times = []
    for u in U:
        if u["id"] in res: continue
        if which == "sarvam":   # Sarvam-Translate's documented prompt
            msgs = [{"role": "system", "content": "Translate the text below to English."}, {"role": "user", "content": u["ours"]}]
        else:
            msgs = [{"role": "user", "content": INSTRUCTIONS + "\n\nTamil passage:\n" + u["ours"]}]
        body = {"messages": msgs, "temperature": 0, "max_tokens": 1000}
        if which == "qwen": body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        txt = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"]
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        times.append(time.time() - t0); res[u["id"]] = txt
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"{tag} {u['id']} {times[-1]:.0f}s  peak {peak['rss_gb']:.1f} GB", flush=True)
    stop.set(); server.terminate(); server.wait(timeout=30)
    meta = {"model": f"{repo}/{fname}", "file_gb": round(Path(path).stat().st_size / 1e9, 2),
            "peak_server_rss_gb": round(peak["rss_gb"], 2), "seconds_per_paragraph": round(sum(times) / max(1, len(times)), 1)}
    (HERE / "out" / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1))
    print("META", json.dumps(meta), flush=True)
    real = Path(path).resolve(); Path(path).unlink(missing_ok=True); real.unlink(missing_ok=True)  # free disk

if __name__ == "__main__":
    main(sys.argv[1])
