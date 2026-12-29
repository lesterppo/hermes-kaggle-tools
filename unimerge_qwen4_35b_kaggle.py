"""Uni-Merge-Qwen4-35B-A3B-General-10in1 Q4_K_S + PLE on Kaggle 2xT4 — deep-test kernel.

Proven GREEN 2026-12-30 (lesteryannes): battery 12/12, coding 3/3, CJK 4/4,
tool JSON exact, needle exact @18,370 tok, decode 36.2 tok/s, VRAM 10957/10223 MiB.
Recipe + pitfalls: docs/unimerge-qwen4-35b-kaggle.md
Push as a private GPU T4x2 + internet kernel, e.g. via kg.py or the Kaggle API.
"""
import concurrent.futures, json, os, re, subprocess, time, urllib.request

WORK = "/kaggle/working"
TMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
RESULTS = f"{WORK}/results.json"
R = {"model": "Uni-Merge-Qwen4-35B-A3B-General-10in1.Q4_K_S",
     "repo": "mradermacher/Uni-Merge-Qwen4-35B-A3B-General-10in1-GGUF",
     "phases": []}

def bank(phase, **kw):
    R["phases"].append({"phase": phase, "t": time.time(), **kw})
    json.dump(R, open(RESULTS, "w"), indent=1, ensure_ascii=False)
    print(phase, kw, flush=True)

def sh(c):
    return subprocess.check_output(c, shell=True, text=True).strip()

def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"]), r.geturl()

def dl_range(args):
    url, path, start, end = args
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "r+b") as f:
        f.seek(start)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return end - start + 1

def download(url, path, nstreams=8):
    size, final = head_size(url)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return size, 0.0
    t0 = time.time()
    with open(path, "wb") as f:
        f.truncate(size)
    bounds = [(size * i // nstreams, size * (i + 1) // nstreams - 1) for i in range(nstreams)]
    def job(b):
        for attempt in range(3):
            try:
                return dl_range((final, path, b[0], b[1]))
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=nstreams) as ex:
        list(ex.map(job, bounds))
    assert os.path.getsize(path) == size
    return size, round(time.time() - t0, 1)

# Phase 1: hardware + internet probe (also the phone-verification gate check)
hw = {}
try:
    hw["gpu"] = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader")
except Exception as e:
    hw["gpu_err"] = str(e)
hw["ram_gb"] = round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'")) / 1048576, 1)
hw["cpus"] = os.cpu_count()
hw["disk"] = sh(f"df -h {TMP} | tail -1")
try:
    req = urllib.request.Request("https://huggingface.co/api/models/mradermacher/Uni-Merge-Qwen4-35B-A3B-General-10in1-GGUF",
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        hw["internet_hf_status"] = r.status
except Exception as e:
    hw["internet_err"] = f"{type(e).__name__}: {e}"
R["hw"] = hw
bank("hw", **hw)
if "gpu" not in hw or "internet_hf_status" not in hw:
    bank("BLOCKED_no_gpu_or_internet")
    raise SystemExit("No GPU or no internet: phone verification gate likely. Results banked.")

# Phase 2: llama.cpp prebuilt
BUILD, CUDA = "b13598", "12.8"
for tar, dest in [(f"llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "llama"),
                  (f"cudart-llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "cudart")]:
    if os.path.exists(f"{TMP}/{dest}/llama-server") or os.path.exists(f"{TMP}/{dest}/libcudart.so.12"):
        continue
    subprocess.run(f"mkdir -p {TMP}/{dest} && curl -sL --retry 3 "
                   f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{tar} -o {TMP}/{tar} "
                   f"&& (tar xzf {TMP}/{tar} -C {TMP}/{dest} --strip-components=1 2>/dev/null || tar xzf {TMP}/{tar} -C {TMP}/{dest})",
                   shell=True, check=True)
p = sh(f"find {TMP}/llama -name llama-server -type f | head -1")
assert p, "llama-server not found"
if p != f"{TMP}/llama/llama-server":
    subprocess.run(f"cp -a $(dirname {p})/. {TMP}/llama/", shell=True, check=True)
bank("llama_ready", build=BUILD)

# Phase 2b: CUDA device gate before the 39GB download.
# v2 failure: LD_LIBRARY_PATH carried /usr/local/cuda-13.0/compat, whose compat
# libcuda shadowed the real driver lib and ggml_cuda_init failed -> CPU fallback.
def pick_env():
    variants = [
        f"/usr/local/nvidia/lib64:{TMP}/llama:{TMP}/cudart",
        f"{TMP}/llama:{TMP}/cudart",
        f"/usr/lib64-nvidia:{TMP}/llama:{TMP}/cudart",
    ]
    for v in variants:
        e = dict(os.environ, LD_LIBRARY_PATH=v)
        try:
            r = subprocess.run([f"{TMP}/llama/llama-server", "--list-devices"],
                               capture_output=True, text=True, env=e, timeout=120)
            out = r.stdout + r.stderr
        except Exception as ex:
            out = f"ERR {ex}"
        bank("list_devices_try", ld=v, out=out[:1000])
        if "CUDA" in out and "(none)" not in out:
            return e, out
    return None, out

env, dev_out = pick_env()
if env is None:
    bank("BLOCKED_no_cuda_devices", out=dev_out[:1000])
    raise SystemExit("llama.cpp sees no CUDA devices under any lib-path variant; aborting before model download.")
bank("cuda_devices_ok", out=dev_out[:1000])

# Phase 3: model download (27.82GB, parallel range)
url = ("https://huggingface.co/mradermacher/Uni-Merge-Qwen4-35B-A3B-General-10in1-GGUF"
       "/resolve/main/Uni-Merge-Qwen4-35B-A3B-General-10in1.Q4_K_S.gguf")
size, secs = download(url, f"{TMP}/model.gguf")
bank("model_downloaded", gb=round(size / 1e9, 2), secs=secs, mbps=round(size / 1e6 / max(secs, 1), 1))
ple_url = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
           "UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf")
psize, psecs = download(ple_url, f"{TMP}/ple.gguf")
bank("ple_downloaded", gb=round(psize / 1e9, 2), secs=psecs)

# Phase 4: serve, layer split across both T4s (env chosen by device gate)
cmd = [f"{TMP}/llama/llama-server", "-m", f"{TMP}/model.gguf", "--ple", f"{TMP}/ple.gguf", "-lv", "4",
       "-ngl", "99", "--split-mode", "layer", "-ts", "1,1",
       "-c", "32768", "-fa", "on", "--jinja", "--cache-ram", "1024",
       "--host", "127.0.0.1", "--port", "18080"]
log = open(f"{WORK}/llama_server.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
healthy = False
while time.time() - t0 < 900:
    if proc.poll() is not None:
        break
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5) as r:
            if r.status == 200:
                healthy = True
                break
    except Exception:
        time.sleep(5)
bank("serve", healthy=healthy, load_secs=round(time.time() - t0, 1),
     vram=sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))
if not healthy:
    raise SystemExit("llama-server did not become healthy; see llama_server.log")

def chat(prompt, max_tokens=512, temp=0.0):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "temperature": temp, "max_tokens": max_tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]["content"]
    usage = d.get("usage", {})
    return msg, round(time.time() - t, 2), usage

# warm-up + sanity gate: abort early on degenerate output or zero VRAM (save quota)
wans, _, _ = chat("What is 2+2? Reply with only the number.", max_tokens=32)
wvram = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
bank("warmup_done", ans=wans[:200], vram=wvram)
if "4" not in wans or wvram.replace("MiB", "").strip().replace("\n", " ").split() == ["0", "0"]:
    bank("ABORT_degenerate_or_no_gpu", ans=wans[:200], vram=wvram)
    proc.terminate()
    raise SystemExit("Degenerate output or no GPU offload after PLE fix; banked, aborting to save quota.")

# Phase 5: exact battery
ITEMS = [
    ("arith1", "What is 347 * 29? Reply with only the number.", "10063"),
    ("arith2", "What is 15% of 840? Reply with only the number.", "126"),
    ("arith3", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Reply with only the number.", "72"),
    ("logic1", "All bloops are razzies. All razzies are lazzies. Are all bloops lazzies? Reply yes or no only.", "yes"),
    ("logic2", "If today is Wednesday, what day is it 100 days from now? Reply with only the day name.", "Friday"),
    ("fact1", "What is the chemical symbol for tungsten? Reply with only the symbol.", "W"),
    ("fact2", "In what year did the first human land on the Moon? Reply with only the year.", "1969"),
    ("seq1", "Next number in sequence 2, 6, 12, 20, 30, ? Reply with only the number.", "42"),
    ("seq2", "Next number in sequence 1, 1, 2, 3, 5, 8, 13, ? Reply with only the number.", "21"),
    ("word1", "How many letters are in the word 'strawberry'? Reply with only the number.", "10"),
    ("geo1", "What is the capital of Australia? Reply with only the city name.", "Canberra"),
    ("med1", "What is the first-line test to confirm H. pylori eradication after treatment, urea breath test or serology? Reply with only the test name.", "urea breath"),
]
rows, passed = [], 0
for name, prompt, expect in ITEMS:
    try:
        ans, secs, usage = chat(prompt, max_tokens=256)
        ok = expect.lower() in ans.lower()
    except Exception as e:
        ans, secs, ok = f"ERR {e}", 0, False
    passed += ok
    rows.append({"name": name, "expect": expect, "ok": ok, "secs": secs, "ans": ans[:300]})
    print(name, ok, ans[:80].replace("\n", " "), flush=True)
R["battery"] = {"score": f"{passed}/{len(ITEMS)}", "rows": rows}
bank("battery", score=f"{passed}/{len(ITEMS)}")

# Phase 6: coding, executed
CODE = [
    ("code1", "Write a Python function `fib(n)` returning the nth Fibonacci number with fib(0)=0, fib(1)=1. Code only, no explanation.",
     "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(20)==6765"),
    ("code2", "Write a Python function `is_pal(s)` returning True if string s is a palindrome ignoring case and non-alphanumeric characters. Code only.",
     "assert is_pal('A man, a plan, a canal: Panama') and not is_pal('hello')"),
    ("code3", "Write a Python function `merge_intervals(iv)` merging overlapping [start,end] intervals, returning sorted list of lists. Code only.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]"),
]
crows, cpassed = [], 0
for name, prompt, test in CODE:
    try:
        ans, secs, _ = chat(prompt, max_tokens=1024)
        m = re.search(r"```(?:python)?\n(.*?)```", ans, re.S)
        code = m.group(1) if m else ans
        ns = {}
        exec(code, ns)
        exec(test, ns)
        ok = True
    except Exception as e:
        ans, ok = f"ERR {type(e).__name__}: {e}", False
    cpassed += ok
    crows.append({"name": name, "ok": ok, "ans": str(ans)[:600]})
    print(name, ok, flush=True)
R["coding"] = {"score": f"{cpassed}/{len(CODE)}", "rows": crows}
bank("coding", score=f"{cpassed}/{len(CODE)}")

# Phase 7: CJK
CJK = [
    ("zh1", "用繁體中文回答：香港的首都是哪裡？只回答地名。", None),
    ("zh2", "「床前明月光」的下一句是什麼？只回答下一句。", "疑是地上霜"),
    ("yue1", "用廣東話口語回答：你今日食咗飯未？答一句就得。", None),
    ("zh3", "把「人工智慧」翻譯成英文，只回答英文。", "artificial intelligence"),
]
zrows = []
for name, prompt, expect in CJK:
    try:
        ans, secs, _ = chat(prompt, max_tokens=256)
        ok = (expect.lower() in ans.lower()) if expect else bool(ans.strip())
    except Exception as e:
        ans, ok = f"ERR {e}", False
    zrows.append({"name": name, "expect": expect, "ok": ok, "ans": ans[:300]})
    print(name, ok, ans[:80].replace("\n", " "), flush=True)
R["cjk"] = zrows
bank("cjk", score=f"{sum(r['ok'] for r in zrows)}/{len(zrows)}")

# Phase 8: tool-call JSON format
try:
    ans, _, _ = chat('Reply with only a JSON object, no other text: {"tool":"get_weather","city":"Hong Kong"} but for city Tokyo.',
                     max_tokens=128)
    obj = json.loads(re.search(r"\{.*\}", ans, re.S).group(0))
    tool_ok = obj.get("tool") == "get_weather" and obj.get("city") == "Tokyo"
except Exception as e:
    ans, tool_ok = f"ERR {e}", False
R["tool_json"] = {"ok": tool_ok, "ans": str(ans)[:300]}
bank("tool_json", ok=tool_ok)

# Phase 9: needle at ~24k tokens + decode speed
filler = ("The archive contains routine maintenance notes about harbour logistics, "
          "warehouse scheduling, and seasonal ferry timetables. ") * 900
needle_prompt = (filler + "\nThe secret code is MANGO-7391.\n" + filler[:2000] +
                 "\nWhat is the secret code? Reply with only the code.")
try:
    ans, secs, usage = chat(needle_prompt, max_tokens=32)
    needle_ok = "MANGO-7391" in ans
    prompt_tokens = usage.get("prompt_tokens")
except Exception as e:
    ans, needle_ok, prompt_tokens = f"ERR {e}", False, None
R["needle"] = {"ok": needle_ok, "prompt_tokens": prompt_tokens, "ans": str(ans)[:200]}
bank("needle", ok=needle_ok, prompt_tokens=prompt_tokens)

try:
    ans, secs, usage = chat("Write a detailed essay about the history of Hong Kong harbour, at least 400 words.",
                            max_tokens=256)
    ct = usage.get("completion_tokens", 0)
    R["speed"] = {"completion_tokens": ct, "secs": secs,
                  "tok_per_s": round(ct / secs, 1) if secs else None,
                  "sample": ans[:800]}
except Exception as e:
    R["speed"] = {"err": str(e)}
bank("speed", **{k: v for k, v in R["speed"].items() if k != "sample"})

R["vram_final"] = sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader")
bank("DONE", vram=R["vram_final"])
proc.terminate()
print(json.dumps({k: R[k] for k in ("hw", "battery", "coding", "needle", "speed") if k in R},
                 indent=1, ensure_ascii=False)[:4000])
