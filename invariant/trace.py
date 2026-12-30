"""Raw traces are the only source of truth: every published number is recomputed from them.

A trace is a JSONL file. Line 1 is a header (kind, environment, config). Its SHA-256 goes in
results/MANIFEST.json when the run ends. verify.py refuses to read a trace whose hash is off.
"""
import hashlib, json, os, platform, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "MANIFEST.json"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t) -> str:
    """Hash of the exact bits (so -0.0 != 0.0 and NaN payloads count), plus dtype and shape."""
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def gpu_state() -> dict:
    exe = "/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "nvidia-smi"
    q = "temperature.gpu,power.draw,clocks.sm,memory.used,driver_version"
    try:
        v = subprocess.check_output([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"], text=True, timeout=10)
        return dict(zip(q.split(","), [x.strip() for x in v.strip().split(",")]))
    except Exception as e:
        return {"error": str(e)[:100]}


def swap_pages():
    """Pages swapped in and out since boot. Header vs footer shows whether a run swapped (timings are then void)."""
    try:
        v = dict(l.split() for l in open("/proc/vmstat")); return [int(v["pswpin"]), int(v["pswpout"])]
    except OSError: return None


def swapped(header, footer) -> bool:
    a, b = header["env"].get("swap_pages"), footer.get("swap_pages")
    if a is None or b is None: raise ValueError("trace has no swap counters")
    return a != b


def code_sha() -> str:
    """Hash of the engine source, so every trace says exactly which code produced it."""
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "invariant").rglob("*.py")))).hexdigest()[:16]


def environment() -> dict:
    import torch, transformers
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(), "gpu_state": gpu_state(), "swap_pages": swap_pages(), "code": code_sha()}


class Trace:
    def __init__(self, path, kind: str, config: dict):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", newline="\n", encoding="utf8")
        self.write({"header": True, "kind": kind, "config": config, "env": environment()})

    def write(self, rec: dict):
        self.f.write(json.dumps(rec, sort_keys=True) + "\n"); self.f.flush()   # a crash must not hide how far we got

    def close(self) -> str:
        self.write({"footer": True, "gpu_state": gpu_state(), "swap_pages": swap_pages()})
        self.f.close()
        return register(self.path)


def register(path) -> str:
    """Record the file's hash. Two runs may finish at the same moment, so only one at a time may edit the manifest."""
    lock = MANIFEST.with_suffix(".lock"); rel = Path(path).resolve().relative_to(ROOT).as_posix(); sha = sha256_file(path)
    for _ in range(600):
        try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL)); break
        except (FileExistsError, PermissionError): time.sleep(0.05)
    else: raise TimeoutError(f"{lock} is still there: delete it if no run is active")
    try:
        m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}; m[rel] = sha
        MANIFEST.write_text(json.dumps(dict(sorted(m.items())), indent=1) + "\n", newline="\n")
    finally: os.remove(lock)
    return sha


def load(path, timed=False):
    """-> (header, rows). timed=True also rejects a run during which the machine swapped. Raises if the file is not exactly what was registered."""
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    want = json.loads(MANIFEST.read_text()).get(rel)
    got = sha256_file(path)
    if want != got:
        raise ValueError(f"{rel}: sha256 {got[:12]} does not match manifest {str(want)[:12]}")
    lines = [json.loads(l) for l in open(path, encoding="utf8")]
    if not lines[0].get("header") or not lines[-1].get("footer"):
        raise ValueError(f"{rel}: truncated trace")
    if timed and swapped(lines[0], lines[-1]):
        raise ValueError(f"{rel}: machine swapped during a timed run, rerun it")
    return lines[0], lines[1:-1]
