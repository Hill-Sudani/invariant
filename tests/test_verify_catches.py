"""Injected faults: verify.py must fail when the evidence or a claim is altered. Works on a temp copy."""
import json, shutil, subprocess, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def repo(tmp_path):
    for d in ("invariant", "results"): shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    [shutil.copy(ROOT / f, tmp_path) for f in ("verify.py", "README.md")]; return tmp_path


def run(repo): return subprocess.run([sys.executable, "verify.py"], cwd=repo, capture_output=True, text=True)
def edit(p, a, b):
    s = p.read_bytes(); assert a in s; p.write_bytes(s.replace(a, b, 1))
def rehash(repo, rel):      # a careful cheat: change the data AND fix up its hash
    sys.path.insert(0, str(repo)); import hashlib
    m = repo / "results/MANIFEST.json"; d = json.loads(m.read_text()); d[rel] = hashlib.sha256((repo / rel).read_bytes()).hexdigest(); m.write_text(json.dumps(d))


def test_clean_passes(repo): assert run(repo).returncode == 0, run(repo).stdout
def test_edited_trace(repo):
    edit(repo / "results/reference/precision.jsonl", b'"argmax_agree": 64', b'"argmax_agree": 63'); r = run(repo)
    assert r.returncode == 1 and "FAIL    manifest" in r.stdout
def test_edited_trace_with_fixed_hash(repo):
    rel = "results/reference/precision.jsonl"
    edit(repo / rel, b'"argmax_agree": 64', b'"argmax_agree": 63'); rehash(repo, rel); r = run(repo)
    assert "PASS    manifest" in r.stdout and "FAIL    precision" in r.stdout
def test_inflated_claim(repo):
    p = repo / "results/claims.json"; c = json.loads(p.read_text()); c["precision"]["fp16"]["agree"] += 1; p.write_text(json.dumps(c)); rehash(repo, "results/claims.json")
    assert "FAIL    precision" in run(repo).stdout
def test_deleted_trace(repo): (repo / "results/reference/fp32.jsonl").unlink(); assert run(repo).returncode == 1
def test_unregistered_trace(repo): (repo / "results/extra.jsonl").write_text("{}\n"); assert "not registered" in run(repo).stdout
def test_truncated_trace_with_fixed_hash(repo):
    rel = "results/reference/fp32.jsonl"; p = repo / rel; p.write_bytes(b"".join(p.read_bytes().splitlines(True)[:-1])); rehash(repo, rel)
    assert "truncated" in run(repo).stdout
def test_dropped_slow_request(repo):
    """The classic way to fake a good p99: leave out the slowest request (and fix the hash)."""
    rel = "results/load/rate8.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); del L[60]; p.write_bytes(b"".join(L)); rehash(repo, rel)
    assert "FAIL    load_runs" in run(repo).stdout
def test_shifted_arrival(repo):
    rel = "results/load/rate8.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); d = json.loads(L[60]); d["arrival"] += 0.5
    L[60] = (json.dumps(d, sort_keys=True) + "\n").encode(); p.write_bytes(b"".join(L)); rehash(repo, rel); assert "not from the seed" in run(repo).stdout
def test_benchmark_dropped_request(repo):
    rel = "results/bench/ours_r8.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); del L[60]; p.write_bytes(b"".join(L)); rehash(repo, rel)
    assert "FAIL    serving_metrics" in run(repo).stdout
def test_benchmark_easier_load_for_us(repo):
    """Leaving out the load level where the baseline wins, for one system only."""
    rel = "results/bench/hf_static_r8.jsonl"; (repo / rel).unlink(); m = repo / "results/MANIFEST.json"; d = json.loads(m.read_text()); del d[rel]; m.write_text(json.dumps(d))
    assert "same load" in run(repo).stdout
def test_adapter_error_over_the_limit(repo):
    rel = "results/engine/adapters.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); d = json.loads(L[60]); assert d["config"] == "fp32_alone"
    d["max_abs"] = 0.02; L[60] = (json.dumps(d, sort_keys=True) + "\n").encode(); p.write_bytes(b"".join(L)); rehash(repo, rel); assert "FAIL    adapters_vs_merged" in run(repo).stdout
def test_one_changed_logit_hash(repo):
    """One vector of 118,784 differs, and the manifest is fixed up."""
    rel = "results/divergence/invariant_batch64.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); d = json.loads(L[60]); d["sha"][5] = "0" * 24
    L[60] = (json.dumps(d, sort_keys=True) + "\n").encode(); p.write_bytes(b"".join(L)); rehash(repo, rel); assert "FAIL    invariance" in run(repo).stdout
def test_stress_run_without_stress(repo):
    rel = "results/divergence/invariant_stress.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); d = json.loads(L[-2]); assert d["preemptions"] > 0
    d["preemptions"] = 0; L[-2] = (json.dumps(d, sort_keys=True) + "\n").encode(); p.write_bytes(b"".join(L)); rehash(repo, rel); assert "did not preempt" in run(repo).stdout
def test_uncaught_bug(repo):
    rel = "results/engine/bugs.jsonl"; p = repo / rel; L = p.read_bytes().splitlines(True); i = next(i for i, l in enumerate(L) if b'"bug": "position"' in l and i); d = json.loads(L[i]); d["differ"] = 0
    L[i] = (json.dumps(d, sort_keys=True) + "\n").encode(); p.write_bytes(b"".join(L)); rehash(repo, rel); assert "nobody noticed position" in run(repo).stdout
def test_prettier_readme(repo): edit(repo / "README.md", b"**93.0%**", b"**99.0%**"); assert "FAIL    readme" in run(repo).stdout
