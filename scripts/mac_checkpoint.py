"""Check the benchmark inputs once, then bind resumable trials to that run."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

OFFICIAL = "thinkingmachines/Inkling-2-Mini"
WEIGHT = (19526019168, "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1")
GGUF = (17627963488, "d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37")


def digest(path, expected=None):
    size = path.stat().st_size
    if not size or (expected and size != expected[0]):
        raise ValueError(f"unexpected file size for {path}: {size}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    if expected and h.hexdigest() != expected[1]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return h.hexdigest()


def model_files(root, repo, gguf):
    pinned = repo == OFFICIAL
    config = root / "config.json"
    tokenizer = root / "tokenizer.json"
    paths = {config: None, tokenizer: None}
    index = root / "model.safetensors.index.json"
    if index.exists():
        paths[index] = None
        mapping = json.loads(index.read_bytes()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty or invalid weight_map")
        shards = set(mapping.values())
    else:
        shards = {"model.safetensors"}
    if pinned and len(shards) != 1:
        raise ValueError("the pinned model uses one shard")
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {name!r}")
        paths[root / name] = WEIGHT if pinned else None
    if gguf:
        paths[Path(gguf)] = GGUF if pinned else None
    result = {}
    for path, expected in paths.items():
        result[str(path)] = digest(path, expected)
    if pinned:
        if result[str(config)] != "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2":
            raise ValueError("unexpected Inkling configuration")
        if index.exists() and result[str(index)] != "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838":
            raise ValueError("unexpected Inkling weight index")
        loop = json.loads(config.read_bytes())["text_config"]["loop_config"]
        if loop["num_passes"] != 3 or loop["is_varloop"] is not False:
            raise ValueError("expected the fixed three-pass model")
        if result[str(tokenizer)] != "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6":
            raise ValueError("unexpected Inkling tokenizer")
    return result


def atomic_write(path, content):
    f = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def initialize(data, manifest, resume):
    meta = data.with_suffix(".manifest.json")
    if resume:
        if not data.is_file() or json.loads(meta.read_text()) != manifest:
            raise ValueError("cannot resume with missing data or changed host, files or settings")
    else:
        if meta.exists() or data.exists():
            raise ValueError("checkpoint already exists")
        atomic_write(meta, json.dumps(manifest, indent=2, sort_keys=True))
        atomic_write(data, "")


def main():
    data, resume, root, repo, gguf, prompt, *settings = sys.argv[1:]
    print("Checking model files and computing SHA-256 digests...", flush=True)
    files = model_files(Path(root), repo, gguf)
    extra = [Path("target/inkling"), *Path(".").glob("*.blood"),
             Path("scripts/cloud_mac_profile.sh"), Path("scripts/bench_head_to_head.py"),
             Path("scripts/mac_trials.py"), Path("scripts/mac_checkpoint.py")]
    if gguf:
        extra += [Path(".llama.cpp/build/bin") / name for name in ("llama-completion", "llama-tokenize")]
        extra += sorted(Path(".llama.cpp/build/bin").glob("*.dylib"))
    if prompt:
        extra.append(Path(prompt))
    else:
        extra += sorted(Path("tests/fixtures/prompts").glob("prompt_*_exact.txt"))
    files.update({str(p): digest(p) for p in extra})
    host = hashlib.sha256(platform.node().encode()).hexdigest()
    initialize(Path(data), dict(files=files, host=host, repo=repo, settings=settings), resume == "1")


if __name__ == "__main__":
    main()
