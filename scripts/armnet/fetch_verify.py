"""Fetch ArmnetBench files by their resolve URLs and check each against the Hub's sha256.

    python fetch_verify.py <dest> [filelist]     # default: every file in the tree
    python fetch_verify.py <dest> --manifest     # verify all and write MANIFEST.json

The Hub's tree listing (with lfs_sha256 per file) is the one `hf download` cached
in <dest>/.cache/huggingface/trees/<rev>.json.  Resolve URLs are not counted
against the API quota that stopped `hf download`.  Stdlib only.
"""
import datetime
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "armnet/armnetbench_v01_robometer"
REV = "087b1d4f42a4e2df4ca79a191a943a4f756865e7"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def want(meta: dict) -> str | None:
    return meta.get("lfs_sha256")


def fetch(dest: Path, rel: str, meta: dict) -> str:
    p = dest / rel
    if p.is_file() and p.stat().st_size == meta["size"] and (want(meta) is None or sha256(p) == want(meta)):
        return "ok"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    for attempt in range(8):
        try:
            with urllib.request.urlopen(URL + rel, timeout=120) as r, open(tmp, "wb") as fh:
                while b := r.read(1 << 20):
                    fh.write(b)
            if tmp.stat().st_size == meta["size"] and (want(meta) is None or sha256(tmp) == want(meta)):
                tmp.rename(p)
                return "fetched"
        except Exception as exc:  # 429 / network: back off and retry
            err = exc
        time.sleep(min(300, 15 * 2 ** attempt))
    return f"FAILED {rel}"


def main() -> int:
    dest = Path(sys.argv[1])
    tree = json.loads((dest / ".cache/huggingface/trees" / f"{REV}.json").read_text())["files"]
    if len(sys.argv) > 2 and sys.argv[2] == "--manifest":
        files, bad = [], []
        for rel, meta in sorted(tree.items()):
            p = dest / rel
            got = sha256(p) if p.is_file() else None
            if got is None or (want(meta) and got != want(meta)) or p.stat().st_size != meta["size"]:
                bad.append(rel)
            files.append({"path": rel, "size": meta["size"], "sha256": got,
                          "hub_lfs_sha256": want(meta), "hub_blob_id": meta.get("blob_id")})
        date = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
        (dest / "MANIFEST.json").write_text(json.dumps({
            "source": f"https://huggingface.co/datasets/{REPO}", "revision": REV,
            "licence": "Apache-2.0", "paper": "arXiv 2607.24481", "written": date,
            "file_count": len(files), "files_not_matching_hub": bad, "files": files}, indent=1) + "\n")
        print(f"MANIFEST: {len(files)} files, {len(bad)} not matching the Hub")
        return 1 if bad else 0
    rels = ([l.strip() for l in open(sys.argv[2]) if l.strip()] if len(sys.argv) > 2
            else sorted(tree))
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: fetch(dest, r, tree[r]), rels))
    failed = [r for r in res if r.startswith("FAILED")]
    print(f"{len(rels)} files: {res.count('ok')} already ok, {res.count('fetched')} fetched, "
          f"{len(failed)} failed")
    for f in failed[:20]:
        print(f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
