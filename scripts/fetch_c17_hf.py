"""Download the Camelyon17-WILDS archive from its HuggingFace mirror (pangwei/wilds-camelyon17, the same CodaLab
bundle 0xe45e15f39fb54e9d9e919556af67aabe) in parallel byte ranges, resumably, and verify its SHA-256.
The CodaLab server does not support resumed downloads, so a dropped connection restarts a 10.7 GB transfer.

    python scripts/fetch_c17_hf.py $HISTOPATH_DATA/wilds/camelyon17_v1.0
writes <dest>/archive.tar.gz (the name prepare_c17.py expects) and <dest>/metadata.csv.
"""
import concurrent.futures as cf
import hashlib
import os
import subprocess
import sys
import time
import urllib.request

URL = "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/main/camelyon17_v1.0.tar.gz"
SIZE = 10658894493
SHA = "9895fa1f425cf4bc3454ca48dc18bd0a861c893d22df2b80cbd0d0e6d9cfe0b0"
PARTS = int(os.environ.get("C17_PARTS", "16"))


def part(i, dest):
    lo = i * SIZE // PARTS
    hi = (i + 1) * SIZE // PARTS - 1
    f = os.path.join(dest, f".part{i:02d}")
    for attempt in range(30):
        have = os.path.getsize(f) if os.path.exists(f) else 0
        if have == hi - lo + 1:
            return i, "ok"
        req = urllib.request.Request(URL, headers={"Range": f"bytes={lo + have}-{hi}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(f, "ab") as out:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    out.write(b)
        except Exception as e:  # noqa: BLE001
            print(f"part {i} attempt {attempt}: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(5 + attempt)
    return i, "FAIL"


def main():
    dest = sys.argv[1]
    os.makedirs(dest, exist_ok=True)
    tmp = os.path.join(dest, "hf_download")
    os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(PARTS) as ex:
        res = list(ex.map(lambda i: part(i, tmp), range(PARTS)))
    assert all(s == "ok" for _, s in res), res
    out = os.path.join(tmp, "camelyon17_v1.0.tar.gz")
    h = hashlib.sha256()
    with open(out, "wb") as fo:
        for i in range(PARTS):
            with open(os.path.join(tmp, f".part{i:02d}"), "rb") as fi:
                while True:
                    b = fi.read(1 << 24)
                    if not b:
                        break
                    h.update(b)
                    fo.write(b)
    assert h.hexdigest() == SHA, ("sha256 mismatch", h.hexdigest())
    for i in range(PARTS):
        os.remove(os.path.join(tmp, f".part{i:02d}"))
    os.replace(out, os.path.join(dest, "archive.tar.gz"))
    print(f"downloaded and verified in {time.time() - t0:.0f}s", flush=True)
    subprocess.run(f"cd {dest} && tar -xzf archive.tar.gz --wildcards '*metadata.csv' && "
                   "find . -name metadata.csv", shell=True, check=True)


if __name__ == "__main__":
    main()
