"""List filenames inside a remote zip using HTTP range requests (no full download)."""
import struct
import sys
import urllib.request

EOCD_SIG = b"PK\x05\x06"
CDIR_SIG = b"PK\x01\x02"


def fetch(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_remote_zip(url):
    head = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as r:
        size = int(r.headers["Content-Length"])

    tail_start = max(0, size - 65557)
    tail = fetch(url, tail_start, size - 1)
    i = tail.rfind(EOCD_SIG)
    if i < 0:
        raise RuntimeError("End-of-central-directory not found")
    _, _, _, n_total, n_entries, cd_size, cd_offset, _ = struct.unpack(
        "<4s4H2LH", tail[i : i + 22]
    )

    cdir = fetch(url, cd_offset, cd_offset + cd_size - 1)
    names, pos = [], 0
    while pos < len(cdir) and cdir[pos : pos + 4] == CDIR_SIG:
        # central directory file header: fixed 46 bytes, name at offset 46
        name_len, extra_len, comment_len = struct.unpack("<3H", cdir[pos + 28 : pos + 34])
        names.append(cdir[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace"))
        pos += 46 + name_len + extra_len + comment_len
    return size, n_entries, names


if __name__ == "__main__":
    for url in sys.argv[1:]:
        size, n, names = list_remote_zip(url)
        print(f"\n=== {url.rsplit('/', 1)[-1]}  ({size/1e6:.1f} MB, {n} entries) ===")
        ppm = [x for x in names if x.lower().endswith(".ppm")]
        print(f"ppm files: {len(ppm)}")
        if ppm:
            print("first:", ppm[0])
            print("last :", ppm[-1])
        others = [x for x in names if not x.lower().endswith(".ppm")]
        if others:
            print("non-ppm:", others[:10])
