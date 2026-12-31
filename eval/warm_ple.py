#!/usr/bin/env python3
"""Warm page cache for CPU-resident per-layer-embedding tensor(s) of a GGUF file.

Sequential read of the PLE range populates the shared page cache so llama-server
mmap lookups hit RAM instead of doing random HDD faults (SMR disk ~4 req/s otherwise).
"""
import os
import sys
import time

try:
    from gguf import GGUFReader  # noqa: E402
except ImportError:
    import os
    gguf_py = os.environ.get("GGUF_PY")
    if not gguf_py:
        raise SystemExit("Install llama.cpp's gguf package (pip install -e <llama.cpp>/gguf-py) or set GGUF_PY=<llama.cpp>/gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    from gguf import GGUFReader  # noqa: E402


def main():
    path = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 else "per_layer_token_embd"
    t0 = time.time()
    reader = GGUFReader(path)
    ranges = []
    tensors = reader.tensors
    items = tensors.items() if hasattr(tensors, "items") else [(t.name, t) for t in tensors]
    for name, t in items:
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        if only not in str(name):
            continue
        off = reader.data_offset + int(t.data_offset)
        nbytes = int(t.n_bytes)
        ranges.append((str(name), off, nbytes))
    if not ranges:
        print(f"[warm_ple] no tensor matching {only} in {path}", flush=True)
        return
    fd = os.open(path, os.O_RDONLY)
    chunk = 16 * 1024 * 1024
    for name, off, nbytes in ranges:
        print(f"[warm_ple] warming {name} off={off} bytes={nbytes/1e9:.2f}GB", flush=True)
        try:
            os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_WILLNEED)
        except Exception:
            pass
        done = 0
        while done < nbytes:
            n = os.pread(fd, min(chunk, nbytes - done), off + done)
            if not n:
                break
            done += len(n)
        print(f"[warm_ple] {name} done {done/1e9:.2f}GB in {time.time()-t0:.1f}s", flush=True)
    os.close(fd)
    print(f"[warm_ple] TOTAL {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
