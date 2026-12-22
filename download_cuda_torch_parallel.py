from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import requests

url = "https://mirrors.aliyun.com/pytorch-wheels/cu130/torch-2.13.0%2Bcu130-cp314-cp314-win_amd64.whl"
expected = 1922599627
chunk_size = 64 * 1024 * 1024
base = Path(r"C:\Users\Prakhar\AppData\Local\Temp\opencode\torch-cu130-parts")
base.mkdir(parents=True, exist_ok=True)
final = base.parent / "torch-2.13.0+cu130.whl"
chunks = [(start, min(start + chunk_size, expected) - start) for start in range(0, expected, chunk_size)]


def fetch(index, start, size):
    path = base / f"part-{index:03d}"
    for attempt in range(1, 21):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return index, size
        headers = {"Range": f"bytes={start + have}-{start + size - 1}"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=300) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"expected 206, got {response.status_code}")
                with path.open("ab" if have else "wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        handle.write(block)
        except Exception as error:
            print(f"part {index} retry {attempt}: {error}", flush=True)
            time.sleep(3)
    actual = path.stat().st_size if path.exists() else 0
    if actual != size:
        raise RuntimeError(f"part {index}: expected {size}, got {actual}")
    return index, size


with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(fetch, index, start, size) for index, (start, size) in enumerate(chunks)]
    for done, future in enumerate(as_completed(futures), 1):
        index, size = future.result()
        print(f"completed {done}/{len(chunks)} parts (part {index}, {size})", flush=True)

with final.open("wb") as handle:
    for index in range(len(chunks)):
        with (base / f"part-{index:03d}").open("rb") as part:
            while block := part.read(8 * 1024 * 1024):
                handle.write(block)
if final.stat().st_size != expected:
    raise RuntimeError(f"final size {final.stat().st_size} != {expected}")
print(f"saved {final} ({final.stat().st_size})", flush=True)
