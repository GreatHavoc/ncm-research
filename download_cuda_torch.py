from pathlib import Path
import time
import requests

url = "https://download.pytorch.org/whl/cu130/torch-2.13.0%2Bcu130-cp314-cp314-win_amd64.whl"
path = Path(r"C:\Users\Prakhar\AppData\Local\Temp\opencode\torch-2.13.0+cu130.whl")
path.parent.mkdir(parents=True, exist_ok=True)
head = requests.head(url, allow_redirects=True, timeout=120)
head.raise_for_status()
expected = int(head.headers.get("Content-Length", 0))
print(f"expected {expected}", flush=True)
for attempt in range(1, 21):
    size = path.stat().st_size if path.exists() else 0
    if expected and size == expected:
        break
    print(f"attempt {attempt}: {size}/{expected}", flush=True)
    headers = {"Range": f"bytes={size}-"} if size else {}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=120) as response:
            if response.status_code == 206:
                mode = "ab"
            elif response.status_code == 200:
                mode = "wb"
                size = 0
            else:
                response.raise_for_status()
            with path.open(mode) as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
    except requests.exceptions.RequestException as error:
        print(f"retry: {error}", flush=True)
        time.sleep(5)
actual = path.stat().st_size
if expected and actual != expected:
    raise RuntimeError(f"expected {expected}, got {actual}")
print(f"saved {path} ({actual})", flush=True)
