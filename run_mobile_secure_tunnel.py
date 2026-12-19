"""Start the complete responsive Packaging QC app through a trusted HTTPS tunnel."""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
CLOUDFLARED = TOOLS / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
URL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com", re.I)


def download_cloudflared() -> None:
    TOOLS.mkdir(parents=True, exist_ok=True)
    machine = platform.machine().lower()
    if os.name == "nt":
        arch = "arm64" if "arm" in machine else "amd64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-{arch}.exe"
    elif sys.platform == "darwin":
        arch = "arm64" if "arm" in machine else "amd64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-{arch}.tgz"
        raise RuntimeError("This packaged launcher currently supports Windows. Install cloudflared with Homebrew on macOS.")
    else:
        arch = "arm64" if "aarch64" in machine or "arm64" in machine else "amd64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    print("Downloading the official Cloudflare Tunnel client (one-time setup)...")
    try:
        urllib.request.urlretrieve(url, CLOUDFLARED)
        if os.name != "nt": CLOUDFLARED.chmod(0o755)
    except Exception as exc:
        raise RuntimeError(f"Could not download cloudflared: {exc}\nDownload it manually and place it at: {CLOUDFLARED}") from exc


def wait_for_server(timeout: int = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:5000/api/health", timeout=2) as response:
                if response.status in {200, 503}: return
        except urllib.error.HTTPError as exc:
            if exc.code == 503: return
            time.sleep(1)
        except Exception:
            time.sleep(1)
    raise RuntimeError("The local Flask server did not start on port 5000.")


def main() -> int:
    if not CLOUDFLARED.exists(): download_cloudflared()

    env = os.environ.copy()
    env.update({
        "QC_HOST": "127.0.0.1",
        "QC_PORT": "5000",
        "QC_USE_HTTPS": "0",
        "AUTH_ENABLED": "true",  # the tunnel is open to the whole internet
        "PYTHONUNBUFFERED": "1",
    })
    server = subprocess.Popen([sys.executable, "-u", str(ROOT / "run_dashboard.py")], cwd=ROOT, env=env)
    tunnel = None
    try:
        wait_for_server()
        print("\nLocal QC server is ready. Starting trusted HTTPS tunnel for the unified laptop/mobile pages...\n")
        tunnel = subprocess.Popen(
            [str(CLOUDFLARED), "tunnel", "--url", "http://127.0.0.1:5000", "--no-autoupdate"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1,
        )
        found = False
        assert tunnel.stdout is not None
        for line in tunnel.stdout:
            print(line, end="")
            match = URL_RE.search(line)
            if match and not found:
                found = True
                base = match.group(0).rstrip("/")
                print("\n" + "=" * 72)
                print("OPEN EITHER OF THESE EXACT ADDRESSES ON LAPTOP, ANDROID OR IPHONE:")
                print(f"Inspection: {base}/inspection?scan_type=live")
                print(f"Advanced QC: {base}/advanced")
                print("\nTap Use Camera and choose Allow when prompted.")
                print("Do not open https://192.168.x.x:5000; port 5000 is plain HTTP.")
                print("Keep this window open during the demonstration.")
                print("=" * 72 + "\n")
        return tunnel.wait()
    except KeyboardInterrupt:
        print("\nStopping secure unified QC server...")
        return 0
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1
    finally:
        if tunnel and tunnel.poll() is None: tunnel.terminate()
        if server.poll() is None: server.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
