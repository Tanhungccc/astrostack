"""Patient M45 cache downloader: the Gaia TAP server is intermittently
overloaded (HTTP 500 on async jobs, sync timeouts) — retry the fine-grid
sweep every 20 min for up to 4 hours; the first success writes the cache.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINE = HERE / "dl_m45_fine.py"
CACHE = Path.home() / ".astrostack" / "gaia_cache"
TARGET = CACHE / "gaia_57.1500_24.1900_3.800_18.0.csv"
# accept any of the fallback magnitudes as success
ACCEPT = list(CACHE.glob("gaia_57.15*_24.1900_*.csv")) if CACHE.exists() else []

deadline = time.time() + 4 * 3600
while time.time() < deadline:
    done = [p for p in CACHE.glob("gaia_57.15*_24.1900_*.csv")] if CACHE.exists() else []
    if done:
        print("cache present:", [p.name for p in done], flush=True)
        break
    print("== sweep", time.strftime("%H:%M:%S"), flush=True)
    r = subprocess.run([sys.executable, str(FINE)], capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print("\n".join(tail), flush=True)
    done = [p for p in CACHE.glob("gaia_57.15*_24.1900_*.csv")] if CACHE.exists() else []
    if done:
        print("cache present:", [p.name for p in done], flush=True)
        break
    print("cooling 20 min", flush=True)
    time.sleep(1200)
