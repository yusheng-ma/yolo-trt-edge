#!/usr/bin/env python3
"""Terminal dashboard: GPU status on a few nodes + this project's running jobs.

Polls each node over ssh (read-only: nvidia-smi + ps), refreshes in place.

    python tools/jobmon.py --nodes nodeA nodeB          # refresh every 10 s, ctrl-C to quit
    python tools/jobmon.py --nodes nodeA --once

Node names are passed on the command line (keep them in a git-ignored local
wrapper, not in the repo).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import shlex
import subprocess
import time
from pathlib import Path

PROGRESS_DIR = Path.home() / ".cache/edge-yolo/progress"  # written by scripts/common.py Progress (shared home)
# Only real job processes (python running any script in scripts/ or analysis/, the suite script, or a
# C++ binary), not shells whose command line merely mentions them. Columns: pid ppid etime args.
JOB_PATTERN = (r"^ *[0-9]+ +[0-9]+ +[-0-9:]+ +(\S*python\S* +\S*(scripts|analysis)/[A-Za-z0-9_]+\.py"
               r"|\S*bash +\S*scripts/run_suite\.sh|\S*cpp/build/)")

REMOTE = r"""
echo '#NOW'
date +%s
echo '#GPU'
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits
echo '#APPS'
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits
echo '#BUS'
nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
echo '#PS'
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid= -p $p; done
echo '#JOBS'
ps -u "$USER" -o pid=,ppid=,etime=,args= | grep -E 'PATTERN' | grep -v grep
""".replace("PATTERN", JOB_PATTERN)

GREEN, YELLOW, RED, DIM, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def poll(node: str, timeout: int) -> dict:
    try:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}", node,
                              "bash -c " + shlex.quote(REMOTE)],
                             capture_output=True, text=True, timeout=timeout + 15).stdout
    except subprocess.TimeoutExpired:
        return {"node": node, "error": "timeout"}
    sec, data = None, {"NOW": [], "GPU": [], "APPS": [], "BUS": [], "PS": [], "JOBS": []}
    for line in out.splitlines():
        if line.startswith("#"):
            sec = line[1:]
        elif sec and line.strip():
            data[sec].append(line.strip())
    if not data["GPU"]:
        return {"node": node, "error": "no response"}
    users = {}
    for line in data["PS"]:
        parts = line.split()
        if len(parts) == 2:
            users[parts[1]] = parts[0]
    bus2idx = {b.split(",")[1].strip(): b.split(",")[0].strip() for b in data["BUS"]}
    apps = {}
    for line in data["APPS"]:
        bus, pid, mem = [x.strip() for x in line.split(",")]
        apps.setdefault(bus2idx.get(bus, "?"), []).append((users.get(pid, "?"), pid, mem))
    gpus = []
    for line in data["GPU"]:
        idx, name, util, used, total, temp, power = [x.strip() for x in line.split(",")]
        gpus.append({"idx": idx, "name": name.replace("NVIDIA ", "").replace("GeForce ", ""),
                     "util": util, "used": used, "total": total, "temp": temp, "power": power,
                     "apps": apps.get(idx, [])})
    # Node clock: progress files carry that node's timestamps, and node clocks can differ.
    now = float(data["NOW"][0]) if data["NOW"] else time.time()
    return {"node": node, "gpus": gpus, "jobs": data["JOBS"], "now": now}


def fmt_secs(x: float) -> str:
    x = int(max(x, 0))
    return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}" if x >= 3600 else f"{x // 60:02d}:{x % 60:02d}"


def progress_line(node: str, pid: str, now: float) -> str | None:
    """tqdm-style line from the job's progress file, if any."""
    f = PROGRESS_DIR / f"{node}_{pid}.json"
    try:
        p = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    elapsed = now - p["phase_start"]
    done, total = p.get("done", 0), p.get("total")
    stale = f" {RED}(no update {fmt_secs(now - p['updated'])}){RESET}" if now - p.get("updated", now) > 120 else ""
    if not total:
        return f"{p['phase']}  elapsed {fmt_secs(elapsed)}{stale}"
    frac = min(done / total, 1.0)
    width = 28
    bar = "█" * int(frac * width) + "░" * (width - int(frac * width))
    rate = done / elapsed if elapsed > 0 and done else 0.0
    eta = fmt_secs((total - done) / rate) if rate else "?"
    return (f"{p['phase']:<20} {frac * 100:5.1f}% |{bar}| {done}/{total} "
            f"[{fmt_secs(elapsed)}<{eta}, {rate:.1f} it/s]{stale}")


def render(results: list[dict], interval: int | None) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hdr = f"{BOLD}edge-yolo jobmon{RESET}  {now}" + (f"  {DIM}(every {interval}s, ctrl-C to quit){RESET}" if interval else "")
    lines = [hdr, "", f"{BOLD}{'NODE':<9}{'GPU':<4}{'MODEL':<12}{'STATE':<7}{'UTIL':>5}{'MEM (GiB)':>13}{'TEMP':>6}{'POWER':>7}   USERS{RESET}"]
    for r in results:
        if "error" in r:
            lines.append(f"{r['node']:<9}{RED}{r['error']}{RESET}")
            continue
        for g in r["gpus"]:
            free = not g["apps"]
            state = f"{GREEN}{'FREE':<7}{RESET}" if free else f"{YELLOW}{'BUSY':<7}{RESET}"
            mem = f"{int(g['used']) / 1024:5.1f}/{int(g['total']) / 1024:4.1f}"
            who = ", ".join(f"{u}({p}) {int(m) / 1024:.1f}G" for u, p, m in g["apps"]) or "-"
            pw = g["power"].split(".")[0] if g["power"] not in ("[N/A]", "") else "?"
            lines.append(f"{r['node']:<9}{g['idx']:<4}{g['name']:<12}{state}{g['util']:>4}%{mem:>13}{g['temp']:>5}C{pw:>6}W   {who}")
    lines += ["", f"{BOLD}edge-yolo jobs{RESET}"]
    jobs = [(r["node"], j, r["now"]) for r in results if "jobs" in r for j in r["jobs"]]
    if not jobs:
        lines.append(f"  {DIM}(none running){RESET}")
    # Hide children of listed jobs (dataloader workers, sweep sub-steps): show the parent once and
    # its child's progress underneath.
    by_node = {}
    for node, j, now in jobs:
        pid, ppid, etime, args = j.split(None, 3)
        by_node.setdefault(node, []).append((pid, ppid, etime, args, now))
    shown = []
    for node, procs in by_node.items():
        pids = {p[0] for p in procs}
        for pid, ppid, etime, args, now in procs:
            if ppid not in pids:
                kids = [c for c in procs if c[1] == pid]
                shown.append((node, pid, etime, args, now, kids))
    for node, pid, etime, args, now, kids in shown:
        args = args.split("scripts/", 1)[-1] if "scripts/" in args else args
        lines.append(f"  {node:<9}{pid:>8}  {etime:>10}  {args[:110]}")
        pl = progress_line(node, pid, now)
        if pl:
            lines.append(f"  {'':<9}{'':>8}  {'':>10}  {GREEN}{pl}{RESET}")
        for cpid, _, cet, cargs, _ in kids:
            if "scripts/" in cargs or "analysis/" in cargs:
                cname = cargs.split("/", 1)[-1] if "/" in cargs else cargs
                cname = cname.split("scripts/", 1)[-1].split("analysis/", 1)[-1]
                cpl = progress_line(node, cpid, now)
                lines.append(f"  {'':<9}{'':>8}  {'':>10}  └ {cet:>8} {cname[:80]}")
                if cpl:
                    lines.append(f"  {'':<9}{'':>8}  {'':>10}    {GREEN}{cpl}{RESET}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nodes", nargs="+", required=True)
    ap.add_argument("--interval", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=5, help="ssh connect timeout (s)")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    with cf.ThreadPoolExecutor(max_workers=min(4, len(args.nodes))) as ex:
        while True:
            results = list(ex.map(lambda n: poll(n, args.timeout), args.nodes))
            screen = render(results, None if args.once else args.interval)
            if args.once:
                print(screen)
                return
            print("\033[2J\033[H" + screen, flush=True)
            try:
                time.sleep(args.interval)
            except KeyboardInterrupt:
                return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
