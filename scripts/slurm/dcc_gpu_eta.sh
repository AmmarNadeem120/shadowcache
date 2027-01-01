#!/usr/bin/env bash
# Inspect DCC (scavenger-gpu / scavenger-h200) or CSL (compsci-gpu Blackwell)
# GPU availability, queue position, Slurm --start ETAs, and earliest running-job
# release times, then automatically commit & push results/preflight/gpu_eta_<host>.txt.
#
# Usage:
#   bash scripts/slurm/dcc_gpu_eta.sh            # print + commit & push snapshot
#   bash scripts/slurm/dcc_gpu_eta.sh --no-push  # print only
set -euo pipefail

PUSH=1
if [ "${1:-}" = "--no-push" ]; then
  PUSH=0
fi

run_report() {
  python3 - <<'PY'
import os
import re
import socket
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

USER = os.environ.get("USER", "")
HOST = socket.gethostname().split(".")[0]
CLUSTER = "DCC" if os.path.isdir(f"/work/{USER}") else "CSL"
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def sh(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return p.stdout.strip()

print(f"=== {CLUSTER} GPU Queue & ETA Report ({NOW}) | host={HOST} | user={USER} ===")

# 1. Your jobs + Slurm --start ETA + Priority
print("\n--- 1. Your Jobs & Slurm Estimated Start Times ---")
my_start = sh(["squeue", "-u", USER, "--start", "-h", "-o", "%i|%P|%j|%T|%Q|%S|%l|%b|%R"])
my_jobs = []
if not my_start:
    print("  (No active or pending jobs for this user.)")
else:
    print(f"  {'JOBID':>10} {'PARTITION':<15} {'NAME':<18} {'STATE':<8} {'PRIO':>8} {'EST_START':<20} {'LIMIT':<10} {'GRES':<28} REASON")
    for line in my_start.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        jid, part, name, state, prio, est, lim, gres, reason = parts[:9]
        my_jobs.append((jid, part, name, state, int(prio) if prio.isdigit() else 0, est, lim, gres, reason))
        print(f"  {jid:>10} {part:<15} {name:<18} {state:<8} {prio:>8} {est:<20} {lim:<10} {gres:<28} {reason}")

# 2. Queue position ahead of each pending job on the same partition/GRES
if my_jobs:
    print("\n--- 2. Pending Queue Position Ahead of You ---")
    all_pd = sh(["squeue", "-t", "PD", "-h", "-o", "%i|%u|%P|%Q|%l|%b|%R"])
    pd_rows = []
    for line in all_pd.splitlines():
        parts = line.split("|")
        if len(parts) < 7:
            continue
        jid, u, part, prio, lim, gres, reason = parts[:7]
        pd_rows.append((jid, u, part, int(prio) if prio.isdigit() else 0, lim, gres, reason))
    for jid, part, name, state, prio, est, lim, gres, reason in my_jobs:
        if state != "PENDING":
            continue
        gkey = re.sub(r":\d+$", "", gres)
        ahead_all = [r for r in pd_rows if r[2] == part and r[0] != jid and r[3] > prio]
        ahead_same_gres = [r for r in ahead_all if gkey and gkey in r[5]]
        same_gres_total = [r for r in pd_rows if r[2] == part and gkey and gkey in r[5]]
        print(f"  Job {jid} ({name}, {part}, {gres}, prio={prio}): "
              f"{len(ahead_same_gres)} higher-prio pending ahead on {gkey} "
              f"({len(same_gres_total)} total pending on {gkey}; {len(ahead_all)} ahead in {part})")

# 3. Live per-node GPU availability
if CLUSTER == "DCC":
    part_keys = ("scavenger-gpu", "scavenger-h200")
    gpu_pat = r"^(6000_ada|6000_ada_generation|a6000|h200|h100|b200|a100|5000_ada)$"
    hdr_label = "6000_ada / 6000_ada_generation / a6000 / h200"
else:
    part_keys = ("compsci-gpu",)
    gpu_pat = r"^(rtx_pro_6000)$"
    hdr_label = "rtx_pro_6000 Blackwell"

print(f"\n--- 3. Live Node GPU Availability ({hdr_label}) ---")
node_dump = sh(["scontrol", "show", "node", "-o"])
interesting_nodes = {}
gpu_re = re.compile(gpu_pat, re.I)

def parse_gres_counts(s):
    res = {}
    for m in re.finditer(r"gpu:([A-Za-z0-9_]+)[=:](\d+)", s):
        res[m.group(1)] = res.get(m.group(1), 0) + int(m.group(2))
    return res

print(f"  {'NODE':<25} {'PARTITIONS':<28} {'STATE':<12} {'GPU_TYPE':<22} {'FREE/TOT':>9} {'FREE_MEM_GB':>11}")
for line in node_dump.splitlines():
    kv = dict(re.findall(r"(\S+?)=(\S*)", line))
    parts = kv.get("Partitions", "")
    if not any(pk in parts for pk in part_keys):
        continue
    tot_map = parse_gres_counts(kv.get("CfgTRES", "")) or parse_gres_counts(kv.get("Gres", ""))
    alloc_map = parse_gres_counts(kv.get("AllocTRES", ""))
    node = kv.get("NodeName", "?")
    state = kv.get("State", "?")
    mem_tot = int(kv.get("RealMemory", "0") or 0)
    mem_alloc = int(kv.get("AllocMem", "0") or 0)
    free_mem_gb = max(0, mem_tot - mem_alloc) / 1024.0
    rel_parts = ",".join(p for p in parts.split(",") if any(pk in p for pk in part_keys))
    for gtype, tot in tot_map.items():
        if not gpu_re.match(gtype):
            continue
        used = alloc_map.get(gtype, 0)
        free = max(0, tot - used)
        interesting_nodes[node] = (gtype, tot, used, free, state)
        marker = "  <-- READY" if (free >= 2 and "DOWN" not in state and "DRAIN" not in state) else ""
        print(f"  {node:<25} {rel_parts:<28} {state:<12} {gtype:<22} {free:>4}/{tot:<4} {free_mem_gb:>10.0f}G{marker}")

# 4. Running jobs occupying those exact nodes, sorted by soonest finish time
print("\n--- 4. Running Jobs Holding Target GPUs (Sorted by Soonest Release) ---")
if not interesting_nodes:
    print("  (No matching GPU nodes found via scontrol.)")
else:
    nodelist = ",".join(sorted(interesting_nodes.keys()))
    run_out = sh(["squeue", "-t", "R", "-w", nodelist, "-h", "-o", "%L|%e|%N|%P|%i|%u|%b|%j"])
    def parse_time_left_sec(s):
        if not s or s in ("INVALID", "UNLIMITED", "NOT_SET"):
            return 10**12
        days = 0
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
        toks = [int(x) for x in s.split(":")]
        if len(toks) == 3:
            return days * 86400 + toks[0] * 3600 + toks[1] * 60 + toks[2]
        if len(toks) == 2:
            return days * 86400 + toks[0] * 60 + toks[1]
        return 10**12

    rows = []
    by_node = defaultdict(list)
    for line in run_out.splitlines():
        parts = line.split("|")
        if len(parts) < 8:
            continue
        tleft, endt, node, part, jid, u, gres, jname = parts[:8]
        m = re.search(r"gpu(?::[^:,]+)*:(\d+)", gres)
        ngpu = int(m.group(1)) if m else 0
        if ngpu == 0:
            continue
        sec = parse_time_left_sec(tleft)
        rows.append((sec, tleft, endt, node, part, jid, u, ngpu, gres, jname))
        by_node[node].append((sec, endt, ngpu, part))

    rows.sort(key=lambda r: r[0])
    print(f"  {'TIME_LEFT':<13} {'END_TIME':<20} {'NODE':<24} {'PARTITION':<15} {'GPUS':>4} {'USER':<12} {'JOBID':>10} NAME")
    for sec, tleft, endt, node, part, jid, u, ngpu, gres, jname in rows[:30]:
        print(f"  {tleft:<13} {endt:<20} {node:<24} {part:<15} {ngpu:>4} {u:<12} {jid:>10} {jname[:20]}")

    # 5. Earliest windows based on running job time limits
    print("\n--- 5. Earliest GPU Availability Windows (Upper Bound from Time Limits) ---")
    if CLUSTER == "DCC":
        targets = [("6000_ada", 4, 1), ("6000_ada_generation", 4, 1), ("h200", 2, 1), ("h200", 4, 1), ("a6000", 4, 1)]
    else:
        targets = [("rtx_pro_6000", 2, 1), ("rtx_pro_6000", 4, 1), ("rtx_pro_6000", 4, 2)]
    for gtype_want, need_per_node, need_nodes in targets:
        node_ready = []
        for node, (gt, tot, used, free, state) in interesting_nodes.items():
            if gt.lower() != gtype_want or tot < need_per_node or "DOWN" in state or "DRAIN" in state:
                continue
            if free >= need_per_node:
                node_ready.append((0, "NOW", node, free, tot))
                continue
            acc = free
            for sec, endt, ngpu, _ in sorted(by_node.get(node, []), key=lambda x: x[0]):
                acc += ngpu
                if acc >= need_per_node:
                    node_ready.append((sec, endt, node, acc, tot))
                    break
        if len(node_ready) < need_nodes:
            continue
        node_ready.sort(key=lambda x: x[0])
        chosen = node_ready[:need_nodes]
        sec, endt = chosen[-1][0], chosen[-1][1]
        nnames = ",".join(c[2] for c in chosen)
        label = f"{gtype_want} ({need_nodes}x{need_per_node})"
        if sec == 0:
            print(f"  {label:<30}: NOW on {nnames}")
        else:
            hrs = sec / 3600.0
            print(f"  {label:<30}: <= {hrs:5.1f}h (by {endt}) on {nnames}")
PY
}

if [ "$PUSH" -eq 1 ]; then
  mkdir -p results/preflight
  HOST_SHORT="$(hostname -s 2>/dev/null || hostname)"
  OUT_FILE="results/preflight/gpu_eta_${HOST_SHORT}.txt"
  run_report 2>&1 | tee "$OUT_FILE"
  bash scripts/slurm/git_sync_results.sh "GPU ETA snapshot ($HOST_SHORT)" "$OUT_FILE"
else
  run_report
fi
