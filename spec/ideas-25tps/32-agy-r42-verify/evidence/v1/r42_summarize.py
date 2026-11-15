# usage: summarize.py <label> [<label> ...]  -- per-run metrics from runs/<label>-{client.tsv,server.log}
import sys, os, re, subprocess, statistics as st
D = os.path.expanduser("~/.kaplumba/scratch/r42-verify/runs")
AWK = os.path.expanduser("~/.kaplumba/dev/rc29-harness/analysis/cmds.awk")
for label in sys.argv[1:]:
    log = f"{D}/{label}-server.log"
    lines = open(log, errors="replace").read().split("\n")
    starts = [i + 1 for i, l in enumerate(lines) if " Started · " in l]
    dones = [i + 1 for i, l in enumerate(lines) if " Done · " in l]
    if not starts or not dones:
        print(label, "no request window"); continue
    frm, to = starts[-1], dones[-1]
    tsv = subprocess.run(["awk", "-v", f"from={frm}", "-v", f"to={to}", "-f", AWK, log],
                         capture_output=True, text=True).stdout
    rows = [r.split("\t") for r in tsv.splitlines() if r]
    dec = [r for r in rows if r[1] == "1"]
    # first decode cycle excluded (its gap spans the prefill), as in rc29 stats.sh
    cyc = dec[1:]
    walls = [float(b[17]) - float(a[17]) for a, b in zip(dec[1:], dec[2:])]
    committed = [float(r[14]) for r in cyc]
    accepted = [float(r[15]) for r in cyc]
    ver = [float(r[16]) for r in cyc]
    rd = [float(r[7]) for r in cyc]
    cyc_lines = [l for l in lines[frm - 1:to] if l.startswith("CYC ")]
    cc = [int(re.search(r"committed=(\d+)", l).group(1)) for l in cyc_lines]
    cw = [int(re.search(r"verify_rows=(\d+)", l).group(1)) for l in cyc_lines]
    client = open(f"{D}/{label}-client.tsv").readline()
    m = re.search(r"completion_tokens=(\w+)", client)
    w = re.search(r"t_send_ns=(\d+) t_end_ns=(\d+)", client)
    toks = int(m.group(1)); wall = (int(w.group(2)) - int(w.group(1))) / 1e9
    print(f"{label:14s} client_tok_s {toks / wall:6.2f} tokens {toks} wall {wall:6.1f}s | "
          f"cycles {len(cyc):4d} tau(awk committed) {st.mean(committed):.3f} acc/cyc {st.mean(accepted):.3f} "
          f"rows/cyc {st.mean(ver):.3f} | CYC-lines {len(cc)} tau {st.mean(cc):.3f} rows {st.mean(cw):.3f} | "
          f"cycle_ms median {st.median(walls):.1f} mean {st.mean(walls):.1f} | demand_MB/cyc {st.mean(rd) / 1e6:.2f}")
