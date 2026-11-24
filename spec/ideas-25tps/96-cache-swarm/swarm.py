"""spec 96 swarm scheduler: hy4 team leads (opencode) each spawning 5 subagents per wave; board refresh; watchdog."""
import os, sys, json, time, subprocess, glob, re, signal, collections
R = os.path.expanduser("~/.kaplumba/dev/r96"); B = R + "/board"; SPEC = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/96-cache-swarm"
MAX_LEADS = int(os.environ.get("MAX_LEADS", 20)); TOTAL_WAVES = int(os.environ.get("TOTAL_WAVES", 200)); SUBS = 5
WAVE_CAP = 25 * 60; MODEL = "opencode/hy4-flash-free"
THEMES = {
 "T01": "tier ADMISSION (tier_keep): which arena-evicted experts deserve the OS-cache tier vs being dropped",
 "T02": "tier EVICTION ordering (tier_victims): beyond LRU — frequency, decayed routing-weight mass, reuse distance, layer",
 "T03": "joint learned model trained in fit(): predicted next-use distance driving arena + tier decisions (extend spec 95 a32: +9.6 pts)",
 "T04": "Belady imitation: in fit(), compute optimal two-tier decisions on the TRAINING cycles and learn to imitate them",
 "T05": "temporal/sequence modelling per (layer, expert): bursts, periodicity, long-horizon (5-50 cycle) reuse",
 "T06": "cross-layer and co-occurrence signals (layers < L already routed this cycle; experts that travel together)",
 "T07": "draft/verify-row signals in stats (rows picking, routing-weight sums, row-0 pick) and arena/tier sizing interplay",
 "T08": "ensembles, regret-weighted mixing of policies, hyper-parameter search over the board's best policies",
 "T09": "VERIFIER / red team: re-score top leaderboard policies, hunt leakage and overfitting (sc1 vs sc2 vs cross gaps), simplify winners to engine-cheap forms; post VERIFIED or SUSPECT findings",
 "T10": "ENGINE FEASIBILITY (code + docs reading, no scoring needed): how to make the macOS page cache an exclusive, steerable tier without growing our footprint (F_NOCACHE arena reads, keeping/placing evicted experts via F_RDADVISE or cached pread, purge behaviour), which policy features are computable at eviction time, per-eviction cost; engine source read-only at ~/.kaplumba/dev/wt-94-learned (runtime/model/ExpertStore.cpp, SlotRecycler.*)",
}
RULES = f"""SWARM RULES (spec {SPEC}/spec.md — read it):
- OFFLINE ONLY. Never run splash, splash-chat, gpujob, kaplumba, make, or anything that loads the model (a watchdog kills them). Never edit files outside {R}. No git. No new-hardware ideas.
- Communication board: {B}/BOARD.md (read it FIRST: leaderboard, baselines, team summaries, dead ends), {B}/findings/ (every agent's results — skim titles before choosing an idea; do not repeat a dead end), {B}/requests/ (post a short .md to ask another team for something).
- Official scorer (the ONLY numbers that count): nice /usr/bin/python3 {R}/score/score2t.py <policy.py> <your-id>   (~5-60 s; --quick for a single config). Read its docstring for the Policy API. Policies may import only numpy/sklearn/math/collections/heapq/itertools/functools/random/bisect; no file access. It appends to the leaderboard itself.
- Metric: % decode lookups served without SSD, PRIMARY cross_S40_T30. Today-exclusive baseline 68.56, Belady bound 75.33. Goal: get as close to the bound as possible; T40 bound 79.8.
- Keep CPU modest (nice), each experiment < 15 min. Save everything: policies in {R}/policies/<id>-<slug>.py, findings in {B}/findings/<id>.md (idea, exact score JSON line, verdict KEEP/DEAD, next idea). Label numbers MEASURED/DERIVED/GUESS."""
def lead_prompt(team, wave):
    wid = f"{team}-w{wave:02d}"
    return f"""{RULES}

You are TEAM LEAD {wid}. Team theme: {THEMES[team]}.
1. Read {B}/BOARD.md, {B}/teams/{team}/ (your team's previous waves) and relevant {B}/findings/ and {B}/requests/.
2. Choose {SUBS} DISTINCT, concrete experiments in your theme that build on the best results and avoid dead ends.
3. Launch {SUBS} subagents IN PARALLEL with your task tool (one message, {SUBS} task calls). Give each: the SWARM RULES above verbatim, its id {wid}-s1..s{SUBS}, ONE experiment, and the instruction to write its policy, run the official scorer, and write {B}/findings/<its id>.md before finishing.
4. When all return, write {B}/teams/{team}/wave{wave:02d}.md: best score this wave (from the leaderboard), what was learned, dead ends, next ideas. Then stop."""
def unused_gb():
    m = re.search(r"([\d.]+)([KMGT]) unused", subprocess.run(["top", "-l", "1", "-n", "0"], capture_output=True, text=True).stdout)
    return float(m.group(1)) * {"K": 1e-6, "M": 1e-3, "G": 1, "T": 1e3}[m.group(2)] if m else 99
def refresh_board(state):
    recs = [json.loads(l) for l in open(B + "/leaderboard.jsonl") if l.strip()] if os.path.exists(B + "/leaderboard.jsonl") else []
    best = {}
    for r in recs:
        if r.get("quick"): continue
        if r["sha"] not in best or r["primary"] > best[r["sha"]]["primary"]: best[r["sha"]] = r
    top = sorted(best.values(), key=lambda r: -r["primary"])[:25]
    bl = json.load(open(R + "/score/baselines.json"))
    L = [f"# SWARM BOARD (auto, {time.strftime('%H:%M:%S')}) — waves done {state['done']}/{TOTAL_WAVES}, running {len(state['run'])}, findings {len(glob.glob(B+'/findings/*.md'))}, scored policies {len(best)}",
         "", f"Baselines cross: today-exclusive T20/T30/T40 = {bl['today']['cross_S40_T20']}/{bl['today']['cross_S40_T30']}/{bl['today']['cross_S40_T40']}; Belady bound = {bl['bound']['cross_S40_T20']}/{bl['bound']['cross_S40_T30']}/{bl['bound']['cross_S40_T40']}",
         "", "## Leaderboard (best full run per policy, PRIMARY cross_S40_T30)", "| # | primary | gain | sc1_T30 | sc2_T30 | cross_T40 | author | policy |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(top, 1):
        a = r["all"]; L.append(f"| {i} | {r['primary']} | {r['gain']:+} | {a.get('sc1_S40_T30')} | {a.get('sc2_S40_T30')} | {a.get('cross_S40_T40')} | {r['author']} | {r['policy']} |")
    L += ["", "## Latest team summaries"]
    for f in sorted(glob.glob(B + "/teams/*/wave*.md"), key=os.path.getmtime)[-20:]:
        txt = open(f, errors="ignore").read().strip().splitlines(); L.append(f"- {os.path.relpath(f, B)}: " + " ".join(txt[:4])[:400])
    dead = [r for r in best.values() if r["gain"] <= 0]
    L += ["", f"## Dead ends: {len(dead)} scored policies with gain ≤ 0 (see findings/ for why)"]
    for r in sorted(dead, key=lambda r: r["gain"])[:15]: L.append(f"- {r['gain']:+} {os.path.basename(r['policy'])}")
    open(B + "/BOARD.md.tmp", "w").write("\n".join(L) + "\n"); os.replace(B + "/BOARD.md.tmp", B + "/BOARD.md")
def descendants(pids):
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True, text=True).stdout.split("\n")
    kids = collections.defaultdict(list); comm = {}
    for l in out:
        p = l.split(None, 2)
        if len(p) == 3: kids[int(p[1])].append(int(p[0])); comm[int(p[0])] = p[2]
    seen, st = set(), list(pids)
    while st:
        p = st.pop()
        for c in kids[p]:
            if c not in seen: seen.add(c); st.append(c)
    return {p: comm.get(p, "") for p in seen}
def watchdog(state):
    for p, c in descendants([x["p"].pid for x in state["run"]]).items():
        if re.search(r"(^|/)(splash|splash-chat|kaplumba|gpujob|gpurunner|make)$", c) or "gpujob" in c:
            try: os.kill(p, signal.SIGKILL); open(R + "/logs/watchdog.log", "a").write(f"{time.ctime()} killed {p} {c}\n")
            except OSError: pass
def main():
    os.makedirs(R + "/logs", exist_ok=True)
    for t in THEMES: os.makedirs(f"{B}/teams/{t}", exist_ok=True)
    state = {"done": 0, "launched": 0, "run": [], "fails": 0}; wave_of = collections.Counter(); order = list(THEMES); i = 0
    last_board = 0; backoff = 0
    while state["done"] < TOTAL_WAVES:
        now = time.time()
        for x in list(state["run"]):
            if x["p"].poll() is not None or now - x["t0"] > WAVE_CAP:
                if x["p"].poll() is None: os.killpg(x["p"].pid, signal.SIGKILL)
                state["run"].remove(x); state["done"] += 1
                nf = len(glob.glob(f"{B}/findings/{x['id']}-s*.md")); dur = now - x["t0"]
                open(R + "/logs/waves.log", "a").write(f"{time.ctime()} {x['id']} {dur/60:.1f} min findings {nf}\n")
                if nf == 0 and dur < 180: backoff = min(600, max(60, backoff * 2)); state["fails"] += 1
                elif nf: backoff = 0
        watchdog(state)
        if now - last_board > 60: refresh_board(state); last_board = now
        can = len(state["run"]) < MAX_LEADS and state["launched"] < TOTAL_WAVES and now >= state.get("next_ok", 0)
        if can and os.path.exists(R + "/PAUSE"): can = False
        if can and unused_gb() < 3.0: can = False; open(R + "/logs/waves.log", "a").write(f"{time.ctime()} memory gate: waiting\n")
        if can:
            team = order[i % len(order)]; i += 1; wave_of[team] += 1; w = wave_of[team]; wid = f"{team}-w{w:02d}"
            log = open(f"{R}/logs/{wid}.log", "w")
            p = subprocess.Popen(["opencode", "run", "-m", MODEL, "--auto", "--title", f"r96-{wid}", lead_prompt(team, w)],
                                 cwd=R, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state["run"].append({"p": p, "id": wid, "t0": now}); state["launched"] += 1
            state["next_ok"] = now + max(backoff, 8)          # stagger launches
        time.sleep(5)
    refresh_board(state); print("SWARM DONE", state["done"], "waves", len(glob.glob(B + "/findings/*.md")), "findings")
if __name__ == "__main__": main()
