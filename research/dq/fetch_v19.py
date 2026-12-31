"""DQ-v19 data (amendment Q): the fetch_v16 extraction restricted to UEFA Euro 2024: every open-play foot shot at x >= 60, ground pass and carry (>= 1 m) ANYWHERE on the pitch in the 360 competitions (+ Copa America 2024 for shots), with the full 360 situation
(the opposing keeper is NOT required) and the realised xG of the next 10 s for and against. Streams gzip in memory; writes the reduced table v19_dec.pkl (deleted after the fit)."""
import json, os, sys, gzip, time, urllib.request, numpy as np, pandas as pd
D = os.path.dirname(os.path.abspath(__file__)); BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"; xfer = 0; H = 10.0
def get(path, tries=6):
    global xfer
    for att in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"Accept-Encoding": "gzip"}), timeout=60); b = r.read(); xfer += len(b)
            return json.loads(gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b)
        except urllib.error.HTTPError as ex:
            if ex.code == 404: return None
            time.sleep(2 ** att)
        except Exception as ex: print("retry", att, path, ex, flush=True); time.sleep(2 ** att)
    raise RuntimeError(path)
def secs(e): h, m, s = e["timestamp"].split(":"); return e["period"] * 10000 + int(h) * 3600 + int(m) * 60 + float(s)
comps = [c for c in get("competitions.json") if c["competition_gender"] == "male" and int(c["season_name"][:4]) >= 2015 and (c.get("match_available_360") and c["competition_name"] == "UEFA Euro" and c["season_name"] == "2024")]
jobs = [(f"{c['competition_name']} {c['season_name']}", bool(c.get('match_available_360')), m) for c in comps for m in get(f"matches/{c['competition_id']}/{c['season_id']}.json")]
print(len(comps), "competitions,", len(jobs), "matches", flush=True)
f32 = lambda L: np.array(L, dtype=np.float32).reshape(-1, 2)
dec = []
for k, (comp, has360, m) in enumerate(jobs):
    mid = m["match_id"]; ev = get(f"events/{mid}.json")
    if ev is None: continue
    r = get(f"three-sixty/{mid}.json") if has360 else None; ff = {f["event_uuid"]: f for f in r} if r else {}
    shots = [(secs(e), e["team"]["id"], e["shot"]["statsbomb_xg"], e["possession"]) for e in ev if e["type"]["name"] == "Shot" and e["shot"]["type"]["name"] == "Open Play"]; n = len(ev)
    for i, e in enumerate(ev):
        t = e["type"]["name"]; loc = e.get("location")
        if loc is None or t not in ("Shot", "Pass", "Carry"): continue
        a = np.array(loc[:2], float); t0 = secs(e); tm = e["team"]["id"]; row = None
        if t == "Shot":
            if loc[0] < 60 or e["shot"]["type"]["name"] != "Open Play" or e["shot"]["body_part"]["name"] == "Head": continue
            fr = e["shot"].get("freeze_frame", []); O = [q["location"][:2] for q in fr if not q["teammate"]]; Tm = [q["location"][:2] for q in fr if q["teammate"]]; gks = [q["location"][:2] for q in fr if not q["teammate"] and q.get("position", {}).get("name") == "Goalkeeper"]
            if O: row = dict(kind="shot", tx=np.nan, ty=np.nan, sb_xg=e["shot"]["statsbomb_xg"], goal=int(e["shot"]["outcome"]["name"] == "Goal"), opps=f32(O), mates=f32(Tm), gk=np.array(gks[0], np.float32) if gks else None)
        elif has360 and e["id"] in ff:
            fr = ff[e["id"]]["freeze_frame"]; O = [q["location"][:2] for q in fr if not q["teammate"]]; Tm = [q["location"][:2] for q in fr if q["teammate"] and not q.get("actor")]; kp_ = [q["location"][:2] for q in fr if not q["teammate"] and q.get("keeper")]
            if not O: continue
            if t == "Pass":
                ps = e["pass"]
                if "type" in ps or ps.get("height", {}).get("name") != "Ground Pass" or ps.get("cross") or ps.get("technique", {}).get("name") == "Through Ball" or ps.get("body_part", {}).get("name") == "Head" or "end_location" not in ps: continue
                row = dict(kind="pass", tx=ps["end_location"][0], ty=ps["end_location"][1], completed=int("outcome" not in ps), opps=f32(O), mates=f32(Tm), gk=np.array(kp_[0], np.float32) if kp_ else None)
            elif "end_location" in e["carry"] and float(np.hypot(*(np.array(e["carry"]["end_location"][:2]) - a))) >= 1.0:
                nxt = None
                for j in range(i + 1, min(i + 6, n)):
                    q = ev[j]
                    if q.get("player", {}).get("id") != e["player"]["id"] or q["type"]["name"] in ("Ball Receipt*", "Pressure", "Carry"): continue
                    nxt = q; break
                fail = int(nxt is not None and secs(nxt) - t0 < 6 and (nxt["type"]["name"] in ("Dispossessed", "Miscontrol") or (nxt["type"]["name"] == "Dribble" and nxt["dribble"].get("outcome", {}).get("name") == "Incomplete")))
                row = dict(kind="carry", tx=e["carry"]["end_location"][0], ty=e["carry"]["end_location"][1], fail=fail, opps=f32(O), mates=f32(Tm), gk=np.array(kp_[0], np.float32) if kp_ else None)
        if row is None: continue
        own10 = sum(x for tt, ti, x, pp in shots if ti == tm and t0 < tt <= t0 + H); opp10 = sum(x for tt, ti, x, pp in shots if ti != tm and t0 < tt <= t0 + H); chain10 = sum(x for tt, ti, x, pp in shots if ti == tm and pp == e["possession"] and t0 < tt <= t0 + H)
        dec.append(dict(row, comp=comp, match=mid, period=e["period"], minute=e["minute"], second=e["second"], team=e["team"]["name"], index=e["index"], ax=float(a[0]), ay=float(a[1]), own10=own10, opp10=opp10, chain10=chain10))
    if k % 50 == 0: print(k, comp, f"{xfer/1e6:.0f} MB, decisions {len(dec)}", flush=True)
Dd = pd.DataFrame(dec); Dd["test"] = Dd.comp.str.contains("Euro 2024|Bundesliga 2023/2024|Major League Soccer 2023|Copa America 2024"); Dd.to_pickle(f"{D}/v19_dec.pkl")
print(f"DONE matches {len(jobs)}, transferred {xfer/1e6:.0f} MB; decisions {len(Dd)}: {dict(Dd.kind.value_counts())}; test {int(Dd.test.sum())}; with keeper visible {Dd.gk.notna().mean()*100:.0f}%")
