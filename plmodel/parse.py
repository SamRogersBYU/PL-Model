"""Turn an ESPN match summary into a compact record: who was on the pitch when, and every shot."""
import re

SHOT = re.compile(r"attempt|goal|penalty|hits the bar|post", re.I)
BODY = [("header", "h"), ("left footed", "l"), ("right footed", "r")]


def _minute(clock):
    nums = [int(n) for n in re.findall(r"\d+", clock.get("displayValue") or "")]
    v = (clock.get("value") or 0) / 60
    if len(nums) >= 2:
        return nums[0] + nums[1], nums[0]
    return v, v


def parse(d, ev):
    """-> dict or None when there is no usable lineup."""
    ros = {r["homeAway"]: r for r in d.get("rosters", [])}
    if set(ros) != {"home", "away"} or any(not r.get("roster") for r in ros.values()):
        return None
    names, line, ids = {}, {}, {}
    team_side = {}
    for s in ("home", "away"):
        team_side[ros[s]["team"]["displayName"]] = s
        line[s] = {}
        for p in ros[s]["roster"]:
            a = p["athlete"]
            pid = a["id"]
            names[pid] = [a["displayName"], (p.get("position") or {}).get("abbreviation", "")]
            ids[(s, a["displayName"])] = pid
            if p.get("starter"):
                line[s][pid] = [0.0, None]
        if len(line[s]) != 11:
            return None
    # timeline: both halves with their real stoppage time
    com = [c for c in d.get("commentary", []) if c.get("play")]
    ke = d.get("keyEvents", [])
    if len(com) < 15:
        return None
    L1, L2 = 45.0, 45.0
    for x in [c["play"] for c in com] + ke:
        per = (x.get("period") or {}).get("number", 1)
        m, _ = _minute(x.get("clock") or {})
        if per == 1:
            L1 = max(L1, min(m, 60))
        elif per == 2:
            L2 = max(L2, min(m - 45, 65))
    L1, L2 = L1 + .5, L2 + .5

    def T(x):
        per = (x.get("period") or {}).get("number", 1)
        m, base = _minute(x.get("clock") or {})
        if per == 1:
            return round(min(m, L1), 2)
        if per == 2:
            return round(L1 + min(max(m - 45, 0), L2), 2)
        return None                       # extra time and shoot-outs are ignored

    end = round(L1 + L2, 2)
    reds = []
    for k in ke:
        typ = (k.get("type") or {}).get("text", "")
        t = T(k)
        if t is None:
            continue
        side = team_side.get((k.get("team") or {}).get("displayName"))
        parts = [p["athlete"].get("id") for p in k.get("participants", []) if p.get("athlete")]
        if typ == "Substitution" and side and len(parts) >= 2:
            a, b = parts[0], parts[1]     # a on, b off
            if b not in line[side] and a in line[side]:
                a, b = b, a
            if b in line[side] and line[side][b][1] is None:
                line[side][b][1] = t
                line[side][a] = [t, None]
        elif "Red Card" in typ and side and parts:
            p = parts[0]
            if p in line[side] and line[side][p][1] is None:
                line[side][p][1] = t
                reds.append([t, side[0], p])
    shots, seen = [], set()
    for c in com:
        p = c["play"]
        typ = p["type"]["text"]
        txt = p.get("text") or c.get("text") or ""
        low = txt.lower()
        if p.get("id") in seen or T(p) is None:
            continue
        own = "own goal" in low
        is_shot = low.startswith("attempt") or low.startswith("goal!") or low.startswith("penalty missed") \
            or low.startswith("penalty saved") or "hits the bar" in low or "hits the left post" in low or "hits the right post" in low
        if not (is_shot or own) or typ.startswith("VAR") or "conceded" in low[:30]:
            continue
        seen.add(p.get("id"))
        m = re.search(r"([^.!0-9,]+?) \(([^()]+)\)", re.sub(r"^goal!.*?\d+, .*? \d+\. ", "", txt, flags=re.I)) if not own else None
        who = [q["athlete"].get("displayName") for q in p.get("participants", []) if q.get("athlete")]
        side = team_side.get((p.get("team") or {}).get("displayName"))
        if side is None:
            continue
        if own:
            shots.append([T(p), side[0], None, None, None, None, "o", "own", "G", ""])
            continue
        shooter = ids.get((side, who[0])) if who else None
        if shooter is None and m:
            shooter = ids.get((side, m.group(1).strip()))
        ast = None
        ma = re.search(r"Assisted by (.+?)(?: with a| following|\.|$)", txt)
        if ma:
            ast = ids.get((side, ma.group(1).strip()))
        body = next((b for k, b in BODY if k in low), "r")
        sit = "pen" if ("penalty" in low and "converts" in low) or low.startswith("penalty") else \
              "fk" if ("free kick" in low or typ == "Free Kick") and not ma else \
              "tb" if "through ball" in low else "fb" if "fast break" in low else \
              "cor" if "following a corner" in low else "set" if "set piece" in low else \
              "cr" if "with a cross" in low else "hd" if "headed pass" in low else "op"
        out = "G" if low.startswith("goal!") else "S" if "saved" in low[:18] else "B" if "blocked" in low[:18] else \
              "P" if ("hits the" in low) else "M"
        mp = re.search(r"(bottom left|bottom right|top left|top right|top centre|high centre|centre of the goal|bottom centre)", low)
        x, y = p.get("fieldPositionX"), p.get("fieldPositionY")
        shots.append([T(p), side[0], shooter, ast, x, y, body, sit, out, mp.group(1) if mp else ""])
    lu = {}
    for s in ("home", "away"):
        lu[s[0]] = [[p, a, end if b is None else b, i < 11] for i, (p, (a, b)) in enumerate(line[s].items())]
    st = {}
    for t in d.get("boxscore", {}).get("teams", []):
        st[t["homeAway"][0]] = {x["name"]: x["displayValue"] for x in t.get("statistics", [])
                                if x["name"] in ("possessionPct", "totalShots", "wonCorners", "totalPasses")}
    return dict(id=ev["id"], lg=ev["lg"], date=ev["date"], home=ev["home"], away=ev["away"], hn=ev["hn"], an=ev["an"],
                hs=ev["hs"], as_=ev["as_"], neutral=ev["neutral"], end=end, ht=L1, lu=lu, shots=shots, reds=reds, stats=st,
                names=names)
