"""What is true today: squads, injuries, suspensions, transfers, managers, fixtures and odds."""
import csv, datetime as dt, html, json, re, difflib
from pathlib import Path
import requests
from . import espn
from .config import PL, SEASON

ROOT = Path(__file__).resolve().parent.parent
FPL = "https://fantasy.premierleague.com/api/"
UA = {"User-Agent": "Mozilla/5.0 (pl-model; github.com/SamRogersBYU/PL-Model)"}
CHANCE = {"a": 1.0, "i": 0.0, "s": 0.0, "u": 0.0, "n": 0.0, "d": .5}


def _get(url, tries=4):
    import time
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=40)
            if r.ok:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError("could not reach " + url)


def fixtures(season=SEASON):
    months = [f"{season}{m:02d}" for m in range(8, 13)] + [f"{season+1}{m:02d}" for m in range(1, 7)]
    ev = {}
    for b in espn.many(lambda m: espn.events(PL, m), months, 6):
        for e in b:
            ev[e["id"]] = e
    return sorted(ev.values(), key=lambda e: (e["date"], e["id"]))


def return_date(news, today):
    m = re.search(r"(?:Expected back|until) (\d{1,2}) ([A-Z][a-z]{2})", news or "")
    if not m:
        return None
    mon = dt.datetime.strptime(m.group(2), "%b").month
    y = today.year + (1 if mon < today.month - 6 else -1 if mon > today.month + 6 else 0)
    try:
        return dt.date(y, mon, int(m.group(1)))
    except ValueError:
        return None


def squads(today, teams, D_names, D_recent):
    """teams: {espn id: name}. -> list of players with ESPN id, club, status and price.
    Fantasy's feed says who is at which club; ESPN's id connects a signing to his games abroad."""
    b = _get(FPL + "bootstrap-static/")
    tn = {}
    for t in b["teams"]:
        best = max(teams, key=lambda k: _team_sim(t["name"], teams[k]))
        tn[t["id"]] = best
    ro = {}
    for tid, d in zip(teams, espn.many(lambda t: espn.get(f"{espn.BASE}{PL}/teams/{t}/roster"), list(teams), 6)):
        ro[tid] = [(a["id"], a["displayName"], (a.get("dateOfBirth") or "")[:10]) for a in (d or {}).get("athletes", [])]
    every = [(i, n, dob) for r in ro.values() for i, n, dob in r]
    out, used = [], set()
    pl = [e for e in b["elements"] if e["status"] != "u" and not e.get("removed")]
    for e in pl:
        full = espn.norm(e["first_name"] + " " + e["second_name"]); web = espn.norm(re.sub(r"^.*\.", "", e["web_name"]))
        known = espn.norm(e.get("known_name") or "")
        tid = tn[e["team"]]
        dob = e.get("birth_date") or ""

        def sim(n):
            n = espn.norm(n)
            a, c = set(n.split()), set(full.split()) | set(web.split()) | set(known.split())
            return max(len(a & c) / max(1, len(a)), difflib.SequenceMatcher(None, n, full).ratio(), difflib.SequenceMatcher(None, n, known).ratio() if known else 0)
        cand = [(sim(n) + (.6 if x == dob and dob else 0) + (.25 if any(i == q[0] for q in ro[tid]) else 0), i, n) for i, n, x in every if i not in used]
        # recent appearances for this club cover anyone missing from ESPN's roster page
        cand += [(sim(D_names[i]) + .25, i, D_names[i]) for i in D_recent.get(tid, ()) if i not in used]
        best = max(cand, default=(0, None, ""))
        eid = best[1] if best[0] >= .95 else None
        if eid:
            used.add(eid)
        chance = e["chance_of_playing_next_round"]
        p = CHANCE.get(e["status"], 1.0) if chance is None else chance / 100
        out.append(dict(fpl=e["id"], id=eid, name=e["known_name"] if e.get("known_name") else e["first_name"] + " " + e["second_name"], web=e["web_name"], team=tid,
                        pos=e["element_type"], price=e["now_cost"] / 10, status=e["status"], p=p, news=e["news"], news_date=(e.get("news_added") or "")[:10],
                        back=str(return_date(e["news"], today) or ""), joined=e.get("team_join_date") or "", dob=dob,
                        minutes=e["minutes"], match=round(best[0], 2), espn_name=best[2]))
    left = [dict(name=e["web_name"], team=tn[e["team"]], news=e["news"], date=(e.get("news_added") or "")[:10]) for e in b["elements"] if e["status"] == "u"]
    return out, left, b


_ALIAS = {"man utd": "manchester united", "man city": "manchester city", "spurs": "tottenham hotspur", "nott m forest": "nottingham forest", "wolves": "wolverhampton wanderers"}


def _team_sim(a, b):
    a = _ALIAS.get(espn.norm(a), espn.norm(a)); b = espn.norm(b)
    return len(set(a.split()) & set(b.split())) + difflib.SequenceMatcher(None, a, b).ratio()


def managers(teams, season=SEASON):
    """Used only for testing the new-manager effect. Appointments from Wikipedia's 'Managerial changes' table. {team id: [(date, name)]}"""
    page = f"{season}%E2%80%93{(season + 1) % 100:02d}_Premier_League"
    r = _get(f"https://en.wikipedia.org/w/api.php?action=parse&page={page}&prop=wikitext&format=json", 5)
    return parse_managers(r["parse"]["wikitext"]["*"], teams)


def parse_managers(t, teams):
    h = re.search(r"==\s*Managerial changes\s*==", t)
    if not h:
        return {}
    t = t[h.start():t.find("\n==", h.end())]
    t = re.sub(r"<ref[^>/]*/>|<ref.*?</ref>", "", t, flags=re.S)
    for _ in range(3):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    out, team = {}, None
    for row in t.split("\n|-")[1:]:
        cells = [c.strip() for c in re.split(r"\n\||\|\|", row) if c.strip()]
        if not cells:
            continue
        txt = cells[0].split("|")[-1].strip()
        best = max(teams, key=lambda k: _team_sim(txt, teams[k]))
        if _team_sim(txt, teams[best]) >= 1.4 and "data-sort-value" not in cells[0]:
            team = best
        dates = re.findall(r"(\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d\d)", row)
        who = [c.split("|")[-1].strip() for c in cells if "data-sort-value" in c and "Pre-season" not in c]
        if dates and who and team:
            d = dt.datetime.strptime(dates[-1], "%d %B %Y").date()
            out.setdefault(team, []).append((str(d), re.sub(r"\s*\(.*?\)", "", who[-1])))
    return {k: sorted(v) for k, v in out.items()}


def opta_xg(matches, teams_fpl, b, cache):
    """Official team xG per match from the fantasy feed, keyed by ESPN match id."""
    fx = {f["id"]: f for f in _get(FPL + "fixtures/")}
    todo = {}
    for f in fx.values():
        if f["finished"]:
            for m in matches:
                if m["date"][:10] == (f["kickoff_time"] or "")[:10] and m["home"] == teams_fpl[f["team_h"]] and m["id"] not in cache:
                    todo.setdefault(f["event"], {})[f["id"]] = m["id"]
    tm = {e["id"]: e["team"] for e in b["elements"]}
    for gw, fs in todo.items():
        live = _get(f"{FPL}event/{gw}/live/")["elements"]
        acc = {fid: {"h": 0.0, "a": 0.0} for fid in fs}
        for e in live:
            games = [x["fixture"] for x in e["explain"]]
            if len(games) != 1 or games[0] not in fs:
                continue
            f = fx[games[0]]; t = tm.get(e["id"])
            s = "h" if t == f["team_h"] else "a" if t == f["team_a"] else None
            if s:
                acc[games[0]][s] += float(e["stats"]["expected_goals"])
        for fid, v in acc.items():
            if v["h"] + v["a"] > 0:
                cache[fs[fid]] = {k: round(x, 2) for k, x in v.items()}
    return cache
