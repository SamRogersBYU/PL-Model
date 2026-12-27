"""Matches live in data/matches/<league>-<season>.jsonl.gz, one compact JSON per line."""
import gzip, json, datetime as dt
from pathlib import Path
from . import espn, parse, config

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data" / "matches"


def season_of(date):
    y, m = int(date[:4]), int(date[5:7])
    return y if m >= 7 else y - 1


def path(lg, season):
    return DIR / f"{lg}-{season}.jsonl.gz"


def load(lg, season):
    p = path(lg, season)
    if not p.exists():
        return []
    with gzip.open(p, "rt", encoding="utf8") as f:
        return [json.loads(l) for l in f]


def save(lg, season, recs):
    DIR.mkdir(parents=True, exist_ok=True)
    recs = sorted(recs, key=lambda r: (r["date"], r["id"]))
    raw = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in recs).encode()
    path(lg, season).write_bytes(gzip.compress(raw, 9, mtime=0))


def update(lg, season, today=None, workers=10, log=print):
    """Download any finished match we do not have yet."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    have = load(lg, season)
    ids = {r["id"] for r in have}
    start = dt.date(season, 7, 1)
    if have and season == season_of(str(today)):
        start = max(start, dt.date.fromisoformat(max(r["date"] for r in have)[:10]) - dt.timedelta(days=21))
    stop = min(dt.date(season + 1, 6, 30), today)
    rng, d = [], start.replace(day=1)          # ESPN only accepts whole months or single days
    while d <= stop:
        rng.append(f"{d:%Y%m}")
        d = (d + dt.timedelta(days=32)).replace(day=1)
    evs = {}
    for batch in espn.many(lambda r: espn.events(lg, r), rng, 6):
        for e in batch:
            if e["state"] == "post" and e["status"] in ("STATUS_FULL_TIME", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
                evs[e["id"]] = e
    todo = [e for i, e in evs.items() if i not in ids]

    def one(e):
        s = espn.summary(lg, e["id"])
        try:
            return parse.parse(s, e) if s else None
        except Exception as x:
            return None
    got = [r for r in espn.many(one, todo, workers) if r]
    if got:
        save(lg, season, have + got)
    log(f"{lg} {season}: had {len(have)}, new {len(todo)}, parsed {len(got)}", flush=True)
    return len(got)


def all_matches(leagues=None, seasons=None):
    out = []
    for p in sorted(DIR.glob("*.jsonl.gz")):
        lg, s = p.name[:-9].rsplit("-", 1)
        if (leagues is None or lg in leagues) and (seasons is None or int(s) in seasons):
            for r in load(lg, int(s)):
                r["season"] = int(s)
                out.append(r)
    out.sort(key=lambda r: (r["date"], r["id"]))
    return out
