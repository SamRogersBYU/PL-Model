"""ESPN public API: fixtures, lineups, substitutions and every shot with its location."""
import json, re, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/"
_S = requests.Session()
_S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))
_S.headers["User-Agent"] = "Mozilla/5.0"


def get(url, tries=4):
    for k in range(tries):
        try:
            r = _S.get(url, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.5 * (k + 1))
    return None


def events(league, dates):
    """dates: YYYYMMDD-YYYYMMDD or YYYYMM. One light record per fixture."""
    d = get(f"{BASE}{league}/scoreboard?dates={dates}&limit=500") or {}
    out = []
    for e in d.get("events", []):
        c = e["competitions"][0]
        t = {x["homeAway"]: x for x in c["competitors"]}
        if "home" not in t or "away" not in t:
            continue
        o = next((o for o in c.get("odds") or [] if o), None)
        out.append(dict(
            id=e["id"], lg=league, date=e["date"], state=e["status"]["type"]["state"],
            status=e["status"]["type"]["name"], detail=e["status"]["type"].get("shortDetail", ""),
            home=t["home"]["team"]["id"], away=t["away"]["team"]["id"],
            ab=t["home"]["team"].get("abbreviation"), short=t["home"]["team"].get("shortDisplayName"), color=t["home"]["team"].get("color"),
            hn=t["home"]["team"]["displayName"], an=t["away"]["team"]["displayName"],
            hs=_int(t["home"].get("score")), as_=_int(t["away"].get("score")),
            neutral=bool(c.get("neutralSite")), odds=_odds(o)))
    return out


def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _ml(x):
    x = str(x).replace("+", "")
    if x.upper() == "EVEN":
        return 100.0
    try:
        return float(x)
    except ValueError:
        return None


def _odds(o):
    """American 1X2 prices, whichever of ESPN's two layouts is used."""
    if not o:
        return None
    m = o.get("moneyline") or {}
    def side(k):
        for w in ("close", "open"):
            v = ((m.get(k) or {}).get(w) or {}).get("odds")
            if v not in (None, "", "OFF"):
                return _ml(v)
        if k == "draw":
            return _ml((o.get("drawOdds") or {}).get("moneyLine"))
        return _ml((o.get(k + "TeamOdds") or {}).get("moneyLine"))
    r = [side("home"), side("draw"), side("away")]
    return None if any(v is None or v == 0 for v in r) else r


def summary(league, eid):
    return get(f"{BASE}{league}/summary?event={eid}")


def many(fn, items, workers=10):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def norm(s):
    s = s.translate(str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ß": "ss", "æ": "ae", "Æ": "AE", "ı": "i", "ð": "d", "þ": "th"}))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]+", " ", s).strip()
