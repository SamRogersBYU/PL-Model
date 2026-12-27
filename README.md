# PL Model

Player-based Premier League predictions: match odds, an expected final table, a transfer simulator, a matchup lab and player ratings.

**Site:** https://samrogersbyu.github.io/PL-Model/

## Setup (once)

1. **Settings → Pages → Source: GitHub Actions.**
2. **Actions → pl-model → Run workflow.**
3. GitHub's own timer is unreliable. On cron-job.org, clone the NBA-Model job and change the URL to
   `https://api.github.com/repos/SamRogersBYU/PL-Model/actions/workflows/pl-model.yml/dispatches`
   (POST, body `{"ref":"main"}`, every 15 minutes). The token needs Actions read/write on this repo.

## Run it yourself

```bash
pip install -r requirements.txt
python pl.py run          # refresh data, rebuild site/index.html
python pl.py backtest     # weekly refits over three seasons, about 10 minutes
```

## How it works

1. **Data.** Line-ups, substitutions and every shot with its location for 15,700+ matches since 2022-23: eight leagues, three European cups and the League Cup.
2. **Expected goals.** A shot model built from location, body part and type of chance. Premier League totals are scaled to the official Opta figures in the fantasy feed.
3. **Player ratings.** Each match is cut into stretches with the same 22 players. A ridge Poisson regression gives every player an attack and a defense rating, starting from what his own expected goals, assists, minutes and league suggest. Keepers also get a shot-stopping rating.
4. **Transfers.** Players keep one identity across leagues. European ties and past transfers measure how strong each league is, so a signing arrives with an adjusted rating.
5. **Line-ups.** Expected minutes come from recent matches, then injuries, suspensions and return dates. Missing minutes go to team-mates in the same position first. Confirmed line-ups replace projections about an hour before kick-off.
6. **Matches.** The ratings on the pitch give each side's expected goals. A Dixon-Coles adjusted Poisson turns those into scores and win, draw and loss chances.
7. **Season.** 20,000 simulations of the matches left, from the real table. Each also shifts every club's true strength at random, sized so past seasons' final points landed inside the ranges about as often as they should.

## How good is it?

See `reports/backtest.txt`. Over 919 matches, log loss is 1.000 with no team news and 0.992 with the starting XI known; the closing market scores 0.996. That gap is inside the margin of error, so call it level with the market, not better. Settings were tuned partly on these seasons, which flatters the model a little.

Rest days, club-specific home edge, new managers and a promoted-team penalty were all tested and left out: none improved predictions on unseen seasons.

Settings live in `plmodel/config.py`. Sources: ESPN, Fantasy Premier League, football-data.co.uk. For research, not betting advice.
