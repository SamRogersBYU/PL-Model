#!/usr/bin/env python3
"""python pl.py run        refresh everything and rebuild site/
python pl.py download   fetch the full match history (only needed once; it ships with the repo)
python pl.py ratings    print the top players"""
import sys
from plmodel import config, pipeline, store

cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
if cmd == "run":
    pipeline.run(refresh="--offline" not in sys.argv)
elif cmd == "download":
    for s in range(config.FIRST_SEASON, config.SEASON + 1):
        for lg in config.LEAGUES:
            store.update(lg, s)
elif cmd == "backtest":
    from plmodel import experiments
    experiments.main()
elif cmd == "ratings":
    v = pipeline.run(refresh=False)
else:
    print(__doc__)
