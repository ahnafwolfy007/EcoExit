"""Score W from the first weeks of captures against the full-window W and the gain (exploratory).

    py pilot_score.py PILOT_DIR CAMERAS_CSV OUT_JSON
"""
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

rng = np.random.default_rng(0)
sp = lambda a, b: float(spearmanr(a, b)[0])


def main():
    p = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{sys.argv[1]}/pilot_*.csv"))], ignore_index=True)
    p["location"] = p.location.astype(str)
    c = pd.read_csv(sys.argv[2])
    c["location"] = c.location.astype(str)
    full = p[p.weeks == "all"].set_index(["corpus", "location"]).W
    check = c.set_index(["corpus", "location"]).W
    out = dict(cameras=int(len(full)), full_vs_registered_max_abs_diff=float((full - check.loc[full.index]).abs().max()))
    for w in ("2", "4", "8", "13"):
        q = p[p.weeks.astype(str) == w].merge(c[["corpus", "location", "gain_lazy", "W"]], on=["corpus", "location"], suffixes=("", "_full"))
        g = [x.index.values for _, x in q.groupby("corpus")]
        b = np.array([sp(q.W.values[i], q.gain_lazy.values[i]) for i in (np.concatenate([rng.choice(k, len(k)) for k in g]) for _ in range(3000))])
        r = dict(cameras_with_captures=int((q.frames > 0).sum()), median_frames=float(q.frames.median()),
                 rho_with_full_W=sp(q.W, q.W_full), rho_with_gain=sp(q.W, q.gain_lazy), rho_with_gain_ci=[float(x) for x in np.quantile(b, [.025, .975])],
                 within={k: sp(x.W, x.gain_lazy) for k, x in q.groupby("corpus")},
                 same_side_0_02=float(((q.W >= .02) == (q.W_full >= .02)).mean()), same_side_0_05=float(((q.W >= .05) == (q.W_full >= .05)).mean()))
        out[f"weeks_{w}"] = r
    out["full_rho_with_gain"] = sp(c.W, c.gain_lazy)
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
