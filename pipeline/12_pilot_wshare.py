#!/usr/bin/env python
"""W from the first weeks of a camera's captures (exploratory, after the registered test).

    python pipeline/12_pilot_wshare.py --out OUTPUT_DIR_WITH_ARTIFACTS --corpus lila_x --table pilot.csv

The registered W used a camera's whole window (up to 365 days). A designer has a
pilot of a few weeks. For each evaluation camera this writes W computed from the
first 2, 4, 8 and 13 weeks of its window, and from the whole window, with the
same node constants, deadline and night mask (weather year 2021) as the test.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sunsched.cli import base_parser, load_cfg, write_csv
from sunsched.eval.wakeshare import wake_share
from sunsched.experiment import always_now_demand_j, load_world, solar_year
from sunsched.sim.node import build_node_energy

WEEKS = (2, 4, 8, 13, None)


def rows_for(cfg, year=2021):
    world = load_world(cfg)
    energy = build_node_energy(cfg.node, world["outcomes"].macs, cfg.slot_seconds)
    spd = cfg.slots_per_day
    deadline = int(round(cfg.control.deadline_h * 3600 / cfg.slot_seconds))
    site = cfg.experiment.main_site
    sy = solar_year(world, site, year)
    out = []
    for loc, st in sorted(world["streams"].items()):
        n = st.n_days * spd
        night = (sy.elevation_deg[st.day_offset * spd: st.day_offset * spd + n] < 0.0)
        first = int(st.slot.min()) if len(st.slot) else 0
        for w in WEEKS:
            if w is None:
                s, lo, hi = st.slot, 0, n
            else:
                lo, hi = first, min(first + w * 7 * spd, n)
                s = st.slot[(st.slot >= lo) & (st.slot < hi)] - lo
            if len(s) == 0:
                out.append(dict(corpus=cfg.data.corpus, location=loc, weeks=w or "all", frames=0, W=0.0))
                continue
            demand = always_now_demand_j(s, night[lo:hi], hi - lo, energy)
            share = wake_share(s, deadline, energy.wake_j, demand)
            out.append(dict(corpus=cfg.data.corpus, location=loc, weeks=w or "all", frames=int(len(s)),
                            capture_slots=share["n_capture_slots"], min_wakes=share["n_stab"], W=share["wake_share"]))
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--table", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args)
    rows = rows_for(cfg)
    write_csv(args.table, rows)
    print(f"  {args.corpus}: {len(rows)} rows, {len({r['location'] for r in rows})} cameras -> {args.table}")


if __name__ == "__main__":
    main()
