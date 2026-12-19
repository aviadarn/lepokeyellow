"""Compare PokeDreamer-schema sets chunk by chunk (per 10 k steps, as the card does).

  .venv/bin/python -m scripts.compare_dreamer data/teleport_baseline data/branches/yellow_pilot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("map_ids", "ys", "xs", "episode_starts", "in_battles", "dialog_opens",
        "event_flag_counts", "badges")


def chunk_metrics(a: dict) -> dict:
    maps = a["map_ids"]
    changed = (maps[1:] != maps[:-1]) & ~a["episode_starts"][1:].astype(bool)
    return {"steps": int(len(maps)), "maps": int(len(np.unique(maps))),
            "tiles": int(len({tuple(r) for r in np.stack([maps, a["ys"], a["xs"]], 1).tolist()})),
            "map_changes": int(changed.sum()),
            "battle_share": float(a["in_battles"].mean()),
            "dialog_share": float(a["dialog_opens"].mean()),
            "event_flag_counts": set(np.unique(a["event_flag_counts"]).tolist()),
            "map_set": set(np.unique(maps).tolist()),
            "badges": set(np.unique(a["badges"]).tolist())}


def summarize(root: Path) -> dict:
    chunks = sorted(root.glob("transitions_*.npz"))
    per, maps, flags, badges = [], set(), set(), set()
    for path in chunks:
        with np.load(path) as z:
            m = chunk_metrics({k: z[k] for k in KEYS})
        m["mb"] = path.stat().st_size / 1e6
        per.append(m)
        maps |= m["map_set"]
        flags |= m["event_flag_counts"]
        badges |= m["badges"]
    full = [m for m in per if m["steps"] == max(p["steps"] for p in per)]
    steps = sum(m["steps"] for m in per)
    meta = json.loads((root / "collection.json").read_text())
    cpu = meta.get("cpu_seconds") or sum(e["seconds"] for e in meta["episodes"])
    mean = lambda key: float(np.mean([m[key] for m in full]))
    return {"set": str(root), "steps": steps, "chunks": len(per),
            "maps_per_10k": mean("maps"), "tiles_per_10k": mean("tiles"),
            "map_changes_per_10k": mean("map_changes"),
            "battle_share": float(np.average([m["battle_share"] for m in per],
                                              weights=[m["steps"] for m in per])),
            "dialog_share": float(np.average([m["dialog_share"] for m in per],
                                              weights=[m["steps"] for m in per])),
            "distinct_maps": len(maps), "distinct_event_flag_counts": len(flags),
            "event_flag_count_range": [min(flags), max(flags)], "badges_seen": sorted(badges),
            "mb_per_10k": float(sum(m["mb"] for m in per) / steps * 10_000),
            "steps_per_cpu_hour": float(steps / cpu * 3600)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    rows = [summarize(Path(s)) for s in args.sets]
    for r in rows:
        print(json.dumps(r))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
