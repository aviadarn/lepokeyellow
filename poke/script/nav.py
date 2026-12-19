"""Whole-game walk graph and varied paths for the scripted player.

Nodes are (map, y, x) tiles. Directed edges come from six sources:

  trace        one-tile moves between consecutive video frames of the human trace;
               also the step onto a warp tile that ends on the frame the warp
               changes wCurMap (the trace shows (new map, warp tile) right after
               (old map, tile before)): that step is the old map's
  branches     one-tile moves between consecutive PokeDreamer steps (same map, same
               episode; the warp-tile step likewise)
  teleport     the same, from the teleport chunks
  warps        every warp in the ROM tables: (map, warp tile) -> (dest map, dest warp tile)
  connections  walking off an outdoor map's edge, seen in the trace as a map change
               without a warp, from a tile on the map border
  ledges       the ROM's ledge jumps (poke/script/maptiles.py): from -> ledge -> landing

Position edges are added both ways (walking is symmetric), except across a
ledge: `add_ledges` keeps only the jump's direction into and out of each
ledge tile, which no other move can cross (ledge tiles are not walkable).

`path` finds a shortest route with random tie-breaking, and with probability
`epsilon` per step takes a detour through another neighbour.
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np

Node = tuple[int, int, int]
SOURCES = ("trace", "branches", "teleport", "warps", "connections", "ledges")
_BIT = {name: 1 << i for i, name in enumerate(SOURCES)}
LAST_MAP = 0xFF


class WalkGraph:
    def __init__(self) -> None:
        self.adj: dict[Node, set[Node]] = {}
        self.mask: dict[tuple[Node, Node], int] = {}
        self._rev: dict[Node, set[Node]] | None = None
        self.changes: set[tuple[Node, int]] = set()   # (source tile, destination map) seen in the trace
        self.last_exits = {"trace": 0, "unique": 0, "unresolved": 0, "multi": 0}
        self.skipped_normal = 0
        self.warp_steps = 0                           # warp-tile steps added from map changes
        self.ledge_jumps: list[tuple[Node, Node, Node]] = []

    @property
    def ledge_tiles(self) -> set[Node]:
        return {ledge for _, ledge, _ in self.ledge_jumps}

    # ---- construction -------------------------------------------------
    def add_edge(self, a: Node, b: Node, source: str = "trace") -> None:
        a, b = tuple(map(int, a)), tuple(map(int, b))
        self.adj.setdefault(a, set()).add(b)
        self.adj.setdefault(b, set())
        self.mask[(a, b)] = self.mask.get((a, b), 0) | _BIT[source]
        self._rev = None

    def add_array_edges(self, pairs: np.ndarray, source: str) -> None:
        """pairs: (E, 6) int rows map,y,x,map,y,x."""
        for row in np.unique(pairs, axis=0).tolist():
            self.add_edge(tuple(row[:3]), tuple(row[3:]), source)

    def add_positions(self, maps, ys, xs, starts, source: str, map_info=None) -> None:
        """Consecutive samples: same map, same episode, one tile apart; with
        `map_info`, also a step onto the old map's warp tile across a map change."""
        m, y, x = (np.asarray(a).astype(np.int32) for a in (maps, ys, xs))
        if len(m) < 2:
            return
        ep = np.cumsum(np.asarray(starts, bool))
        step = np.abs(y[1:] - y[:-1]) + np.abs(x[1:] - x[:-1]) == 1
        ok = (m[1:] == m[:-1]) & (ep[1:] == ep[:-1]) & step
        i = np.nonzero(ok)[0]
        a = np.stack([m[i], y[i], x[i], m[i + 1], y[i + 1], x[i + 1]], 1)
        self.add_array_edges(a, source)
        self.add_array_edges(a[:, [3, 4, 5, 0, 1, 2]], source)   # walking is symmetric in practice
        if map_info is not None:
            self._add_warp_steps(m, y, x, (m[1:] != m[:-1]) & (ep[1:] == ep[:-1]) & step,
                                 map_info, source)

    def _add_warp_steps(self, m, y, x, change, map_info, source: str) -> None:
        """At a map change k -> k+1 one tile from (y[k], x[k]) onto a warp tile of
        the OLD map m[k]: the warp changed wCurMap on the frame the step ended.
        Add that step (both ways) on the old map."""
        warp_tiles = {(mid, w.y, w.x) for mid, inf in map_info.items() for w in inf.warps}
        rows = []
        for k in np.nonzero(change)[0].tolist():
            onto = (int(m[k]), int(y[k + 1]), int(x[k + 1]))
            if onto in warp_tiles:
                rows.append((int(m[k]), int(y[k]), int(x[k])) + onto)
        if not rows:
            return
        a = np.unique(np.array(rows, np.int32), axis=0)
        new = sum(1 for r in a.tolist() if tuple(r[3:]) not in self.adj.get(tuple(r[:3]), ()))
        self.warp_steps += new
        self.add_array_edges(a, source)
        self.add_array_edges(a[:, [3, 4, 5, 0, 1, 2]], source)

    def add_trace(self, m, y, x, map_info=None) -> None:
        m, y, x = (np.asarray(a).astype(np.int32) for a in (m, y, x))
        same = m[1:] == m[:-1]
        step = np.abs(y[1:] - y[:-1]) + np.abs(x[1:] - x[:-1]) == 1
        i = np.nonzero(same & step)[0]
        a = np.stack([m[i], y[i], x[i], m[i + 1], y[i + 1], x[i + 1]], 1)
        self.add_array_edges(a, "trace")
        self.add_array_edges(a[:, [3, 4, 5, 0, 1, 2]], "trace")
        if map_info is not None:
            self._add_warp_steps(m, y, x, ~same & step, map_info, "trace")
        for k in np.nonzero(~same)[0].tolist():
            self.changes.add(((int(m[k]), int(y[k]), int(x[k])), int(m[k + 1])))
        if map_info is None:
            return
        # Map change with no warp on the source tile, from a border tile: a connection.
        j = np.nonzero(~same)[0]
        warp_tiles = {(mid, w.y, w.x) for mid, inf in map_info.items() for w in inf.warps}
        rows = []
        for k in j.tolist():
            src = (int(m[k]), int(y[k]), int(x[k]))
            dst = (int(m[k + 1]), int(y[k + 1]), int(x[k + 1]))
            inf = map_info.get(src[0])
            if inf is None or src in warp_tiles or dst[0] not in map_info:
                continue
            if inf.outdoor and (src[1] in (0, 2 * inf.height - 1) or src[2] in (0, 2 * inf.width - 1)):
                rows.append(src + dst)
        if rows:
            self.add_array_edges(np.array(rows, np.int32), "connections")

    def add_warps(self, map_info) -> None:
        """Warp edges. A LAST_MAP exit leaves to the outer map the player came in
        from, landing at that map's warp number `dest_warp` (0-based index into its
        table, checked against the trace). It is never fanned out over every map that
        leads in: the outer map comes from the trace (a map change from within one
        tile of the exit), else from the only map that has a warp leading in; an
        ambiguous exit never seen in the trace gets no edge."""
        into: dict[int, list[int]] = {}
        for oid, oinf in map_info.items():
            for ow in oinf.warps:
                if ow.dest_map != LAST_MAP and oid != ow.dest_map and oid not in into.setdefault(ow.dest_map, []):
                    into[ow.dest_map].append(oid)
        self.last_exits = {"trace": 0, "unique": 0, "unresolved": 0, "multi": 0}
        # Credit each trace map change to the single nearest LAST_MAP exit of its source
        # map (distance <= 1); a tie credits none.
        exits_of = {mid: [(w.y, w.x) for w in inf.warps if w.dest_map == LAST_MAP]
                    for mid, inf in map_info.items()}
        credited: dict[tuple[int, int, int], set[int]] = {}
        normal = {(mid, w.y, w.x) for mid, inf in map_info.items()
                  for w in inf.warps if w.dest_map != LAST_MAP}
        self.skipped_normal = 0
        for (s, d) in self.changes:
            if s in normal:                    # left by a normal warp, not by an exit
                self.skipped_normal += 1
                continue
            near = sorted((abs(s[1] - ey) + abs(s[2] - ex), (ey, ex)) for ey, ex in exits_of.get(s[0], []))
            if near and near[0][0] <= 1 and (len(near) == 1 or near[1][0] > near[0][0]):
                credited.setdefault((s[0],) + near[0][1], set()).add(d)
        for mid, inf in map_info.items():
            for w in inf.warps:
                src = (mid, w.y, w.x)
                if w.dest_map == LAST_MAP:
                    cands = into.get(mid, [])
                    seen = {d for d in credited.get(src, ()) if d in cands}
                    if len(seen) > 1:
                        self.last_exits["multi"] += 1      # ambiguous: resolved at run time
                        outs, how = set(), "trace"
                    elif seen:
                        outs, how = seen, "trace"
                    else:
                        outs, how = (set(cands) if len(cands) == 1 else set()), "unique"
                    landed = False
                    for oid in sorted(outs):
                        ow = map_info[oid].warps
                        if w.dest_warp < len(ow):
                            self.add_edge(src, (oid, ow[w.dest_warp].y, ow[w.dest_warp].x), "warps")
                            landed = True
                    self.last_exits[how if landed else "unresolved"] += 1
                    continue
                dest = map_info.get(w.dest_map)
                if dest is None or w.dest_warp >= len(dest.warps):
                    continue
                dw = dest.warps[w.dest_warp]
                self.add_edge(src, (w.dest_map, dw.y, dw.x), "warps")

    def remove_edge(self, a: Node, b: Node) -> bool:
        if b in self.adj.get(a, ()):
            self.adj[a].discard(b)
            self.mask.pop((a, b), None)
            self._rev = None
            return True
        return False

    def add_ledges(self, jumps) -> dict:
        """One-way ledges. `jumps`: (from, ledge, landing) squares of the ROM's
        ledge table (poke/script/maptiles.ledges). A ledge tile is entered only
        from a square it is jumped from and left only to a square it lands on:
        every other edge into or out of it goes (the walk the other way, or
        along a ledge row). A jump whose both ends the graph knows gets its two
        edges (source "ledges") even if the data never made it. Returns counts."""
        into: dict[Node, set[Node]] = {}
        onto: dict[Node, set[Node]] = {}
        for a, ledge, b in jumps:
            into.setdefault(tuple(ledge), set()).add(tuple(a))
            onto.setdefault(tuple(ledge), set()).add(tuple(b))
        removed = added = 0
        rev = self.reverse()
        for ledge in into:
            for b in list(self.adj.get(ledge, ())):
                if b not in onto[ledge]:
                    removed += self.remove_edge(ledge, b)
            for a in list(rev.get(ledge, ())):
                if a not in into[ledge]:
                    removed += self.remove_edge(a, ledge)
        kept = []
        for a, ledge, b in jumps:
            a, ledge, b = tuple(a), tuple(ledge), tuple(b)
            if a in self.adj and b in self.adj:
                for u, v in ((a, ledge), (ledge, b)):
                    if v not in self.adj.get(u, ()):
                        added += 1
                    self.add_edge(u, v, "ledges")
            if ledge in self.adj:
                kept.append((a, ledge, b))
        self.ledge_jumps = sorted(set(self.ledge_jumps) | set(kept))
        return {"jumps": len(kept), "ledge_tiles": len(self.ledge_tiles),
                "removed": removed, "added": added}

    @classmethod
    def build(cls, trace_path, extra_paths, rom=None, symbols=None) -> "WalkGraph":
        import h5py

        from poke import symbols as sym
        from poke.warp import read_maps

        rom = Path(rom or "pokeyellow.gbc").read_bytes()
        info = read_maps(rom, symbols or sym.load())
        g = cls()
        with h5py.File(trace_path, "r") as f:
            g.add_trace(f["map"][:], f["y"][:], f["x"][:], info)
        for p in _expand(extra_paths):
            source = "teleport" if "teleport" in str(p) else "branches"
            with np.load(p) as z:
                g.add_positions(z["map_ids"], z["ys"], z["xs"], z["episode_starts"], source,
                                map_info=info)
        g.add_warps(info)
        from poke.script.maptiles import ledges

        g.ledge_stats = g.add_ledges([j for m in sorted({n[0] for n in g.adj}) for j in ledges(m)])
        return g

    # ---- stats / io ---------------------------------------------------
    def stats(self) -> dict:
        out = {"maps": len({n[0] for n in self.adj}), "nodes": len(self.adj),
               "edges": len(self.mask)}
        for name in SOURCES:
            out[name] = sum(1 for v in self.mask.values() if v & _BIT[name])
        return out

    def save(self, path) -> None:
        nodes = sorted(self.adj)
        index = {n: i for i, n in enumerate(nodes)}
        edges = np.array([(index[a], index[b], v) for (a, b), v in self.mask.items()],
                         np.int64).reshape(-1, 3)
        np.savez_compressed(path, nodes=np.array(nodes, np.int32).reshape(-1, 3), edges=edges,
                            ledges=np.array(self.ledge_jumps, np.int32).reshape(-1, 9))

    @classmethod
    def load(cls, path) -> "WalkGraph":
        z = np.load(path)
        nodes = [tuple(r) for r in z["nodes"].tolist()]
        g = cls()
        for n in nodes:
            g.adj[n] = set()
        for a, b, v in z["edges"].tolist():
            g.adj[nodes[a]].add(nodes[b])
            g.mask[(nodes[a], nodes[b])] = v
        if "ledges" in z:
            g.ledge_jumps = [(tuple(r[:3]), tuple(r[3:6]), tuple(r[6:])) for r in z["ledges"].tolist()]
        return g

    def reverse(self) -> dict[Node, set[Node]]:
        if self._rev is None:
            rev: dict[Node, set[Node]] = {n: set() for n in self.adj}
            for a, bs in self.adj.items():
                for b in bs:
                    rev[b].add(a)
            self._rev = rev
        return self._rev


def _expand(paths) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        p = Path(p).expanduser()
        out += sorted(p.glob("transitions_*.npz")) if p.is_dir() else [p]
    return out


def path(graph: WalkGraph, start: Node, goal: Node, rng: random.Random, epsilon: float = 0.0,
         blocked=frozenset()) -> list[Node] | None:
    """Shortest route start -> goal (inclusive) with random tie-breaking, or None.

    With probability `epsilon` a step goes to a random neighbour that can still
    reach the goal instead of a shortest-route one. `blocked` tiles are avoided.
    """
    start, goal = tuple(start), tuple(goal)
    if start == goal:
        return [start]
    if goal not in graph.adj or start not in graph.adj or goal in blocked:
        return None
    rev = graph.reverse()
    dist = {goal: 0}
    queue = deque([goal])
    limit = None
    while queue:
        n = queue.popleft()
        if limit is not None and dist[n] > limit:
            break
        if n == start:
            limit = dist[n] + 2          # enough layers for detour neighbours
        for p in rev[n]:
            if p not in dist and p not in blocked:
                dist[p] = dist[n] + 1
                queue.append(p)
    if start not in dist:
        return None
    route, here = [start], start
    cap = 4 * dist[start] + 50
    while here != goal and len(route) < cap:
        nxt = [n for n in graph.adj[here] if n in dist]
        best = [n for n in nxt if dist[n] == dist[here] - 1]
        if epsilon > 0 and rng.random() < epsilon and len(nxt) > 1:
            pool = [n for n in nxt if n != route[-2:][0] or len(route) < 2] or nxt
        else:
            pool = best
        here = rng.choice(sorted(pool))
        route.append(here)
    return route if here == goal else None
