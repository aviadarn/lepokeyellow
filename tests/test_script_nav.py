import random

import numpy as np

from poke.script.nav import WalkGraph, path


def grid(w=5, h=3, walls=(), m=1):
    g = WalkGraph()
    for y in range(h):
        for x in range(w):
            if (y, x) in walls:
                continue
            for dy, dx in ((0, 1), (1, 0)):
                if (y + dy, x + dx) in walls or y + dy >= h or x + dx >= w:
                    continue
                g.add_edge((m, y, x), (m, y + dy, x + dx))
                g.add_edge((m, y + dy, x + dx), (m, y, x))
    return g


def test_path_respects_walls():
    g = grid(walls={(0, 2), (1, 2)})
    p = path(g, (1, 0, 0), (1, 0, 4), random.Random(0), 0.0)
    assert p[0] == (1, 0, 0) and p[-1] == (1, 0, 4)
    assert all((y, x) not in {(0, 2), (1, 2)} for _, y, x in p)
    assert len(p) == 9


def test_tie_break_varies_with_seed():
    g = grid()
    paths = {tuple(path(g, (1, 0, 0), (1, 2, 4), random.Random(s), 0.0)) for s in range(30)}
    assert len(paths) > 1
    assert all(len(p) == 7 for p in paths)


def test_epsilon_detour_still_arrives():
    g = grid()
    lens = [len(path(g, (1, 0, 0), (1, 2, 4), random.Random(s), 0.5)) for s in range(30)]
    assert max(lens) > 7 and all(n >= 7 for n in lens)


def test_walker_replans_around_blocked_tile():
    g = grid(h=2, w=4)
    first = path(g, (1, 0, 0), (1, 0, 3), random.Random(0), 0.0)
    assert (1, 0, 1) in first
    second = path(g, (1, 0, 0), (1, 0, 3), random.Random(0), 0.0, blocked={(1, 0, 1)})
    assert second and (1, 0, 1) not in second
    wall = grid(h=1, w=4)
    assert path(wall, (1, 0, 0), (1, 0, 3), random.Random(0), 0.0, blocked={(1, 0, 1)}) is None


def test_warp_edge_crosses_maps():
    from poke.warp import MapInfo, Warp

    info = {1: MapInfo(1, "Out", 0, 4, 4, (Warp(3, 2, 0, 2),)),
            2: MapInfo(2, "In", 1, 4, 4, (Warp(7, 3, 0, 0xFF),))}
    g = grid(w=4, h=4, m=1)
    for x in range(3):
        g.add_edge((2, 7, x), (2, 7, x + 1)); g.add_edge((2, 7, x + 1), (2, 7, x))
    g.add_warps(info)
    p = path(g, (1, 3, 0), (2, 7, 0), random.Random(0), 0.0)
    assert p is not None and {n[0] for n in p} == {1, 2}
    back = path(g, (2, 7, 3), (1, 3, 0), random.Random(0), 0.0)
    assert back is not None and back[-1][0] == 1


def test_positions_respect_episode_and_adjacency(tmp_path):
    g = WalkGraph()
    g.add_positions([1, 1, 1, 1], [0, 0, 5, 5], [0, 1, 5, 6], [True, False, False, True], "branches")
    assert (1, 0, 1) in g.adj[(1, 0, 0)]
    assert (1, 5, 5) not in g.adj.get((1, 0, 1), set())     # a jump
    assert (1, 5, 6) not in g.adj.get((1, 5, 5), set())     # across an episode start


def test_save_load_roundtrip(tmp_path):
    g = grid()
    g.save(tmp_path / "g.npz")
    h = WalkGraph.load(tmp_path / "g.npz")
    assert h.adj == g.adj and h.mask == g.mask


def test_last_map_exit_is_not_fanned_out():
    from poke.warp import MapInfo, Warp

    def info():
        return {1: MapInfo(1, "A", 0, 4, 4, (Warp(3, 2, 0, 2),)),
                3: MapInfo(3, "B", 0, 4, 4, (Warp(5, 6, 0, 2), Warp(1, 1, 0, 9))),
                2: MapInfo(2, "In", 1, 4, 4, (Warp(7, 3, 0, 0xFF),))}

    g = WalkGraph(); g.add_warps(info())          # entered from two maps, never seen leaving
    assert not g.adj.get((2, 7, 3))
    assert g.last_exits["unresolved"] == 1

    g = WalkGraph()                                # the trace saw the player leave into map 3
    g.add_trace([2, 2, 3, 3], [7, 7, 5, 5], [3, 3, 6, 6], info())
    g.add_warps(info())
    assert g.adj[(2, 7, 3)] == {(3, 5, 6)}
    assert g.last_exits["trace"] == 1


def test_last_map_exit_unique_outer_map():
    from poke.warp import MapInfo, Warp

    info = {1: MapInfo(1, "A", 0, 4, 4, (Warp(3, 2, 0, 2),)),
            2: MapInfo(2, "In", 1, 4, 4, (Warp(7, 3, 0, 0xFF),))}
    g = WalkGraph(); g.add_warps(info)
    assert g.adj[(2, 7, 3)] == {(1, 3, 2)} and g.last_exits["unique"] == 1


def _exit_info(dest_warp=0, extra_exit=False):
    from poke.warp import MapInfo, Warp

    exits = (Warp(7, 3, dest_warp, 0xFF),) + ((Warp(7, 4, dest_warp, 0xFF),) if extra_exit else ())
    return {1: MapInfo(1, "A", 0, 4, 4, (Warp(3, 2, 0, 2), Warp(5, 5, 0, 2))),
            3: MapInfo(3, "B", 0, 4, 4, (Warp(5, 6, 0, 2),)),
            2: MapInfo(2, "In", 1, 4, 4, exits)}


def test_exit_seen_into_two_maps_gets_no_edge():
    g = WalkGraph()
    g.add_trace([2, 2, 3, 3, 2, 2, 1, 1], [7, 7, 5, 5, 7, 7, 3, 3], [3, 3, 6, 6, 3, 3, 2, 2], _exit_info())
    g.add_warps(_exit_info())
    assert not g.adj.get((2, 7, 3))
    assert g.last_exits["multi"] == 1 and g.last_exits["unresolved"] == 1


def test_unique_outer_map_lands_on_indexed_warp():
    g = WalkGraph()
    info = _exit_info(dest_warp=1)
    del info[3]
    g.add_warps(info)
    assert g.adj[(2, 7, 3)] == {(1, 5, 5)}


def test_change_between_two_exits_is_credited_to_neither():
    info = _exit_info(extra_exit=True)
    info[2] = info[2].__class__(2, "In", 1, 4, 4, (info[2].warps[0], info[2].warps[1].__class__(7, 5, 0, 0xFF)))
    tie = WalkGraph()                              # source (7,4) is 1 from both exits
    tie.add_trace([2, 2, 3, 3], [7, 7, 5, 5], [4, 4, 6, 6], info)
    tie.add_warps(info)
    assert not tie.adj.get((2, 7, 3)) and not tie.adj.get((2, 7, 5))
    near = WalkGraph()                             # source (7,3) is on exit A (0) and 2 from B
    near.add_trace([2, 2, 3, 3], [7, 7, 5, 5], [3, 3, 6, 6], info)
    near.add_warps(info)
    assert near.adj[(2, 7, 3)] == {(3, 5, 6)}


def test_change_from_normal_warp_is_not_credited_to_neighbouring_exit():
    from poke.warp import MapInfo, Warp

    info = _exit_info()
    info[2] = MapInfo(2, "In", 1, 4, 4, (Warp(7, 3, 0, 0xFF), Warp(7, 4, 0, 5)))
    info[5] = MapInfo(5, "C", 1, 4, 4, (Warp(1, 1, 0, 2),))
    g = WalkGraph()                    # maps 1 and 3 both lead in, so no unique outer map
    g.add_trace([2, 2, 3, 3], [7, 7, 5, 5], [4, 4, 6, 6], info)   # leaves from the normal warp (7,4)
    g.add_warps(info)
    assert not g.adj.get((2, 7, 3))
    assert g.last_exits["trace"] == 0 and g.last_exits["unresolved"] == 1
    assert g.skipped_normal == 1


# ---- I4: a step onto a warp tile on the map-change frame ----------------------

def test_step_onto_a_warp_tile_on_the_map_change_frame_gets_an_edge():
    """The warp sets wCurMap on the frame the step onto its tile ends, so the
    trace goes (old map, tile before) -> (new map, warp tile): no same-map step.
    The step is the old map's, and the warp tile must be walkable onto."""
    from poke.warp import MapInfo, Warp

    info = {60: MapInfo(60, "B1F", 17, 14, 14, (Warp(17, 21, 0, 61),)),
            61: MapInfo(61, "B2F", 17, 18, 20, (Warp(17, 21, 0, 60),))}
    m = [60, 60, 61, 61, 61]
    y = [15, 16, 17, 17, 17]
    x = [21, 21, 21, 21, 21]
    g = WalkGraph()
    g.add_trace(m, y, x, info)
    assert (60, 17, 21) in g.adj[(60, 16, 21)]
    assert (60, 16, 21) in g.adj[(60, 17, 21)]
    assert g.warp_steps == 1
    g2 = WalkGraph()
    g2.add_trace([60, 61], [16, 3], [21, 3], info)     # not onto the old map's warp tile: no edge
    assert (60, 16, 21) not in g2.adj or not g2.adj[(60, 16, 21)]


def test_positions_step_onto_a_warp_tile_gets_an_edge_too():
    from poke.warp import MapInfo, Warp

    info = {60: MapInfo(60, "B1F", 17, 14, 14, (Warp(17, 21, 0, 61),)),
            61: MapInfo(61, "B2F", 17, 18, 20, (Warp(17, 21, 0, 60),))}
    g = WalkGraph()
    g.add_positions([60, 60, 61], [15, 16, 17], [21, 21, 21], [True, False, False], "branches",
                    map_info=info)
    assert (60, 17, 21) in g.adj[(60, 16, 21)]
    g = WalkGraph()
    g.add_positions([60, 60, 61], [15, 16, 17], [21, 21, 21], [True, False, True], "branches",
                    map_info=info)                       # a new episode: no step
    assert (60, 17, 21) not in g.adj.get((60, 16, 21), set())


# ---- I3: ledges are one-way -------------------------------------------------

def _rom_ok():
    from pathlib import Path

    from poke.profile import ROM
    return Path(ROM).is_file()


def test_ledge_table_matches_pret_and_handle_ledges():
    """pret engine/overworld/ledges.asm LedgeTiles: (facing, tile stood on, tile
    in front, input); HandleLedges loads it (ld hl, LedgeTiles)."""
    import pytest

    if not _rom_ok():
        pytest.skip("needs the ROM")
    from poke.profile import PROFILE
    from poke.script.maptiles import _offset, _rom, ledge_rows

    D, L, R = 0x80, 0x20, 0x10                       # D_DOWN, D_LEFT, D_RIGHT
    assert ledge_rows() == ((0x0, 0x2C, 0x37, D), (0x0, 0x39, 0x36, D), (0x0, 0x39, 0x37, D),
                            (0x8, 0x2C, 0x27, L), (0x8, 0x39, 0x27, L),
                            (0xC, 0x2C, 0x0D, R), (0xC, 0x2C, 0x1D, R), (0xC, 0x39, 0x0D, R))
    bank, address = PROFILE.symbols["HandleLedges"]
    code = _rom()[_offset(bank, address):_offset(bank, address) + 64]
    _, table = PROFILE.symbols["LedgeTiles"]
    assert bytes([0x21, table & 0xFF, table >> 8]) in code
    # the ledge tiles are not walkable: none is in Overworld_Coll's passable list
    coll = _rom()[_offset(*PROFILE.symbols["Overworld_Coll"]):][:32]
    passable = set(coll[:coll.index(0xFF)])
    assert not passable & {0x37, 0x36, 0x27, 0x0D, 0x1D} and {0x2C, 0x39} <= passable


def test_ledges_become_one_way():
    g = WalkGraph()
    S, L, D, side = (12, 4, 4), (12, 5, 4), (12, 6, 4), (12, 5, 3)
    for a, b in ((S, L), (L, D), (L, side)):
        g.add_edge(a, b)
        g.add_edge(b, a)
    far = ((12, 4, 6), (12, 5, 6), (12, 6, 6))       # never jumped in the data: both ends known
    g.add_edge(far[0], (12, 4, 7))
    g.add_edge(far[2], (12, 6, 7))
    stats = g.add_ledges([(S, L, D), far])
    assert g.adj[S] == {L} and g.adj[L] == {D} and L not in g.adj[D] and L not in g.adj[side]
    assert far[1] in g.adj[far[0]] and far[2] in g.adj[far[1]]   # the jump the data lacked
    assert stats["jumps"] == 2 and stats["removed"] == 4 and stats["added"] == 2
    assert g.ledge_tiles == {L, far[1]}
    up = path(g, D, S, random.Random(0))
    assert up is None                                # nothing else joins them here


def test_save_load_keeps_ledges(tmp_path):
    g = WalkGraph()
    S, L, D = (12, 4, 4), (12, 5, 4), (12, 6, 4)
    g.add_edge(S, L)
    g.add_edge(L, D)
    g.add_ledges([(S, L, D)])
    g.save(tmp_path / "g.npz")
    h = WalkGraph.load(tmp_path / "g.npz")
    assert h.ledge_jumps == [(S, L, D)] and h.ledge_tiles == {L}


def test_real_graph_has_no_way_up_a_ledge_or_missing_warp_step():
    """The rebuilt walk graph: no edge crosses a ROM ledge against its jump
    (v1: two-way; leg 58 on Route 1 stalled 12 times on ledge rows), and the
    Mt Moon B1F ladder (60, 17, 21) is reachable from (60, 16, 7) (v1: no
    in-edge, leg 179 no_path 3/3)."""
    from pathlib import Path

    import pytest

    graph_path = Path("data/scripted/walkgraph.npz")
    if not (graph_path.exists() and _rom_ok()):
        pytest.skip("needs the walk graph and the ROM")
    from poke.script.maptiles import ledges

    g = WalkGraph.load(graph_path)
    maps = {n[0] for n in g.adj}
    jumps = [j for m in sorted(maps) for j in ledges(m) if j[1] in g.adj]
    assert jumps and set(g.ledge_tiles) == {L for _, L, _ in jumps}
    wrong = [(a, b) for S, L, D in jumps for a, b in ((D, L), (L, S)) if b in g.adj.get(a, ())]
    assert wrong == []
    assert path(g, (60, 16, 7), (60, 17, 21), random.Random(0)) is not None
