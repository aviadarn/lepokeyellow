"""Repair the labels where replaying them stops matching the video.

The IDM's buttons are a guess; the emulator is the judge. Replay the labels
from a state that matches the video (power-on, or a save state such as the
bedroom), and at the first place they stop matching, try small edits to the
buttons -- drop a press, add an A / B / START tap, move a press or its release
by a few frames -- and keep the edit that plays in sync longest. Then go on
from there.

What comes out is buttons the emulator has checked frame by frame, up to the
first place no small edit explains: a random event the two emulators roll
differently, an edit cut, or a mistake further back than the search looks.

Search, at each loss of sync (first of RUN frames in a row out of sync: under
SYNC_SHARE, or text that differs, scripts/sync_opening.in_sync): a beam over
sets of edits from one grammar for every button (scripts/edits.py -- add,
drop, move a start or end by up to 256 frames, set a length, split, swap
for another button), tried in the order the IDM finds most plausible. Each
member of the beam expands at its own loss of sync, so small gains add up:
typing a name is a tap every ~12 frames, and each one alone buys under
MARGIN. A set is taken when it plays HORIZON frames past the old loss, or,
after the rounds stop gaining, the furthest one if it beat the old loss by
MARGIN. Where nothing helps, the window doubles (a wrong tap can sit unseen:
the intro's false A at 1,785 shows ~1,500 frames on), then backtracking
undoes recent sets. Nothing in it knows about walking, menus or text.

Writes `buttons_repaired` and `verified` into the labels file, and the edits
to results/repair_<name>.json.

  uv run python -m scripts.repair_labels --frames 20000
  uv run python -m scripts.repair_labels --anchor-state states/cgb/bedroom.state --name bedroom
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import resource
import time
from pathlib import Path

import h5py
import numpy as np

from poke.profile import HAS_PIKACHU, SYM_PATH, addr
from poke.synth import BUTTONS
from poke.video import Snapper
from scripts.edits import Candidate, _group, _peaks, _set, again, candidates, runs, screen, screened  # noqa: F401
from scripts.label_video import TAP_FRAMES
from scripts.sync_opening import (DRAW, ROM, SHIFT, SYNC_SHARE, TEXT_LIMIT, TEXT_SLACK, Replayer,
                                  VideoWindow, align, anchored, boot, find_anchor, in_sync,
                                  release_carried, rows_from_writes, video_frames, writes_from_rows)

RUN = 20
HORIZON = 600
MARGIN = 30
SNAPSHOT_EVERY = 20
REJOIN = 120        # frames after an edit to look for the recorded path again
REJOIN_EVERY = 4    # ... every this many frames: a state digest costs 0.2 ms
COST_SPAN = 40      # frames before a loss over which sets that lose there are compared
COST_EPS = 0.005    # a closer match than this counts as getting nearer the video
FURTHER = 3         # rounds' furthest sets short of MARGIN the read tiers are given
NEUTRAL = 2         # rounds a beam may go on getting nearer without getting further
LUCKY = 0.1         # a set this much farther from the video before the loss than the
                    # labels plays on by luck: taken only if no nearer one does ...
LUCKY_ROUNDS = 2    # ... within this many more rounds
# Hidden state a button cannot reach, tried in this order where no edit helps:
TILE_ANIMATION = ((addr("hMovingBGTilesCounter1"), range(21)),           # flowers and water (13,048)
                  (addr("wMovingBGTilesCounter2"), range(8)))
STILL_TILES = ((addr("hTileAnimations"), (0,)),)       # hTileAnimations off: the tiles stop turning ...
STILL_AFTER = range(0, 32, 2)         # ... frames after a battle began (1,161,566)
RANDOM = ((addr("hRandomAdd"), range(256)), (addr("hRandomSub"), range(256)))
MENU_CURSOR = ((addr("wBattleAndStartSavedMenuItem"), range(7)),)   # where START opens
BADGES = ((addr("wObtainedBadges"), range(256)),)      # wObtainedBadges: a door's state has its own
# Frames the video's game took longer than PyBoy's (`SHIFT`), as many as text
# may run early: from the A on DOUBLE KICK to ONIX's SCREECH 7 (119,023), the
# screen's shake no time for the tracker to catch up in. And as many fewer,
# the capture dropping them: from 194,502 the video's evolution ran 6 frames
# ahead, its text changing every 3 frames, which holds the tracker.
TIMING = ((SHIFT, (*range(-TEXT_SLACK, 0), *range(1, TEXT_SLACK + 1))),)
PARTY_COUNT, PARTY_DVS_AT, MON_BYTES = addr("wPartyCount"), addr("wPartyMon1DVs"), 44


def PARTY_DVS(memory) -> tuple:
    """The party's DVs, two bytes a member (attack|defense, speed|special):
    rolled when a Pokémon is caught or given, and shown only by the stats
    a level-up prints (Pikachu's DEFENSE at 20,281). A tier made from the
    party at the write, since its size changes."""
    return tuple((PARTY_DVS_AT + MON_BYTES * k + i, range(256))
                 for k in range(min(int(memory[PARTY_COUNT]), 6)) for i in range(2))


IN_BATTLE, ENEMY_LEVEL = addr("wIsInBattle"), addr("wEnemyMonLevel")
ENEMY_STATS_AT, DAMAGE = addr("wEnemyMonAttack"), addr("wDamage", 1)
# wIsInBattle, wEnemyMonLevel, wEnemyMonAttack, wDamage's low byte
CUR_MAP = addr("wCurMap")


def ENEMY_STATS(memory) -> tuple:
    """In a battle, the enemy's level, then its attack, defense, speed and
    special (the low byte of each). The level is rolled with the species,
    and shown by one digit and the EXP it gives (PIDGEY's at 48,225); the
    stats are worked out from DVs rolled at the encounter, and shown only
    by the damage and the turns (RATTATA's attack at 24,859). Neither is
    worked out again in the battle, so they are written, not the DVs. And
    the damage of the move in flight, worked out and not yet taken: shown
    only by the HP bar, and at 82,129 a THUNDERSHOCK the emulator's stats
    make 28, against a PIDGEY of 22 HP the video's leaves a sliver of."""
    if not memory[IN_BATTLE]:
        return ()
    # The damage first: the registers are swept one at a time, and at
    # 82,129 the budget ran out on the stats, after the level.
    return ((DAMAGE, range(256)), (ENEMY_LEVEL, range(256)),
            *((ENEMY_STATS_AT + 2 * k + 1, range(256)) for k in range(4)))


CRITICAL = addr("wCriticalHitOrOHKO")   # wCriticalHitOrOHKO: 1 a critical hit
DAMAGE_HIGH = addr("wDamage")           # wDamage's high byte


def DAMAGE_ALONE(memory) -> tuple:
    """The damage of the move in flight, its low byte; and where the high
    byte is not 0, the whole damage under 256 too: at 1,405,776 GENGAR's
    PSYCHIC was 303 in the emulator (a critical hit), 125 in the video, and
    every low byte left NIDOQUEEN KO'd."""
    high = _read(memory, DAMAGE_HIGH)
    if not high:
        return ((DAMAGE, range(256)),)
    return (((DAMAGE_HIGH, DAMAGE), tuple((h, d) for h in (0, high) for d in range(256))),)


DAMAGE_ALONE.small = True


def CRITICAL_DAMAGE(memory) -> tuple:
    """The damage of the move in flight with the critical hit the emulator
    did not roll (or did): rolled with the damage and shown only by it and
    "Critical hit!". At 723,725 the video's WATER GUN on VULPIX was one,
    the emulator's not: the damage alone matched the HP bar and lost at the
    text. The whole damage, as DAMAGE_ALONE, where it is 256 or more."""
    flipped = 0 if _read(memory, CRITICAL) == 1 else 1
    high = _read(memory, DAMAGE_HIGH)
    if not high:
        return (((DAMAGE, CRITICAL), tuple((d, flipped) for d in range(256))),)
    return (((DAMAGE_HIGH, DAMAGE, CRITICAL),
             tuple((h, d, flipped) for h in (0, high) for d in range(256))),)


CRITICAL_DAMAGE.small = True


ENEMY_HP, ENEMY_DVS_AT = addr("wEnemyMonHP"), addr("wEnemyMonDVs")
ENEMY_MAX_HP, ENEMY_BASE_STATS = addr("wEnemyMonMaxHP"), addr("wEnemyMonBaseStats")
# wEnemyMonHP, wEnemyMonDVs, wEnemyMonMaxHP, wEnemyMonBaseStats
BATTLE_HP = addr("wBattleMonHP")
ENEMY_UNMODIFIED_MAX_HP, ENEMY_STAT_MODS = addr("wEnemyMonUnmodifiedMaxHP"), addr("wEnemyMonStatMods")
# wEnemyMonUnmodifiedMaxHP (the stats follow), wEnemyMonStatMods
NO_MOD = 7


def ENEMY_DVS(memory) -> tuple:
    """In a battle while the enemy's HP is full and its stats unmodified,
    its DVs and what they make -- max HP (and HP), attack, defense, speed
    and special, and the unmodified copies -- as one register, each value a
    whole set: one set of DVs for each set of stats they make at its level,
    fewest changed from the emulator's first, at most IN_PROCESS. The DVs
    rolled at the encounter decide them together, and a full bar hides the
    max HP until the first hit: at 154,990 the video's PARAS, under TACKLE,
    shows 35 pixels no HP of the emulator's max 28 gives, and the max HP
    and the DEFENSE that takes TACKLE's damage, each written alone, play no
    further."""
    from poke.party import _stat

    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    if (not memory[IN_BATTLE] or word(ENEMY_HP) != word(ENEMY_MAX_HP)
            or any(memory[ENEMY_STAT_MODS + k] != NO_MOD for k in range(4))):
        return ()
    base, level = [int(memory[ENEMY_BASE_STATS + k]) for k in range(5)], int(memory[ENEMY_LEVEL])
    now = (int(memory[ENEMY_DVS_AT]) >> 4, int(memory[ENEMY_DVS_AT]) & 15,
           int(memory[ENEMY_DVS_AT + 1]) >> 4, int(memory[ENEMY_DVS_AT + 1]) & 15)
    sets: dict[tuple, tuple] = {}
    for dvs in sorted(itertools.product(range(16), repeat=4), key=lambda d: (
            sum(a != b for a, b in zip(d, now)), sum(abs(a - b) for a, b in zip(d, now)))):
        hp = (dvs[0] & 1) << 3 | (dvs[1] & 1) << 2 | (dvs[2] & 1) << 1 | dvs[3] & 1
        stats = (_stat(base[0], hp, 0, level, hp=True),
                 *(_stat(base[1 + k], dvs[k], 0, level) for k in range(4)))
        sets.setdefault(stats, dvs)
    addresses = (ENEMY_DVS_AT, ENEMY_DVS_AT + 1, ENEMY_HP, ENEMY_HP + 1,
                 *range(ENEMY_MAX_HP, ENEMY_MAX_HP + 10),
                 *range(ENEMY_UNMODIFIED_MAX_HP, ENEMY_UNMODIFIED_MAX_HP + 10))
    values = []
    for stats, dvs in list(sets.items())[:IN_PROCESS]:
        words = [b for s in stats for b in (s >> 8, s & 255)]
        values.append((dvs[0] << 4 | dvs[1], dvs[2] << 4 | dvs[3], *words[:2], *words, *words))
    return ((addresses, tuple(values)),)


PLAYER_MON_NUMBER, PARTY_MON_SPEED = addr("wPlayerMonNumber"), addr("wPartyMon1Speed")
BATTLE_MON_SPEED = addr("wBattleMonSpeed")
# wPlayerMonNumber, wPartyMon1Speed, wBattleMonSpeed
PLAYER_SPEED_MOD, BATTLE_MON_STATUS = addr("wPlayerMonSpeedMod"), addr("wBattleMonStatus")
OBTAINED_BADGES = addr("wObtainedBadges")
ENEMY_SPEED = addr("wEnemyMonSpeed")
SOULBADGE, PARALYZED = 0x10, 0x40       # its bit in wObtainedBadges; in a status


def PLAYER_SPEED(memory) -> tuple:
    """In a battle, the speed of the player's POKéMON that is out, as one
    register -- the party's copy and the battle's (with the SOULBADGE's
    boost of an eighth): the emulator's, then the nearest that moves it
    after the enemy, level with it (the game draws who goes first), and
    before it. Worked out from DVs and stat exp, it shows only in a
    level-up's box and in which side moves first -- nothing else reads it
    (a critical hit is the species' base speed's) -- so those are all the
    values that differ. Left out while a move changed it or paralysis cuts
    it. At 433,342 a level read from a TM's menu (414,643) left NIDORINA's
    stats worked out from the emulator's stat exp, short of the video's
    six levels of battles: NIDOQUEEN's SPEED 50 to VOLTORB's 52 let the
    enemy move first where the video's player moves first."""
    if (not memory[IN_BATTLE] or memory[PLAYER_SPEED_MOD] != NO_MOD
            or int(memory[BATTLE_MON_STATUS]) & PARALYZED):
        return ()
    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    party = PARTY_MON_SPEED + MON_BYTES * int(memory[PLAYER_MON_NUMBER])
    now, enemy = word(party), word(ENEMY_SPEED)
    boost = int(memory[OBTAINED_BADGES]) & SOULBADGE
    shown = lambda stat: min(stat + (stat >> 3), 999) if boost else stat   # noqa: E731
    order = lambda stat: (shown(stat) > enemy) - (shown(stat) < enemy)    # noqa: E731
    stats, seen = [now], {order(now)}
    for stat in sorted(range(1, 1000), key=lambda x: (abs(x - now), x)):
        if order(stat) not in seen:
            seen.add(order(stat))
            stats.append(stat)
    values = tuple((x >> 8, x & 255, shown(x) >> 8, shown(x) & 255) for x in stats)
    return (((party, party + 1, BATTLE_MON_SPEED, BATTLE_MON_SPEED + 1), values),)


# A tier made from memory that is a few values by how it is made: cheap, as
# a fixed one of its size -- not after the sweeps, as one whose size is
# known only at the write (`repair`).
PLAYER_SPEED.small = True


# x#SPRITESTATEDATA1_PICTUREID, x#SPRITESTATEDATA2_MOVEMENTBYTE1, _MOVEMENTDELAY
SPRITE_PICTURES = addr("wSpritePlayerStateData1PictureID")
SPRITE_MOVEMENTS = addr("wSpritePlayerStateData2MovementByte1")
SPRITE_DELAYS = addr("wSpritePlayerStateData2MovementDelay")
RANDOM_MOVEMENTS = (0xFE, 0xFF)        # WALK, STAY
# PIKACHU_SPRITE_INDEX: the sprites before it are the map's. Red has no
# follower: every slot after the player's is a map sprite, up to
# NUM_SPRITESTATEDATA_STRUCTS (16).
PIKACHU_SPRITE = 15 if HAS_PIKACHU else 16
# x#SPRITESTATEDATA1_IMAGEINDEX, $FF while the sprite is off the screen; and its
# place: screen y and x, the way it faces, how far it strayed from home (from
# 8) down and right, its map y and x (+ 4).
SPRITE_IMAGE, SPRITE_HIDDEN = addr("wSpritePlayerStateData1ImageIndex"), 0xFF
SPRITE_PLACE = tuple(addr(name) for name in (
    "wSpritePlayerStateData1YPixels", "wSpritePlayerStateData1XPixels",
    "wSpritePlayerStateData1FacingDirection", "wSpritePlayerStateData2YDisplacement",
    "wSpritePlayerStateData2XDisplacement", "wSpritePlayerStateData2MapY",
    "wSpritePlayerStateData2MapX"))
# STRENGTH's boulders (TryPushingBoulder): wStatusFlags1's bit for STRENGTH
# on, the way the player faces (down, up, left, right: 0, 4, 8, 12) and its
# map y and x, and a sprite's movement byte 2 (wMapSpriteData, two bytes a
# sprite from the first after the player's) BOULDER_MOVEMENT_BYTE_2 for a boulder.
STRENGTH_FLAGS, STRENGTH_ON = addr("wStatusFlags1"), 0x01
PLAYER_FACING = addr("wSpritePlayerStateData1FacingDirection")
PLAYER_Y, PLAYER_X = addr("wYCoord"), addr("wXCoord")
MOVEMENT_BYTE_2, BOULDER = addr("wMapSpriteData"), 0x10
SPRITE_MAP_Y, SPRITE_MAP_X = addr("wSpritePlayerStateData2MapY"), addr("wSpritePlayerStateData2MapX")
# Each d-pad button: (bit, the way it faces the player, map y and x a step goes).
D_PAD = {BUTTONS.index("up"): (4, -1, 0), BUTTONS.index("down"): (0, 1, 0),
         BUTTONS.index("left"): (8, 0, -1), BUTTONS.index("right"): (12, 0, 1)}


def NPC_DELAYS(memory) -> tuple:
    """Out of a battle, the movement delay of each NPC that moves at random
    (WALK, or STAY: it turns): drawn at its last step, it says when it
    steps next, and only the step shows it (100,253: the emulator's boy in
    Pewter's museum steps where the video's stays by the player, either
    way he can step). Pikachu follows the player instead."""
    if memory[IN_BATTLE]:
        return ()
    return tuple((SPRITE_DELAYS + 16 * k, range(256)) for k in range(1, PIKACHU_SPRITE)
                 if memory[SPRITE_PICTURES + 16 * k]
                 and memory[SPRITE_MOVEMENTS + 16 * k] in RANDOM_MOVEMENTS)


VERMILION_GYM = 92
LOCKS = (addr("wFirstLockTrashCanIndex"), addr("wSecondLockTrashCanIndex"))
GYM_CANS = 15
LOCKS_OPENED = addr("wEventFlags", 44)      # event flags: bit 1 the first lock opened, bit 0 the second


def TRASH(memory) -> tuple:
    """In Vermilion's gym, the cans hiding its two switches: the first is
    drawn as the player comes in, the second as the first is found
    (439,338: the video's can has the first switch, the emulator's only
    trash). No press reaches either. 225 writes, in the gym only, while a
    lock is shut: the second's alone once the first is open, none once both
    are (448,048: at LT.SURGE, the tier took the budget at every edit)."""
    opened = memory[LOCKS_OPENED]
    if memory[CUR_MAP] != VERMILION_GYM or opened & 1:
        return ()
    return tuple((address, range(GYM_CANS)) for address in LOCKS[1 if opened & 2 else 0:])


TRASH.small = True


REPEL_STEPS, REPEL_SPAN = addr("wRepelRemainingSteps"), 3


def REPEL(memory) -> tuple:
    """While a REPEL works, the steps it has left: shown only as "REPEL's
    effect wore off." (534,152: a step sooner in the emulator than in the
    video, a step the replay took differently long before). Up to
    REPEL_SPAN either side of the emulator's, never 0: at most 7 writes."""
    now = int(memory[REPEL_STEPS])
    if not now:
        return ()
    return ((REPEL_STEPS, range(max(1, now - REPEL_SPAN), now + REPEL_SPAN + 1)),)


REPEL.small = True


ENEMY_SELECTED_MOVE, ENEMY_MOVES = addr("wEnemySelectedMove"), addr("wEnemyMonMoves")


def ENEMY_MOVE(memory) -> tuple:
    """In a battle, the move the enemy picked: shown only once its turn
    runs, by its name (544,967: the video's VULPIX used EMBER, the
    emulator's ROAR; no write of the random bytes near the turn's start
    played further). Each of its other moves: 3 writes at most."""
    if not memory[IN_BATTLE]:
        return ()
    now = memory[ENEMY_SELECTED_MOVE]
    moves = tuple(dict.fromkeys(m for m in (memory[ENEMY_MOVES + k] for k in range(4))
                                if m and m != now))
    return ((ENEMY_SELECTED_MOVE, moves),) if moves else ()


ENEMY_MOVE.small = True


MENU_ITEM_AT, MAX_MENU_ITEM = addr("wCurrentMenuItem"), addr("wMaxMenuItem")
TOP_MENU_ITEM_Y, TOP_MENU_ITEM_X = addr("wTopMenuItemY"), addr("wTopMenuItemX")
UI_LAYOUT_FLAGS = addr("hUILayoutFlags")   # hUILayoutFlags: bit 1, a menu single-spaced
TILE_MAP_AT, TILE_ROWS, TILE_COLS = addr("wTileMap"), 18, 20
FONT_FROM = 0x80                # the font's letters and digits on


def _listed(memory, item: int) -> bool:
    """Whether the screen map has text on the row the cursor of `item` is
    put on, after the cursor's place (`PlaceMenuCursor`)."""
    row = memory[TOP_MENU_ITEM_Y] + item * (1 if memory[UI_LAYOUT_FLAGS] & 2 else 2)
    if row >= TILE_ROWS:
        return False
    at = TILE_MAP_AT + row * TILE_COLS
    return any(memory[at + col] >= FONT_FROM for col in range(memory[TOP_MENU_ITEM_X] + 1, TILE_COLS))


def MENU_ITEM(memory) -> tuple:
    """The open menu's other items, where the cursor is: written at the A
    that picks (897,302: the video's DOWNs to NIDOQUEEN in the party menu,
    the cursor's arrow too small to lose sync; WARTORTLE picked shows 250
    frames on, the switch's "Go!"). Only the items the menu lists: at
    1,037,603 the Safari Zone's start menu's last item was 7, EXIT 6; the
    cursor written to 7, under the box, played on, and the menu opened
    there again where the video's opened on ITEM."""
    top = memory[MAX_MENU_ITEM]
    if not top:
        return ()
    return ((MENU_ITEM_AT, tuple(v for v in range(top + 1)
                                 if v != memory[MENU_ITEM_AT] and _listed(memory, v))),)


MENU_ITEM.small = True


MOVE_MISSED_AT = addr("wMoveMissed")


def MOVE_MISSED(memory) -> tuple:
    """In a battle, whether the move in flight missed: rolled before its
    name shows and shown only after, by its animation not playing (895,287:
    the video's WEEZING used SMOG and missed, the emulator's SLUDGE hit; the
    move written, the hit played 7 frames on, short of MARGIN)."""
    if not memory[IN_BATTLE]:
        return ()
    return ((MOVE_MISSED_AT, (0 if memory[MOVE_MISSED_AT] else 1,)),)


MOVE_MISSED.small = True


# wPlayerSelectedMove, wPlayerMoveListIndex (the slot its PP comes from), wBattleMonMoves
PLAYER_SELECTED_MOVE, PLAYER_MOVE_SLOT = addr("wPlayerSelectedMove"), addr("wPlayerMoveListIndex")
PLAYER_MOVES = addr("wBattleMonMoves")


def PLAYER_MOVE(memory) -> tuple:
    """In a battle, the move the player picked, with its slot: shown only
    once its turn runs, by its name (823,413: the video's PIDGEOTTO used
    FLY, three DOWN taps down the move menu; the labels' held DOWN and
    SELECT picked GUST, 230 frames before, further back than an edit
    reaches). Each of its other moves: 3 writes at most."""
    if not memory[IN_BATTLE]:
        return ()
    now = memory[PLAYER_SELECTED_MOVE]
    moves = tuple((m, k) for k, m in enumerate(memory[PLAYER_MOVES + k] for k in range(4))
                  if m and m != now)
    return (((PLAYER_SELECTED_MOVE, PLAYER_MOVE_SLOT), moves),) if moves else ()


PLAYER_MOVE.small = True


HP_SPAN = 3


def ENEMY_HP_NOW(memory) -> tuple:
    """In a battle, the enemy's HP (its low byte, the high kept) HP_SPAN
    either side of the emulator's, from 1 to its max: a damage the game
    worked out further back than the leads reach shows only as the HP
    (594,942: WEEPINBELL hurt by the burn to 32 in the video, 33 in the
    emulator -- EMBER's 29, 850 frames back, was 30)."""
    if not memory[IN_BATTLE]:
        return ()
    hp = memory[ENEMY_HP] << 8 | memory[ENEMY_HP + 1]
    top = memory[ENEMY_MAX_HP] << 8 | memory[ENEMY_MAX_HP + 1]
    if not hp:
        return ()
    values = tuple(v & 0xFF for v in range(max(1, hp - HP_SPAN), min(top, hp + HP_SPAN) + 1)
                   if v != hp and v >> 8 == hp >> 8)
    return ((ENEMY_HP + 1, values),) if values else ()
ENEMY_HP_NOW.small = True


SLEEP_TURNS = 7    # a status's low 3 bits: the turns of sleep left


def SLEEP(memory) -> tuple:
    """In a battle, the turns of sleep left of each side asleep
    (wBattleMonStatus, wEnemyMonStatus), every other count: drawn as it
    fell asleep, it shows only as it wakes (594,942: "CHARMELEON woke
    up!" in the video at 595,033, a turn later in the emulator)."""
    if not memory[IN_BATTLE]:
        return ()
    out = []
    for address in (BATTLE_MON_STATUS, STATUSES[0]):
        status = memory[address]
        if status & SLEEP_TURNS:
            out.append((address, tuple((status & ~SLEEP_TURNS) | n for n in range(1, SLEEP_TURNS + 1)
                                       if n != status & SLEEP_TURNS)))
    return tuple(out)
SLEEP.small = True


ATTACKS_LEFT = 4   # a multi-turn move's further turns the game draws at most
# (w(Player|Enemy)BattleStatus1, w(Player|Enemy)NumAttacksLeft); THRASHING_ABOUT, USING_TRAPPING_MOVE
MULTI_TURN = ((addr("wPlayerBattleStatus1"), addr("wPlayerNumAttacksLeft")),
              (addr("wEnemyBattleStatus1"), addr("wEnemyNumAttacksLeft")))
MULTI_TURN_BITS = 1 << 1 | 1 << 5
# ATTACKING_MULTIPLE_TIMES, and w(Player|Enemy)NumHits: its hits in all, by side.
MULTI_HIT_BIT = 1 << 2
NUM_HITS = (addr("wPlayerNumHits"), addr("wEnemyNumHits"))


def TRAPPING(memory) -> tuple:
    """In a battle, the attacks left of each side using a multi-turn move
    (THRASH, WRAP ...), every other count to ATTACKS_LEFT: drawn as the
    move began, it shows only as the move ends (595,976: "Enemy
    WEEPINBELL's attack continues!" in the video, the emulator's player
    back at the move menu). And of a side hitting more than once (FURY
    SWIPES ...), the hits left with its hits in all, which "Hit N times!"
    reads, the hits done kept (783,047: 4 in the video, 3 in the emulator)."""
    if not memory[IN_BATTLE]:
        return ()
    out = []
    for (status, left), hits in zip(MULTI_TURN, NUM_HITS):
        if memory[status] & MULTI_HIT_BIT:
            done = max(int(memory[hits]) - int(memory[left]), 0)
            out.append(((left, hits), tuple((n, done + n) for n in range(ATTACKS_LEFT + 1)
                                            if n != memory[left])))
        elif memory[status] & MULTI_TURN_BITS:
            out.append((left, tuple(n for n in range(ATTACKS_LEFT + 1) if n != memory[left])))
    return tuple(out)
TRAPPING.small = True


# w(Player|Enemy)BattleStatus1's CONFUSED bit, w(Player|Enemy)ConfusedCounter
# by side; the game draws 2 to CONFUSED_TURNS turns, counting down each.
CONFUSION = ((addr("wPlayerBattleStatus1"), addr("wPlayerConfusedCounter")),
             (addr("wEnemyBattleStatus1"), addr("wEnemyConfusedCounter")))
CONFUSED_BIT, CONFUSED_TURNS = 1 << 7, 5


def CONFUSED(memory) -> tuple:
    """In a battle, the turns of confusion left of each confused side,
    every other count from 1 to CONFUSED_TURNS: drawn as it was confused,
    it shows only as it ends (880,576: "PIKACHU is confused!" in the video,
    the emulator's counter at 1, "confused no more!" due)."""
    if not memory[IN_BATTLE]:
        return ()
    return tuple((left, tuple(n for n in range(1, CONFUSED_TURNS + 1) if n != memory[left]))
                 for status, left in CONFUSION if memory[status] & CONFUSED_BIT)
CONFUSED.small = True


# w(Player|Enemy)DisabledMove by side: the move's slot in the high nibble,
# the turns left in the low; the game draws 1 to DISABLED_TURNS.
DISABLE, DISABLED_TURNS = (addr("wPlayerDisabledMove"), addr("wEnemyDisabledMove")), 8


def DISABLED(memory) -> tuple:
    """In a battle, the turns a side's disabled move has left, every other
    count from 1 to DISABLED_TURNS, its slot kept: drawn as it was
    disabled, it shows only as it ends (883,877: "WARTORTLE's disabled no
    more!" in the video, 3 turns left in the emulator)."""
    if not memory[IN_BATTLE]:
        return ()
    return tuple((at, tuple((memory[at] & 0xF0) | n for n in range(1, DISABLED_TURNS + 1)
                            if n != memory[at] & 0x0F))
                 for at in DISABLE if memory[at] & 0xF0)
DISABLED.small = True


# Yellow only: Red has no Pikachu following the player, and no `pikachu` tier.
if HAS_PIKACHU:
    PIKACHU_HAPPINESS, PIKACHU_MOOD = addr("wPikachuHappiness"), addr("wPikachuMood")
# The bands GetPikaPicAnimationScriptIndex reads them in.
HAPPINESS_BANDS = ((0, 50), (51, 100), (101, 130), (131, 160), (161, 200), (201, 250), (251, 255))
MOOD_BANDS = ((0, 40), (41, 127), (128, 128), (129, 210), (211, 255))


def PIKACHU(memory) -> tuple:
    """Pikachu's happiness and mood: shown only by how it reacts when talked
    to (52,257: bored at 95, where the video's blinks), which depends on
    the band each is in. For each band, the value in it nearest the
    emulator's: 35 writes in all."""
    def nearest(value, bands):
        return tuple(min(max(int(value), lo), hi) for lo, hi in bands)

    return ((PIKACHU_HAPPINESS, nearest(memory[PIKACHU_HAPPINESS], HAPPINESS_BANDS)),
            (PIKACHU_MOOD, nearest(memory[PIKACHU_MOOD], MOOD_BANDS)))


class Shown:
    """What the video's screens show near a loss of the party and the bag,
    as one write.
    After grinding the video cut out, no button reaches the levels the video
    went on with (57,250: "Go! PIKACHU!" at :L9 26/26, the emulator's :L6
    20/20), nor the EXP and stat experience its next level-up shows (60,441:
    :L10 25/28, ATTACK 18 and SPEED 25, where the emulator's never grows).
    `look(lost)` keeps each box `read(frame)` and each level-up window
    `stats(frame)` reads the same on two frames running, from `BEFORE`
    frames before the loss to `AFTER` after. Called with the emulator's
    memory, the tier is the writes for the member of the first box's name,
    switched first to the slot a battle sends out first where a cut moved
    it there (126,547; `poke.party.switch_writes`):
    to that box (`poke.party.level_writes`) where it disagrees with the
    emulator; else, where a later box shows a level more, what that
    level-up needs (`poke.party.levelup_writes`). And the items the fullest
    bag list `bag(frame)` reads, first in the bag, where it does not start
    with them (65,192: POKé BALLs bought in a cut; `poke.party.bag_writes`). And each member the fullest party menu
    `party(frame)` lists, where the emulator's of that slot disagrees, the
    members first switched to the menu's order where a cut changed it
    (128,784) but for the one a battle has out. And
    the member a level-up window's text `grew(frame)` names, at that level
    already, the DVs that give the window's stats where its are not them
    (`poke.party.window_writes`). And the money the first box `money(frame)`
    reads shows (`poke.party.money_writes`). And the moves, in order, of
    the member the first battle menu `moves(frame)` lists them for
    (`poke.party.moves_writes`). And the slot the first party menu's cursor
    `cursor(frame)` is on, where the menu opens (414,683: on IVYSAUR, first
    after a cut's switches, the emulator's on the fifth)."""

    # AFTER: a trainer battle's first box comes 660 frames after the loss
    # its lead's level makes (107,139: the transition the level picks).
    BEFORE, AFTER, STEP = 60, 900, 2
    # BAG_AFTER: where no bag list shows by AFTER, the first that does up to
    # this far on (1,123,515: the Super Rod guru's "no room", the video's
    # next list 1,185 frames on -- HM03, HM04 and TM06 put away in a cut).
    BAG_AFTER = 2400

    def __init__(self, video, read, rom: bytes, symbols, stats=None, bag=None, party=None,
                 grew=None, money=None, moves=None, cursor=None, box=None):
        self.video, self.read, self.stats, self.rom, self.symbols = video, read, stats, rom, symbols
        self.bag, self.party, self.grew, self.money = bag, party, grew, money
        # box(frame): the text box is the PC's over the items in its box --
        # a list it shows is not the bag (1,177,512).
        self.box = box
        self.moneys: list[int] = []
        self.moves, self.movesets = moves, []
        self.cursor, self.cursors = cursor, []
        self.boxes: list[dict] = []
        self.windows: list[dict] = []
        self.bags: list[list] = []
        self.later: list[list] = []             # bag lists past AFTER, BAG_AFTER at most
        self.boxed: list[list] = []             # the PC box's lists near the loss
        self.menus: list[list] = []
        self.texts: list[tuple] = []
        self.grown: list[tuple] = []            # (name, level, window) shown together

    @property
    def shown(self):
        return self.boxes[0] if self.boxes else None

    def look(self, lost: int) -> None:
        self.boxes, self.windows, self.bags, self.menus, self.texts, self.grown = [], [], [], [], [], []
        self.moneys, self.movesets, self.cursors, self.later = [], [], [], []
        previous = {"box": None, "window": None, "bag": None, "menu": None, "grew": None,
                    "money": None, "moves": None, "cursor": None}
        boxed = []                  # lists shown under the PC's box prompt
        for v in range(max(lost - self.BEFORE, 0), min(lost + self.AFTER, len(self.video)),
                       self.STEP):
            try:
                frame = self.video[v]
            except IndexError:            # before the window the run judges
                continue
            stable = {}
            for kind, reader, kept in (("box", self.read, self.boxes),
                                       ("window", self.stats, self.windows),
                                       ("bag", self.bag, self.bags),
                                       ("menu", self.party, self.menus),
                                       ("grew", self.grew, self.texts),
                                       ("money", self.money, self.moneys),
                                       ("moves", self.moves, self.movesets),
                                       ("cursor", self.cursor, self.cursors)):
                got = reader(frame) if reader is not None else None
                stable[kind] = got if got is not None and got == previous[kind] else None
                if stable[kind] is not None and (not kept or kept[-1] != got):
                    kept.append(got)
                previous[kind] = got
            if (self.box is not None and previous["bag"] is not None and self.box(frame)
                    and (not boxed or boxed[-1] != previous["bag"])):
                boxed.append(previous["bag"])
            if stable["window"] and stable["grew"]:
                together = (*stable["grew"], stable["window"])
                if together not in self.grown:
                    self.grown.append(together)
        # The box's list, where the prompt is blank too: not the bag. The
        # box's, written to the box (only those near the loss).
        self.bags = [got for got in self.bags if got not in boxed]
        self.boxed = list(boxed)
        if self.bag is None or self.bags:
            return
        last = None
        end = len(self.video)
        for v in range(min(lost + self.AFTER, end), min(lost + self.BAG_AFTER, end), self.STEP):
            try:
                frame = self.video[v]
                got = self.bag(frame)
            except IndexError:
                continue
            if got is not None and self.box is not None and self.box(frame):
                boxed.append(got)       # filtered out below, not written
            if got is not None and got == last and (not self.later or self.later[-1] != got):
                self.later.append(got)
            elif got is None and self.later and last is None:
                break                   # the list closed: the first one is enough
            last = got
        self.later = [got for got in self.later if got not in boxed]

    def __call__(self, memory) -> tuple:
        from poke.party import bag_writes, money_writes, moves_writes

        writes = self._party(memory) + self._menu(memory) + self._grown(memory)
        if self.movesets:
            name, moves = self.movesets[0][:2]
            named = self._named(memory, name)
            if len(named) == 1:
                writes += moves_writes(memory, self.rom, self.symbols, named[0], moves)
        if self.moneys:
            writes += money_writes(memory, self.symbols, self.moneys[0])
        saved = self.symbols["wPartyAndBillsPCSavedMenuItem"][1]
        if self.cursors and int(memory[saved]) != self.cursors[0]:
            writes += [(saved, self.cursors[0])]
        if self.boxed:
            writes += bag_writes(memory, self.rom, self.symbols, self._bag(self.boxed), box=True)
        if self.bags:
            bag = bag_writes(memory, self.rom, self.symbols, self._bag())
            writes += bag + self._scroll(_After(memory, bag))
        elif self.later:
            # Shown after the loss: what it lists the emulator does not hold
            # yet comes after it (the guru's SUPER ROD), left out.
            from poke.party import items_by_name

            ids = items_by_name(self.rom, self.symbols)
            count, at = self.symbols["wNumBagItems"][1], self.symbols["wBagItems"][1]
            held = {int(memory[at + 2 * i]) for i in range(min(int(memory[count]), 20))}
            items = [(n, q) for n, q in self._bag(self.later) if n == "CANCEL" or ids.get(n) in held]
            writes += bag_writes(memory, self.rom, self.symbols, items)
        return tuple((a, (v,)) for a, v in writes)

    def _scroll(self, memory) -> list:
        # The list scroll the bag opens on: where its first screen's first
        # item is in it (1,058,953: the emulator's 14, left from an 18-item
        # list scrolled to its end, drew the bag's four as three and CANCEL;
        # the video's player had used the bag since, where a write stood in).
        from poke.party import items_by_name

        names = [name for name, _ in self.bags[0] if name != "CANCEL"]
        if not names:
            return []
        ids = items_by_name(self.rom, self.symbols)
        count, at = self.symbols["wNumBagItems"][1], self.symbols["wBagItems"][1]
        held = [int(memory[at + 2 * i]) for i in range(min(int(memory[count]), 20))]
        kinds = [ids.get(name) for name in names]
        top = next((k for k in range(len(held) - len(kinds) + 1)
                    if held[k:k + len(kinds)] == kinds), None)
        scroll = self.symbols["wListScrollOffset"][1]
        return [] if top is None or int(memory[scroll]) == top else [(scroll, top)]

    def _menu(self, memory) -> list:
        # Each member the fullest party menu lists where the emulator's of
        # that slot and name disagrees (81,221: a PIDGEY caught at :L6, the
        # emulator's at :L8).
        from collections import Counter

        from poke.party import (MON_BYTES, MONS_PER_BOX, STATUS, deposit_writes, evolutions, evolve_writes,
                                level_writes, species_by_name, species_name, switch_writes,
                                withdraw_writes)

        if not self.menus:
            return []
        mon = self.symbols["wPartyMon1"][1]
        count = min(int(memory[self.symbols["wPartyCount"][1]]), 6)
        listed = max(self.menus, key=len)[:count]
        # 128,784: PIDGEY second, NIDORAN♀ third where the emulator's has
        # them the other way round -- the video switched them in a cut. The
        # members the menu lists, all of them, go in its order -- but for the
        # one a battle has out, which stays where the battle has it. 243,507:
        # a menu of four where the emulator's party has six -- the video put
        # MAGIKARP and PARAS in the PC in a cut. The ones it leaves out go to
        # the box after them, as the PC's DEPOSIT does.
        wanted, switched, nicks = [shown["name"] for shown in listed], [], self._nicks(memory)
        sent = int(memory[self.symbols["wPlayerMonNumber"][1]])
        fixed = (memory[self.symbols["wIsInBattle"][1]]
                 and not memory[self.symbols["wFirstMonsNotOutYet"][1]] and sent < count)
        # 462,994: WARTORTLE :L25 in the menu where the emulator's has
        # SQUIRTLE :L10 -- it evolved in a cut. A member called by its
        # species' name evolves to a species the menu lists and it lacks,
        # as the game evolves it (the member a battle has out stays).
        ids = species_by_name(self.rom, self.symbols)
        for name in (Counter(wanted) - Counter(nicks)).elements():
            spare = Counter(nicks) - Counter(wanted)
            into = ids.get(name)
            for k, nick in enumerate(nicks):
                at = mon + MON_BYTES * k
                if (into and spare[nick] and not (fixed and k == sent)
                        and nick == species_name(self.rom, self.symbols, int(memory[at]))
                        and into in evolutions(self.rom, self.symbols, int(memory[at]))):
                    writes = evolve_writes(memory, self.rom, self.symbols, k, into)
                    switched, memory = switched + writes, _After(memory, writes)
                    nicks = self._nicks(memory)
                    break
        # 1,319,080: ARTICUNO in the menu where the emulator's party has
        # PIDGEOT and its box ARTICUNO -- the video swapped them at a PC in
        # a cut. A member the menu leaves out goes to the box, as DEPOSIT
        # does, and the box's member the menu lists comes to the party, as
        # WITHDRAW does (the member a battle has out stays).
        for name in (Counter(wanted) - Counter(nicks)).elements():
            spare = Counter(nicks) - Counter(wanted)
            left = [k for k, nick in enumerate(nicks) if spare[nick] and not (fixed and k == sent)]
            boxed = self._boxed(memory)
            last = len(nicks) - 1
            if (not left or name not in boxed or len(boxed) >= MONS_PER_BOX
                    or (fixed and sent == last)):
                continue
            writes = switch_writes(memory, self.symbols, left[-1], last) if left[-1] != last else []
            switched, memory = switched + writes, _After(memory, writes)
            writes = deposit_writes(memory, self.symbols, last)
            switched, memory = switched + writes, _After(memory, writes)
            writes = withdraw_writes(memory, self.rom, self.symbols, boxed.index(name))
            switched, memory = switched + writes, _After(memory, writes)
            nicks = self._nicks(memory)
        if (wanted and not Counter(wanted) - Counter(nicks)
                and not (fixed and (sent >= len(wanted) or wanted[sent] != nicks[sent]))):
            for k, name in enumerate(wanted):
                j = self._nicks(memory).index(name, k)
                if j != k:
                    writes = switch_writes(memory, self.symbols, k, j)
                    switched, memory = switched + writes, _After(memory, writes)
            if len(wanted) < count:
                writes = deposit_writes(memory, self.symbols, len(wanted))
                switched, memory = switched + writes, _After(memory, writes)
        out = []
        for k, (shown, name) in enumerate(zip(listed, self._nicks(memory))):
            at = mon + MON_BYTES * k
            held = (int(memory[at + 33]), int(memory[at + 1]) << 8 | int(memory[at + 2]),
                    int(memory[at + 34]) << 8 | int(memory[at + 35]))
            # 1,319,080: ARTICUNO withdrawn PAR (a box keeps the status it
            # was caught with) where the menu lists none -- healed in a cut.
            # A menu with HP lists the status; the member a battle has out
            # keeps the battle's.
            if name == shown["name"] and shown["hp"] is not None and not (fixed and k == sent):
                status = int(memory[at + 4])
                want = STATUS.get(shown["status"] or "", 0)
                if (STATUS["SLP"] if status & STATUS["SLP"] else status & ~STATUS["SLP"]) != want:
                    out.append((at + 4, want))
            # 255,082: PIKACHU :L21 in the menu after the battle the video
            # shows it grow to :L21 in. The game makes that level-up.
            if (name, shown["level"]) in self.texts and held[0] == shown["level"] - 1:
                continue
            # 414,683: a TM's menu shows no HP; the level is what it shows.
            if name == shown["name"] and held[:1 if shown["hp"] is None else 3] != (
                    shown["level"], shown["hp"], shown["max_hp"])[:1 if shown["hp"] is None else 3]:
                out += level_writes(memory, self.rom, self.symbols, k, shown["level"],
                                    shown["hp"], shown["max_hp"])
        return list(dict(switched + out).items())

    def _bag(self, bags=None) -> list:
        # The fullest list: one is drawn top to bottom over a few frames.
        # And the screens a list scrolled down after it, each joined where
        # it overlaps what came before (665,911: after a cut, the first
        # screen as the emulator's bag, OLD AMBER three screens down where
        # the emulator's has a POKé BALL).
        bags = self.bags if bags is None else bags
        first = max(range(len(bags)), key=lambda i: len(bags[i]))
        joined = list(bags[first])
        for screen in bags[first + 1:]:
            if not screen or len(screen) > len(joined):
                break
            overlap = next((o for o in range(len(screen) - 1, 0, -1)
                            if joined[-o:] == list(screen[:o])), 0)
            if not overlap:
                if any(joined[i:i + len(screen)] == list(screen)
                       for i in range(len(joined) - len(screen) + 1)):
                    continue        # scrolled back up
                break
            joined += screen[overlap:]
        return joined

    def _nicks(self, memory) -> list[str]:
        from poke.party import NAME_BYTES, _decode

        nicks = self.symbols["wPartyMonNicks"][1]
        return [_decode(bytes(int(memory[nicks + NAME_BYTES * k + i]) for i in range(NAME_BYTES)))
                for k in range(min(int(memory[self.symbols["wPartyCount"][1]]), 6))]

    def _boxed(self, memory) -> list[str]:
        from poke.party import MONS_PER_BOX, NAME_BYTES, _decode

        nicks = self.symbols["wBoxMonNicks"][1]
        return [_decode(bytes(int(memory[nicks + NAME_BYTES * k + i]) for i in range(NAME_BYTES)))
                for k in range(min(int(memory[self.symbols["wBoxCount"][1]]), MONS_PER_BOX))]

    def _named(self, memory, name: str) -> list[int]:
        return [k for k, nick in enumerate(self._nicks(memory)) if nick == name]

    def _grown(self, memory) -> list:
        # The member a level-up window names, not always the one out
        # (85,864: NIDORAN♀ under PIKACHU's box), where it has grown; and
        # where it is a level short with too little EXP to grow, what the
        # level-up needs (263,993: "BULBASAUR grew to level 16!" under
        # NIDORINA's box, the emulator's 37 EXP short), its max HP the one a
        # menu lists, if any -- but for the box's member a later box shows
        # grown, which `_party` gives.
        from poke.party import MON_BYTES, _base, _exp, levelup_writes, window_writes

        out = []
        for name, level, window in self.grown:
            named = self._named(memory, name)
            at = self.symbols["wPartyMon1"][1] + MON_BYTES * named[0] if len(named) == 1 else None
            if at is None:
                continue
            if int(memory[at + 33]) == level:
                out += window_writes(memory, self.rom, self.symbols, named[0], window)
            elif int(memory[at + 33]) == level - 1 and not (
                    self.boxes and self.boxes[0]["name"] == name
                    and any(b["name"] == name and b["level"] == level for b in self.boxes[1:])):
                exp = int(memory[at + 14]) << 16 | int(memory[at + 15]) << 8 | int(memory[at + 16])
                if exp < _exp(_base(self.rom, self.symbols, int(memory[at]))[19], level):
                    listed = [m["max_hp"] for menu in self.menus for m in menu
                              if m["name"] == name and m["level"] == level
                              and m["max_hp"] is not None]
                    out += levelup_writes(memory, self.rom, self.symbols, named[0], level,
                                          listed[0] if listed else None, window)
        return out

    def _party(self, memory) -> list:
        from poke.party import (MON_BYTES, _base, _exp, level_writes, levelup_writes,
                                switch_writes)

        if not self.boxes:
            return []
        first = self.boxes[0]
        mon = self.symbols["wPartyMon1"][1]
        named = self._named(memory, first["name"])
        if len(named) != 1:
            return []
        slot, switched = named[0], []
        # 126,547: "Go! PIKACHU!" where the emulator's NIDORAN♀ leads -- the
        # video put PIKACHU first in a cut. A battle sends out the first
        # member with HP; until it has, the box's member goes there.
        lead = next((k for k in range(min(int(memory[self.symbols["wPartyCount"][1]]), 6))
                     if int(memory[mon + MON_BYTES * k + 1]) or int(memory[mon + MON_BYTES * k + 2])),
                    slot)
        if lead != slot and (not memory[self.symbols["wIsInBattle"][1]]
                             or memory[self.symbols["wFirstMonsNotOutYet"][1]]):
            switched = switch_writes(memory, self.symbols, lead, slot)
            memory, slot = _After(memory, switched), lead
        at = mon + MON_BYTES * slot
        level = int(memory[at + 33])
        if (level, int(memory[at + 1]) << 8 | int(memory[at + 2]),
                int(memory[at + 34]) << 8 | int(memory[at + 35])) != (
                first["level"], first["hp"], first["max_hp"]):
            writes = level_writes(memory, self.rom, self.symbols, slot, first["level"],
                                  first["hp"], first["max_hp"])
        else:
            grown = [b for b in self.boxes[1:] if b["name"] == first["name"]
                     and b["level"] == level + 1]
            writes = levelup_writes(memory, self.rom, self.symbols, slot, level + 1,
                                    grown[0]["max_hp"],
                                    self.windows[0] if self.windows else None) if grown else []
            # Not grown where the emulator's EXP has passed the next level:
            # its EXP to the most the box's level holds (950,966: VENUSAUR
            # "gained 667 EXP. Points!", its box :L32 on; the emulator's,
            # its EXP written further on, grew to L33).
            exp = int(memory[at + 14]) << 16 | int(memory[at + 15]) << 8 | int(memory[at + 16])
            if not grown and exp >= _exp(_base(self.rom, self.symbols, int(memory[at]))[19],
                                         level + 1):
                writes = level_writes(memory, self.rom, self.symbols, slot, level,
                                      first["hp"], first["max_hp"])
        return list(dict(switched + list(writes)).items())


class _After:
    """Memory as it reads once `writes` are made."""

    def __init__(self, memory, writes):
        self.memory, self.writes = memory, dict(writes)

    def __getitem__(self, address):
        return self.writes.get(address, self.memory[address])


TIERS = {"tile": TILE_ANIMATION, "menu": MENU_CURSOR, "badges": BADGES, "random": RANDOM,
         "shift": TIMING,
         "dvs": PARTY_DVS, "enemy": ENEMY_STATS, "enemydvs": ENEMY_DVS, "pikachu": PIKACHU,
         "speed": PLAYER_SPEED, "trash": TRASH, "repel": REPEL,
         "enemymove": ENEMY_MOVE, "missed": MOVE_MISSED, "item": MENU_ITEM, "playermove": PLAYER_MOVE, "enemyhp": ENEMY_HP_NOW, "sleep": SLEEP,
         "trapping": TRAPPING, "confused": CONFUSED, "disabled": DISABLED,
         "npc": NPC_DELAYS,
         # Made in main, from the video and the ROM's font.
         "shown": Shown}
GAME_ONLY_TIERS = ("pikachu",)
if not HAS_PIKACHU:
    del TIERS["pikachu"]     # no Pikachu to read: `parse_tiers` passes the name over
# Frames before the loss a write goes in: just before it, and further back,
# doubling, before what the judge forgives has decided it -- an NPC a tile
# off (22,760: 120 frames); the water's turn, whose counter only a write 60
# to 110 frames back reaches (38,174).
RESYNC_LEADS = (40, 80, 160, 320, 640)
# The random bytes are also written on the frames the game drew a number in,
# the nearest DRAWS within DRAW_SPAN before the loss: the game's own stirring
# undoes a write made earlier (61,714: a miss drawn at 61,663, shown 51
# frames later).
RANDOM_BYTES, DRAW_SPAN, DRAWS = (addr("hRandomAdd"), addr("hRandomSub")), 160, 4
# ... and on those nearest where the difference that ran into the loss began
# (`onset`): NPCs that walked off on the draws just after the player came in
# stood in the way 900 frames later (70,174), the judge forgiving them till
# then. The beam edits the presses there too.
ONSET_BEFORE, ONSET_AFTER = 30, 90
# The damage is also written right after the game worked it out, the
# WORKED nearest times before the loss, alone: a write before is worked
# over, one after it is taken comes too late, and the gap can miss every
# lead (118,739: DOUBLE KICK's worked out 400 frames before ONIX fainted
# where the video's holds on, and the budget ran out at lead 80).
WORKED = 2
# On a draw where no value of the random bytes plays further, one of each
# kind of what the values do to the sprites OUTCOME frames on (where each
# NPC is and faces: wSpriteStateData1 and 2), KINDS at most, goes to the
# narrow beam: at 73,829 a trainer turned to face the player on one draw,
# and only an A after a value that keeps it facing away reached the sign.
OUTCOME, KINDS, SPRITES = 12, 6, range(addr("wSpriteDataStart"), addr("wSpriteDataEnd"))
# ... and, in a battle, what they do to each side's status: wEnemyMonStatus,
# wBattleMonStatus, w(Player|Enemy)BattleStatus1-3 (219,161: THUNDERSHOCK's
# paralysis, the sprites the same either way).
STATUSES = tuple(addr(name) for name in (
    "wEnemyMonStatus", "wBattleMonStatus", "wPlayerBattleStatus1", "wPlayerBattleStatus2",
    "wPlayerBattleStatus3", "wEnemyBattleStatus1", "wEnemyBattleStatus2", "wEnemyBattleStatus3"))
# A side effect leaves one of them, or a disabled move: DISABLE's slot is
# drawn after the turn's damage (1,190,216: GRIMER's DISABLE took the video's
# WATER GUN, the emulator's SURF).
SIDE_EFFECTS = STATUSES + DISABLE
# A kind that plays no further is also tried with the press that made its
# draw (one starting on the draw's frame, or the frame before) moved by every
# frame up to LEAD each way, the number the draw read kept on it (DRAW): the
# video's player pressed it when the screen does not show (219,161: the A on
# "It's super effective!" that rolls the paralysis came 38 frames before the
# labels', which the IDM put where the shake shows).
LEAD = 64
NEAR = 0.005        # within a sprite of the video (1 - rng_sync.STRICT_SHARE)
GAP = 120           # near frames in a row that end a difference: a talk's box hides
                    # sprites (83 frames at 69,954)
ONSET_BACK = 3000   # frames before a loss looked through for where it began


def onset(search: "Search", lost: int, since: int | None = None) -> int | None:
    """Where the difference from the video that ran into the loss at `lost`
    began, on the recorded path: the first frame more than NEAR from the
    video after the last GAP frames in a row within it, or after `since`;
    None when the frames before the loss are near."""
    first, near = None, 0
    for v in range(lost - 1, max(lost - ONSET_BACK, search.judge_from, since or 0) - 1, -1):
        cost = search.base_cost.get(v)
        if cost is None:
            continue
        if cost > NEAR:
            first, near = v, 0
        else:
            near += 1
            if near >= GAP:
                break
    return first
PARTIAL_TIES = 32   # writes a tier ties furthest short of MARGIN, played for nearness
SOONER = 2          # sets that lose sync sooner, more of the frames before in sync, given writes
TIED = 24           # sets that lose sync where the labels do, given the small tiers' writes
SHALLOW = 8         # writes short of the margin given one beam round each before the deep beams
SCROLL_AFTER = 8    # edits nearer the video the d-pad as the video scrolls is tried after
LIKELIER = 6.0      # ... or that the IDM reads this much likelier than the labels (log odds)
# Video frames of further reach between saves of a run's labels: one the
# watchdog stops keeps all but these.
SAVE_EVERY = 2000
# CPU-s for the narrow beam before the resyncs: 9 in 10 of its finds took
# under 330, the blackboard at 34,712 took 424.
NARROW_FIRST = 600
# CPU-s the taps get at most while the resyncs wait (half of what is left,
# no more): at 835,538 they used 1,919 of 2,400 and found nothing; the
# slowest find of theirs, 372,194's 20 DOWNs, took 679 with its beam.
TAPPED_FIRST = 900
# ... and the tiers read from the video, tried alone before the beam, theirs.
READ_FIRST = 300
PICKS = 4           # the labels' last A presses the open menu's item is written at
# ... and at most this for small writes after edits the beam found nearer
# the video but no further (52,257: an A, then Pikachu's happiness).
NEARER_FIRST = 300
IN_PROCESS = 1000   # tiers this small are searched here, larger ones on workers
WHOLE_MAX = 65_536  # ... and swept whole only up to this many combinations


def frame_cost(share: float, text: int | None) -> float:
    """How far a frame is from the video: the share of it that differs,
    and, where its text does (a letter, a cursor), as much again as a frame
    just out of sync on its share -- at 137,123 the cursor on the wrong
    POKéMON is 0.2 % of the screen."""
    return 1.0 - share + (1.0 - SYNC_SHARE if text is not None and text >= TEXT_LIMIT else 0.0)


def forgiven(search: "Search", lost: int, back: int) -> int | None:
    """The first frame out of sync on the recorded path within `back`
    frames before `lost` -- in a run the judge forgave; None if there is
    none. The first, not the last run's: at 137,123 two frames are off at
    137,119, the cursor's 11 at 136,972."""
    return min((v for v in search.unsynced if lost - back <= v < lost), default=None)


def went_off(search: "Search", lost: int, back: int) -> int | None:
    """Where the recorded path's last run out of sync within `back` frames
    before `lost` began -- a run the judge forgave; None if there is none.
    The last, not the first: the one nearest the loss (474,004, the CUT
    text 17 frames too long, 49 frames before the loss)."""
    v = max((u for u in search.unsynced if lost - back <= u < lost), default=None)
    while v is not None and v - 1 in search.unsynced and v - 1 >= lost - back:
        v -= 1
    return v


def children_cpu() -> float:
    """CPU-s used by this process's finished children: a sweep's workers."""
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime + used.ru_stime


def latest(snapshots: list[tuple[int, tuple]], frame: int):
    """The last snapshot taken before video frame `frame` was pressed."""
    usable = [s for s in snapshots if s[0] <= frame]
    return usable[-1] if usable else snapshots[0]


def patch(base: np.ndarray, edited: np.ndarray) -> tuple[tuple[int, np.ndarray], int | None]:
    """`edited` as a change to `base`: ((first frame it differs on, its
    frames from there to the last that differs), that last frame -- None
    where it does not differ). What a set is handed to a worker as: a
    round's few hundred whole labels would be gigabytes."""
    differ = np.flatnonzero(edited != base)
    if not differ.size:
        return (0, edited[:0].copy()), None
    lo, hi = int(differ[0]), int(differ[-1])
    return (lo, edited[lo:hi + 1].copy()), hi


def patched(base: np.ndarray, change: tuple[int, np.ndarray]) -> np.ndarray:
    lo, values = change
    out = base.copy()
    out[lo:lo + len(values)] = values
    return out


class Search:
    def __init__(self, replayer: Replayer, start: tuple, limit: int, run: int = RUN,
                 judge_from: int = 0, clock=time.process_time):
        self.rep, self.limit, self.run = replayer, limit, run
        # CPU time, and the time a stuck point's search must end by (None: no
        # limit). The CPU time counts `charged`: what a `ReachPool`'s workers,
        # which live on, spent playing this search's sets -- as a sweep's
        # finished workers are counted -- so a phase that sets the deadline
        # back after it does not give their CPU back too.
        self.charged = 0.0
        self.clock, self.deadline = (lambda: clock() + self.charged), None
        # State writes committed so far, and those of the furthest labels.
        self.writes: dict[int, tuple] = {}
        self.best_writes: dict[int, tuple] = {}
        # Frames before this are played but not judged: from power-on, the
        # boot screens of PyBoy and the capture emulator differ for ~50
        # frames whatever is pressed.
        self.judge_from = judge_from
        self.snapshots = [(self._next(), start)]
        self.played = 0
        # Where `reaches` plays its sets: a `ReachPool`'s workers, or here.
        self.pool = None
        # The recorded path's state after each frame (`Replayer.state_key`):
        # a candidate whose state equals it again will play exactly as it
        # did, so its reach is the path's.
        self.keys: dict[int, bytes] = {}
        # ... and how far each of its frames was from the video (`frame_cost`).
        self.base_cost: dict[int, float] = {}
        # ... and which were out of sync, the judge forgiving all before the loss.
        self.unsynced: set[int] = set()
        # ... and which of those on their text alone (a cursor, a letter), the
        # rest of the screen the video's.
        self.text_only: set[int] = set()
        # ... and which were in sync on the text check's slack alone: text the
        # video showed some frames before or after, not on the frame.
        self.slacked: set[int] = set()
        self.last_cost = 0.0
        # ... and the part of it before the loss a replay was measured against.
        self.last_before = 0.0
        # ... and its frames out of sync before it lost sync.
        self.last_off = 0
        # ... and those in sync on the slack alone (`slacked`).
        self.last_slack = 0
        # Video frames the recorded path drew a random number on.
        self.draws: set[int] = set()
        # ... and those the wild-encounter check drew on.
        self.checks: set[int] = set()
        # ... and worked a move's damage out on (wDamage changed).
        self.worked: set[int] = set()
        # ... of those, the ones it cut the damage down to the HP left on, as
        # a POKéMON fainted (an HP went to 0).
        self.cut: set[int] = set()
        # ... and came into a map on (wCurMap changed).
        self.entered: set[int] = set()
        # ... and met a wild POKéMON on (wIsInBattle went to 1).
        self.met: set[int] = set()
        # The last beam's sets that got nearer the video, or a little
        # further, without reaching MARGIN past the loss: best first.
        self.nearer: list = []
        # ... and those that lost sync sooner, fewer frames out of sync
        # before it than the recorded path had (`beam`).
        self.sooner: list = []
        # ... and those that lost sync where the labels did, no nearer.
        self.tied: list = []
        # ... and the nearest of all that got nearer the video, nearest first.
        self.closer: list = []
        # ... and each round's furthest past the loss, short of MARGIN: the
        # furthest first.
        self.further: list = []
        # ... and those that lost sync sooner the IDM reads far likelier
        # than the labels, furthest first.
        self.likelier: list = []

    def _next(self) -> int:
        return self.rep.e + self.rep.offset

    def _damage(self) -> int:
        return self._byte(DAMAGE)

    def _hps(self) -> tuple:
        """The enemy's HP and the player's in battle."""
        return tuple(self._byte(a) << 8 | self._byte(a + 1) for a in (ENEMY_HP, BATTLE_HP))

    def _byte(self, address: int) -> int:
        memory = getattr(getattr(self.rep, "pyboy", self.rep), "memory", None)
        return 0 if memory is None else _read(memory, address)

    def play(self, snapshot: tuple, masks: np.ndarray, stop_at: int, record: bool = False,
             rejoin_after: int | None = None, rejoin_reach: int | None = None,
             cost_from: int | None = None, writes: dict | None = None) -> int:
        """Video frame where sync is lost (first of `run` frames out of
        sync), or `stop_at`. With `rejoin_after`, once past that frame and
        before `rejoin_reach`, a state equal to the recorded path's returns
        `rejoin_reach` at once (checked for REJOIN frames). With `cost_from`,
        `last_cost` is how far the frames from there on were from the video,
        the recorded path's figures standing in for frames not replayed, and
        `last_before` the part of it on frames before `rejoin_reach` (the
        loss): the same frames whatever the replay's reach; `last_off` the
        frames from there on out of sync before the replay lost sync, and
        `last_slack` those in sync on the text check's slack alone."""
        self.rep.load(snapshot)
        self.rep.masks = masks
        self.rep.writes = self.writes if writes is None else writes
        keyed = hasattr(self.rep, "state_key")
        bad, first_bad = self.carried(self._next())
        cost, before, started = 0.0, 0.0, False
        carried_off = carried_slack = 0
        until = math.inf if rejoin_reach is None else rejoin_reach
        # Each video frame once, as judged last, as the recorded path's
        # `base_cost` keeps it: where the offset tracker steps back, frames
        # are judged twice (698,562: two steps of 2 frames put 0.3 on the
        # elevator DOWN that picks B4F, and LUCKY turned it down).
        judged: dict[int, tuple[float, bool, bool]] = {}

        def done(v_end: int, rejoined_at: int | None = None, losing: int = 0) -> int:
            total = cost + sum(c for c, _, _ in judged.values())
            near = before + sum(c for u, (c, _, _) in judged.items() if u < until)
            off = sum(o for _, o, _ in judged.values()) + carried_off
            slack = sum(k for _, _, k in judged.values()) + carried_slack
            if rejoined_at is not None:
                total += sum(c for u, c in self.base_cost.items() if u > rejoined_at)
                near += sum(c for u, c in self.base_cost.items() if rejoined_at < u < until)
            self.last_cost, self.last_before, self.last_off = total, near, max(off - losing, 0)
            self.last_slack = slack
            return v_end

        while True:
            if record and self._next() % SNAPSHOT_EVERY == 0 and self._next() > self.snapshots[-1][0]:
                self.snapshots.append((self._next(), self.rep.save()))
            if record:
                now, damage, place = self._next(), self._damage(), self._byte(CUR_MAP)
                fighting = self._byte(IN_BATTLE)
                hps = self._hps()
            out = self.rep.step()
            self.played += 1
            if record and self._damage() != damage:
                self.worked.add(now)
                if any(hp and not after for hp, after in zip(hps, self._hps())):
                    self.cut.add(now)
            if record and self._byte(CUR_MAP) != place:
                self.entered.add(now)
            if record and not fighting and self._byte(IN_BATTLE) == 1:
                self.met.add(now)
            reads = getattr(self.rep, "reads", None)
            if reads:
                reads.clear()
            drawn = getattr(self.rep, "drawn", None)
            if drawn:
                if record:
                    self.draws.update(drawn)
                    # The draw the frame after the damage changed scales it,
                    # and may leave it as it was (137,427: GUST's 15).
                    if now - 1 in self.worked:
                        self.worked.add(now)
                drawn.clear()
            checked = getattr(self.rep, "checked", None)
            if checked:
                if record:
                    self.checks.update(checked)
                checked.clear()
            if out is None:
                if self._next() >= stop_at:
                    return stop_at
                continue
            v, share, text = out
            if v >= stop_at:
                return done(stop_at)
            if share is None:
                # A video frame that did not snap (a battle's flash) is not
                # judged: it neither loses sync nor keeps it.
                if record and keyed:
                    self.keys[v] = self.rep.state_key()
                continue
            if cost_from is not None and v >= cost_from:
                if not started and v > cost_from:
                    cost += sum(self.base_cost.get(u, 0.0) for u in range(cost_from, v))
                    before += sum(self.base_cost.get(u, 0.0)
                                  for u in range(cost_from, int(min(v, until))))
                    carried_off += sum(1 for u in range(cost_from, v) if u in self.unsynced)
                    carried_slack += sum(1 for u in range(cost_from, v) if u in self.slacked)
                started = True
                judged[v] = (frame_cost(share, text), not in_sync(share, text),
                             in_sync(share, text) and bool(getattr(self.rep, "slacked", False)))
            if record:
                self.base_cost[v] = frame_cost(share, text)
                if not in_sync(share, text):
                    self.unsynced.add(v)
                    if share >= SYNC_SHARE:
                        self.text_only.add(v)
                elif getattr(self.rep, "slacked", False):
                    self.slacked.add(v)
                if keyed:
                    self.keys[v] = self.rep.state_key()
            elif (rejoin_after is not None and keyed and rejoin_after < v < rejoin_reach
                  and v - rejoin_after <= REJOIN and (v - rejoin_after) % REJOIN_EVERY == 0
                  and self.keys.get(v) == self.rep.state_key()):
                return done(rejoin_reach, v)
            if not in_sync(share, text) and v >= self.judge_from:
                bad += 1
                first_bad = v if first_bad is None else first_bad
                if bad >= self.run:
                    return done(first_bad, losing=bad)
            else:
                bad, first_bad = 0, None

    def carried(self, start: int) -> tuple[int, int | None]:
        """The frames out of sync in a row on the recorded path just before
        video frame `start`, and the first of them: a replay from a snapshot
        there goes on counting them. At 167,794 a shift put 167,775 to
        167,792 out of sync and two frames in, then the frames after out;
        an A from the snapshot at 167,780 put the frames after in sync, and
        counting 15 out of sync, not 20, it played to 167,833 -- each of
        eight such winners lost at 167,775 when replayed, and took the
        budget."""
        bad, first = 0, None
        for v in range(start - 1, max(start - 4 * self.run, self.judge_from) - 1, -1):
            if v in self.unsynced:
                bad, first = bad + 1, v
            elif v in self.base_cost:
                break
        return bad, first

    def base(self, masks: np.ndarray, frame: int) -> int:
        """Play the current labels from the last snapshot before `frame`,
        keeping snapshots on the way; drop the ones after it first."""
        self.snapshots = [s for s in self.snapshots if s[0] <= frame] or self.snapshots[:1]
        start = self.snapshots[-1][0]
        self.keys = {v: k for v, k in self.keys.items() if v < start}
        self.draws = {v for v in self.draws if v < start}
        self.checks = {v for v in self.checks if v < start}
        self.worked = {v for v in self.worked if v < start}
        self.cut = {v for v in self.cut if v < start}
        self.entered = {v for v in self.entered if v < start}
        self.met = {v for v in self.met if v < start}
        self.base_cost = {v: c for v, c in self.base_cost.items() if v < start}
        self.unsynced = {v for v in self.unsynced if v < start}
        self.text_only = {v for v in self.text_only if v < start}
        self.slacked = {v for v in self.slacked if v < start}
        return self.play(self.snapshots[-1][1], masks, self.limit, record=True)

    def missed_steps(self, masks: np.ndarray, lo: int, lost: int) -> list[tuple[int, int]]:
        """(frame, slot), first frame first: each NPC that moves at random
        (WALK, or STAY: it turns) whose 16x16 patch is NPC_PATCH pixels or
        more off the video's in a run of frames into the loss (gaps of
        SCROLL_GAP at most, from `lo`), and the run's first frame -- `masks`
        replayed from the last snapshot before `lo`."""
        rep = self.rep
        if not hasattr(rep, "frame"):
            return []
        rep.load(latest(self.snapshots, lo)[1])
        rep.masks, rep.writes = masks, self.writes
        memory = getattr(rep, "pyboy", rep).memory
        off: dict[int, list] = {}
        while self._next() < lost:
            out = rep.step()
            if out is None:
                continue
            v, share, _ = out
            if v >= lost:
                break
            if share is None or v < lo:
                continue
            seen, shown = rep.video[v], rep.frame()
            for k in range(1, PIKACHU_SPRITE):
                base = SPRITE_PICTURES + 16 * k
                if not memory[base] or memory[SPRITE_MOVEMENTS + 16 * k] not in RANDOM_MOVEMENTS:
                    continue
                y, x = int(memory[base + 4]) + 4, int(memory[base + 6])
                if not (0 <= y <= 128 and 0 <= x <= 144):
                    continue
                if int((seen[y:y + 16, x:x + 16] != shown[y:y + 16, x:x + 16]).sum()) > NPC_PATCH:
                    run = off.get(k)
                    off[k] = [run[0], v] if run and v - run[1] <= SCROLL_GAP else [v, v]
        return sorted((first, k) for k, (first, last) in off.items() if last >= lost - COST_SPAN)

    def pushes(self, masks: np.ndarray, lo: int, lost: int) -> list[tuple[int, int, int]]:
        """(last frame, button, first frame), first first: each run of a d-pad
        button from `lo` to `lost` after which, within PUSH_SETTLE frames,
        the d-pad let go, the player faces that way with STRENGTH on and a
        boulder on the tile in front -- a push the labels may have cut
        short. `masks` replayed from the last snapshot before `lo`."""
        rep = self.rep
        if not hasattr(rep, "frame"):
            return []
        rep.load(latest(self.snapshots, lo)[1])
        rep.masks, rep.writes = masks, self.writes
        memory = getattr(rep, "pyboy", rep).memory
        found = []
        while self._next() < lost:
            out = rep.step()
            if out is None:
                continue
            v = out[0]
            if v >= lost:
                break
            if v < lo or int(masks[v]) & 0xF or not memory[STRENGTH_FLAGS] & STRENGTH_ON:
                continue
            for k, (face, dy, dx) in D_PAD.items():
                ended = next((e for e in range(v - 1, max(v - PUSH_SETTLE, 0) - 1, -1)
                              if int(masks[e]) & 0xF), None)
                if ended is None or not int(masks[ended]) >> k & 1:
                    continue
                if memory[PLAYER_FACING] != face or any(e == ended for e, _, _ in found):
                    continue
                y, x = int(memory[PLAYER_Y]) + dy, int(memory[PLAYER_X]) + dx
                if any(memory[SPRITE_PICTURES + 16 * j]
                       and memory[MOVEMENT_BYTE_2 + 2 * (j - 1)] == BOULDER
                       and (int(memory[SPRITE_MAP_Y + 16 * j]) - 4,
                            int(memory[SPRITE_MAP_X + 16 * j]) - 4) == (y, x)
                       for j in range(1, PIKACHU_SPRITE)):
                    first = ended
                    while first > 0 and int(masks[first - 1]) >> k & 1:
                        first -= 1
                    found.append((ended, k, first))
        return sorted(found)

    def arrivals(self, masks: np.ndarray, lo: int, lost: int) -> list[tuple]:
        """(frame, slot, write frame, movement, place), the latest first: each
        NPC that moves at random coming into view from `lo` to `lost` (its
        image SPRITE_HIDDEN the frame before), and its SPRITE_PLACE going into
        the write frame -- ARRIVE_LEAD frames before it shows, or the first
        it was hidden if later. `masks` replayed from the last snapshot
        before `lo`."""
        rep = self.rep
        if not hasattr(rep, "frame"):
            return []
        rep.load(latest(self.snapshots, lo)[1])
        rep.masks, rep.writes = masks, self.writes
        memory = getattr(rep, "pyboy", rep).memory
        hidden: dict[int, dict[int, tuple]] = {}
        found = []
        while self._next() < lost:
            out = rep.step()
            if out is None:
                continue
            v = out[0]
            if v >= lost:
                break
            for k in range(1, PIKACHU_SPRITE):
                movement = memory[SPRITE_MOVEMENTS + 16 * k]
                if not memory[SPRITE_PICTURES + 16 * k] or movement not in RANDOM_MOVEMENTS:
                    continue
                if memory[SPRITE_IMAGE + 16 * k] == SPRITE_HIDDEN:
                    hidden.setdefault(k, {})[v] = tuple(int(memory[a + 16 * k]) for a in SPRITE_PLACE)
                    continue
                run = hidden.pop(k, None)
                if run and v >= lo:
                    u = min((t for t in run if t >= v - ARRIVE_LEAD), default=max(run))
                    found.append((v, k, u + 1, int(movement), run[u]))
        return sorted(found, reverse=True)

    def out_of_time(self) -> bool:
        return self.deadline is not None and self.clock() > self.deadline

    def reach(self, masks: np.ndarray, first: int, lost: int, cap: int,
              last: int | None = None, writes: dict | None = None,
              cost_from: int | None = None) -> int:
        """Where `masks` lose sync, played from the last snapshot at or before
        both its first edited frame and `lost`: starting inside the lost
        frames would skip them, and call an edit that cannot touch them (a
        later release) a fix. Given `last`, its last edited frame, an edit
        the game shrugs off stops where it rejoins the recorded path.
        `last_cost` is counted from `cost_from`, or COST_SPAN before `lost`."""
        return self.play(latest(self.snapshots, min(first, lost))[1], masks, cap,
                         rejoin_after=last, rejoin_reach=lost,
                         cost_from=lost - COST_SPAN if cost_from is None else cost_from,
                         writes=writes)

    def reaches(self, base: np.ndarray, tasks: list) -> list:
        """`reach` of each set -- (change to `base` (`patch`), first, lost,
        cap, last, writes, cost_from) -- in order, as (reach, last_cost,
        last_before, last_off); None for those not played, the time having
        run out first. On `pool`'s workers when there is one: a beam round
        is hundreds of replays, each of them hundreds of frames, on one
        core (428,326: 873 CPU-s for one edit)."""
        if self.pool is not None:
            return self.pool.reaches(self, base, tasks)
        out = []
        for change, first, lost, cap, last, writes, cost_from in tasks:
            if self.out_of_time():
                break
            masks = patched(base, change) if len(change[1]) else base
            reach = self.reach(masks, first, lost, cap, last, writes, cost_from)
            out.append((reach, self.last_cost, self.last_before, self.last_off))
        return out + [None] * (len(tasks) - len(out))


def diverse(children: list, width: int) -> list:
    """The `width` of ranked `children` to expand: of those tied furthest,
    first the best of each button whose edit got further or nearer the video
    than the set it was added to, then the rest in rank. At 182,025 four
    ways of one A in a battle's text, 250 frames back, took every place, and
    the LEFT that turns the player to the Super Nerd -- nearer by a sprite,
    the A that talks to him possible only after it -- was never expanded."""
    top, buttons, first = children[0].reach, set(), []
    for c in children:
        if c.reach < top:
            break
        if getattr(c, "gained", False) and c.button not in buttons:
            buttons.add(c.button)
            first.append(c)
    picked = {id(c) for c in first}
    return (first + [c for c in children if id(c) not in picked])[:width]


SAME = 1e-6         # sets this near each other before a loss played the same frames


def closest(children: list, frontier: list, lost: int, places: int) -> list:
    """Up to `places` of `children` that lose no earlier than `lost` and
    are nearer the video before it than any in `frontier`, nearest first,
    one for each way of playing those frames (sets as near as each other
    within SAME played the same). At 137,123 A presses at the loss played
    7 frames on and took every place, and the DOWN that puts the cursor on
    PIDGEY -- no further -- never got the drop of the B. At 187,831 the
    one place went to the DOWNs on "Bring out which POKéMON?" dropped, or
    held through it (the cursor stays), which no edit the screen kept
    could finish, and the first swapped to UP, 0.004 behind, the drop of
    the second all it lacked, had none."""
    bar = min(c.before for c in frontier) - COST_EPS
    close = []
    for c in sorted((c for c in children if c.reach >= lost), key=lambda c: (c.before, -c.reach)):
        if len(close) >= places or c.before >= bar:
            break
        if all(abs(c.before - o.before) > SAME for o in close):
            close.append(c)
    return close


AGAIN = 12          # times an added press that got further is made again in a round


def _again(search: Search, member, kids: list, masks: np.ndarray, lost: int, stop: int,
           cost_from: int, exclude: frozenset, seen: set) -> list:
    """The best added press of each button among `kids`, `member`'s
    children, that played further than `member` but short of MARGIN past
    `lost`, made again as many frames later as it gained, while each copy
    plays further (`again`). One replay a copy, where a beam round is
    thousands: at 355,908 a shop's quantity counts up one an UP tap, each
    9-15 frames further, and the budget ran out two rounds -- two taps --
    in (620 CPU-s a round)."""
    out, buttons = [], set()
    for kid in sorted(kids, key=lambda c: (-c.reach, c.cost)):
        name = kid.what.rsplit(" + ", 1)[-1]
        if (kid.reach <= member.reach or kid.reach >= lost + MARGIN or kid.button in buttons
                or again(name, kid.ops, 0) is None):
            continue
        buttons.add(kid.button)
        prev, cur, ops, step = member.reach, kid, kid.ops, kid.ops
        for _ in range(AGAIN):
            if cur.reach >= lost + MARGIN or search.out_of_time():
                break
            name, step = again(name, step, cur.reach - prev)
            ops = ops + step
            nxt = Candidate(f"{cur.what} + {name}", first=cur.first,
                            prior=cur.prior + kid.prior - member.prior, base=member.masks,
                            ops=ops)
            if nxt.what in exclude:
                break
            edited = nxt.masks
            key = hash(edited.tobytes())
            if key in seen:
                break
            seen.add(key)
            differ = np.flatnonzero(edited != masks)
            last = int(differ[-1]) if differ.size else None
            nxt.reach = search.reach(edited, nxt.first, lost, stop, last, cost_from=cost_from)
            nxt.cost, nxt.before, nxt.off = search.last_cost, search.last_before, search.last_off
            nxt.button, nxt.gained = kid.button, True
            if nxt.reach <= cur.reach:
                break
            out.append(nxt)
            prev, cur = cur.reach, nxt
    return out


def beam(search: Search, masks: np.ndarray, held_p: np.ndarray, onset_p: np.ndarray,
         lost: int, limit: int, width: int = 4, depth: int = 12, window: int = 300,
         cap: int = 400, exclude: frozenset = frozenset(), avoid: int | None = None):
    """The set of edits that plays furthest past `lost`, or None.

    Each round expands every member at its own loss of sync with the best
    `cap` edits (`screen`), and keeps `width` of those that reach furthest
    (then nearest the video, the likelier, the shorter), the best of each
    button first (`diverse`). A set reaching HORIZON frames past
    `lost` is taken at once, and so is a round's best once it beats `lost`
    by MARGIN; rounds go on only while the gain is smaller. One whose frames
    before the loss are LUCKY farther from the video than the labels' is
    taken only if no nearer one beats `lost` by MARGIN within LUCKY_ROUNDS
    more rounds. Sets that lose
    sync at the same frame are ranked by how near the video their frames
    stay before it, and a round that gets no further but nearer may go on
    (NEUTRAL times): some fixes need an edit that alone gains nothing --
    and up to half the places go first to the nearest (`closest`). `exclude` names
    sets already tried, `avoid` a reach to skip (an undone set's: in effect
    the same set)."""
    stop = min(limit, lost + HORIZON)
    # Also the edits where the difference that ran into the loss began
    # (`onset`), however far back: at 111,516 an A picked DOUBLE KICK 13
    # frames before the video's player did, 314 frames before the enemy
    # fainted ahead of the video's, the frames between forgiven.
    began = onset(search, lost)
    also = None if began is None else (began - ONSET_BEFORE, began + ONSET_AFTER)
    # Nearness counts from COST_SPAN before the loss, or from the first
    # difference the judge forgave in the window: at 137,123 the cursor is
    # off for 11 frames on "Bring out which POKéMON?" (under 1 % of the
    # screen), 140 frames before PIKACHU comes back where PyBoy's B
    # cancelled -- the DOWN that puts it on PIDGEY gains nothing alone.
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    off_at = went_off(search, lost, window)
    root = Candidate("", masks=masks, first=lost, prior=0.0, reach=lost)
    root.cost = sum(c for u, c in search.base_cost.items() if u >= cost_from)
    root.before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    frontier = [root]
    best, lucky, waited, seen = None, None, 0, set()
    nearest, neutral = root.cost, 0
    search.nearer, search.sooner, search.likelier, search.tied = [], [], [], []
    search.closer, search.further = [], []
    for _ in range(depth):
        children = []
        for member in frontier:
            base = member.masks
            kids, sets, tasks = [], [], []
            for c in screened(base, held_p, onset_p, member.reach, window, also, cap, off_at):
                if search.out_of_time():
                    break
                what = f"{member.what} + {c.what}" if member.what else c.what
                if what in exclude:
                    continue
                edited = c.masks
                key = hash(edited.tobytes())
                if key in seen:
                    continue
                seen.add(key)
                first = min(member.first, c.first)
                child = Candidate(what, first=first, prior=member.prior + c.prior,
                                  base=base, ops=c.ops)
                child.button = _group(c)[1]
                change, last = patch(masks, edited)
                sets.append(child)
                tasks.append((change, first, lost, stop, last, None, cost_from))
            for child, played in zip(sets, search.reaches(masks, tasks)):
                if played is None:
                    break
                child.reach, child.cost, child.before, child.off = played
                child.gained = (child.reach > member.reach
                                or child.cost < member.cost - COST_EPS)
                if child.reach == avoid:
                    continue
                if child.reach >= stop and child.before <= root.before + LUCKY:
                    return child
                kids.append(child)
            for child in _again(search, member, kids, masks, lost, stop, cost_from, exclude,
                                seen):
                if child.reach >= stop and child.before <= root.before + LUCKY:
                    return child
                kids.append(child)
            children += kids
        if not children:
            break
        children.sort(key=lambda c: (-c.reach, c.cost, -c.prior, c.what.count(" + ")))
        # Enough to take: more rounds only cost time, and the repair goes on
        # from the new loss of sync anyway -- if the frames before the loss
        # are no farther from the video than the labels'. At 188,982 the
        # set taken put a battle's pick 7 frames after the video's, the
        # cursor still on GROWL, and the enemy's BITE came by luck; two
        # walls on, nothing passed. The cursor put back, a round away,
        # played further.
        near = next((c for c in children if c.before <= root.before + LUCKY), None)
        if near is not None and near.reach >= lost + MARGIN:
            return near
        if children[0].reach >= lost + MARGIN and (lucky is None or children[0].reach > lucky.reach):
            lucky = children[0]
        # The round's furthest that plays past the loss, short of MARGIN: a
        # later round's set a write may complete (663,605: UP then A on the
        # start menu, each alone no further, open the party menu 28 frames
        # on, where the party a cut in the video changed shows).
        if lost < children[0].reach < lost + MARGIN:
            search.further = sorted(search.further + [children[0]],
                                    key=lambda c: -c.reach)[:FURTHER]
        if frontier == [root]:
            # The best single edit of each button that got nearer the video,
            # or a little further: at 52,257 START menus got nearest, and
            # only the A could be given a write.
            buttons = {}
            for c in children:
                if c.reach > lost or (c.reach == lost and c.cost < root.cost - COST_EPS):
                    buttons.setdefault(_group(c)[1], c)
            search.nearer = list(buttons.values())
            # ... and the SCROLL_AFTER of them all fewest frames out of sync,
            # then the SCROLL_AFTER nearest (479,128: the A 4 frames sooner,
            # 1 frame off where an UP held on is 5, which it is less near).
            got = [c for c in children if c.reach > lost or
                   (c.reach == lost and c.cost < root.cost - COST_EPS)]
            fewest = sorted(got, key=lambda c: (getattr(c, "off", 0), c.cost))[:SCROLL_AFTER]
            search.closer = fewest + [c for c in sorted(got, key=lambda c: c.cost)[:SCROLL_AFTER]
                                      if c not in fewest]
            # ... and the nearest that lost sync where the labels do, no
            # nearer, of each kind: what a hidden value decides may show
            # only after the loss (433,342: the A that picks DOUBLE KICK,
            # where the labels' B backs out, loses where VOLTORB moves
            # first, the B's FIGHT menu as far from the video).
            # Of each kind of edit of each button (476,855: the START
            # dropped, where its end moved a frame took the START's place).
            level = {}
            for c in children:
                if c.reach == lost and c not in search.nearer:
                    level.setdefault(_group(c), c)
            search.tied = list(level.values())[:TIED]
            # ... and that lost sync sooner, with fewer frames out of sync
            # before it than the labels had there, the most fewer first: at
            # 294,924 the labels picked TACKLE where the video's player picks
            # VINE WHIP, the move box's TYPE forgiven, and played on to the
            # move's name; the UP that picks VINE WHIP loses sooner, where
            # ONIX's move shows -- the random bytes' pick as the turn starts.
            def fewer(c):
                return sum(1 for u in range(cost_from, c.reach) if u in search.unsynced) - c.off

            truer = {}
            for c in sorted((c for c in children if c.reach < lost),
                            key=lambda c: (-fewer(c), -c.reach)):
                if fewer(c) <= 0:
                    break
                truer.setdefault(_group(c)[1], c)
            search.sooner = list(truer.values())[:SOONER]
            # ... and that lost sync sooner where the IDM reads the edit far
            # likelier than the labels (LIKELIER), the furthest first: at
            # 397,106 its A held from 397,068, decoded from 397,084; four
            # frames earlier it picks DOUBLE KICK and loses where EEVEE's
            # move shows, the random bytes' pick, as does the labels' A --
            # whose pick no bytes give both EEVEE's TACKLE and first turn.
            # Not the likeliest: read held that long, the edit holding it
            # longest is, and the menu reads no A held from before it is up
            # (from 397,042, prior 385, lost at 397,083 whatever was written).
            likelier = {}
            for c in sorted((c for c in children if c.reach < lost and c.prior >= LIKELIER),
                            key=lambda c: (-c.reach, -c.prior)):
                likelier.setdefault(_group(c)[1], c)
            search.likelier = list(likelier.values())[:SOONER]
        top = children[0]
        if lucky is not None:
            waited += 1
            if waited > LUCKY_ROUNDS:
                return lucky
        elif best is None or top.reach > best.reach:
            best, neutral = top, 0
        elif top.reach == best.reach and top.cost < nearest - COST_EPS and neutral < NEUTRAL:
            # No further, but nearer the video: an edit that only enables the
            # next one (a RIGHT held into the girl must stop before her A
            # can open the text).
            neutral += 1
        else:
            break
        if search.out_of_time():
            # The round's sets are ranked all the same: at 182,025 the one
            # the budget ran out in was the one that found the fix.
            break
        nearest = min(nearest, top.cost)
        frontier = diverse(children, width)
        close = closest(children, frontier, lost, width // 2)
        picked = {id(c) for c in close}
        frontier = close + [c for c in frontier if id(c) not in picked][:width - len(close)]
    return lucky


def parse_tiers(text: str) -> tuple:
    """`--resync`: tier names, comma separated (tile, menu, badges, random, shift, npc,
    dvs, enemy, enemydvs, speed, trash, pikachu, shown), or none. `shown` comes back as the class,
    for main to make."""
    if text.strip() in ("", "none"):
        return ()
    names = [t.strip() for t in text.split(",")]
    # A tier the game has none of (Red: pikachu) is left out, not refused.
    names = [t for t in names if t in TIERS or t not in GAME_ONLY_TIERS]
    unknown = [t for t in names if t not in TIERS]
    if unknown:
        raise ValueError(f"unknown resync tier(s) {unknown}; known: {sorted(TIERS)}")
    return tuple(TIERS[t] for t in names)


def _cut(search, end: int) -> bool:
    """Whether the run of frames the damage changed on that ends at `end`
    cut it down to the HP left."""
    v = end - 1
    while v in search.worked:
        if v in search.cut:
            return True
        v -= 1
    return False


def _read(memory, address):
    """A byte of the emulator's memory; 0 where a fake's has none, and for
    SHIFT, which is none. A joint register's addresses, a byte each."""
    if isinstance(address, tuple):
        return tuple(_read(memory, a) for a in address)
    if address in (SHIFT, DRAW):
        return 0
    try:
        return int(memory[address])
    except KeyError:
        return 0


def _with(writes: dict, frame: int, pairs) -> dict:
    """`writes` and `pairs` at `frame`; a joint register's value, one to
    each of its addresses."""
    out, flat = dict(writes), []
    for address, value in pairs:
        flat += zip(address, value) if isinstance(address, tuple) else [(address, value)]
    out[frame] = out.get(frame, ()) + tuple(flat)
    return out


def _name(address) -> str:
    return "+".join(f"{a:04X}" for a in address) if isinstance(address, tuple) else f"{address:04X}"


def _value(value) -> str:
    return "/".join(str(v) for v in value) if isinstance(value, tuple) else str(value)


def resync(search: Search, masks: np.ndarray, lost: int, limit: int, tiers,
           exclude: frozenset = frozenset(), avoid: int | None = None, workers: int = 4,
           sweep=None, complete=None, later: list | None = None, small: bool = False,
           edited: tuple | None = None, leads: tuple = RESYNC_LEADS, kept: bool = False):
    """A write of hidden state that plays MARGIN frames past `lost`, or None.
    It goes in RESYNC_LEADS frames before the loss: just before it, and
    further back, before what the judge forgives (a girl a tile off in Oak's
    lab) has decided it. At each lead the tiers ((address, values), ...) are
    tried cheapest first: a small one's every combination here; a large
    one's registers one at a time, on workers. Then `complete` is handed the
    writes that gained less than MARGIN, nearest the video first: an edit
    may do the rest -- those that play past the loss at all at the lead
    they were found, before the leads behind it are swept (100,253: an
    NPC's delay at lead 80 plays 11 frames on, and the budget ran out at
    lead 320). Last, every combination of each large tier of at most
    WHOLE_MAX, at the nearest lead -- or, given `later`, a call that makes
    those sweeps is appended to it instead. The furthest-reaching write is
    kept (ties: the smallest change from the values the emulator has there).
    With `small`, only the tiers searched here. `edited` is (first, last)
    frame where `masks` differ from the labels the snapshots were taken on:
    a write is played from before them, and not cut short before the last.
    With `kept`, only the random bytes at the draws, nearest the loss first,
    a register alone as the first sweeps take it -- each draw after, before
    the loss and the edits, written what the recorded path went into it
    with: a write changes what its own draw drew and nothing after.
    """
    cap = min(search.limit, lost + HORIZON)
    since, until = edited if edited is not None else (None, None)

    def first_of(at):
        return at if since is None else min(at, since)

    def reach_of(at, writes):
        return search.reach(masks, first_of(at), lost, cap, last=max(at, until or at),
                            writes=writes)

    def reaches_of(at, each):
        # `reach_of` of each of the writes `each`, on the search's workers
        # where it has them (448,048: a small tier's 225 values at each lead
        # took 1,354 s of the wall's 1,500 on one core); None from the first
        # the time ran out before.
        unchanged = (0, masks[:0])
        return [None if got is None else got[0] for got in search.reaches(
            masks, [(unchanged, first_of(at), lost, cap, max(at, until or at), writes, None)
                    for writes in each])]

    def swept(registers, snapshot, at, writes=None):
        # The workers' CPU is not this process's: a sweep is told how long
        # the budget left lets its workers run (on the clock that stops
        # while the Mac sleeps), and charged the CPU they used.
        if search.out_of_time():
            return []
        until, used = None, children_cpu()
        if search.deadline is not None:
            until = time.monotonic() + (search.deadline - search.clock()) / workers
        out = sweep(search.rep, snapshot[1], cap, registers, workers,
                    search.writes if writes is None else writes,
                    at, search.judge_from, search.run, deadline=until,
                    carried=search.carried(snapshot[0]))
        if search.deadline is not None:
            search.deadline -= children_cpu() - used
        return out

    def write(tier, combo, at):
        if tier == TIMING:
            return f"shift {combo[0]} @{at}"
        return ("write " + " ".join(f"{_name(a)}={_value(v)}" for (a, _), v in zip(tier, combo))
                + f" @{at}")

    def change(combo, now):
        return sum(sum(abs(x - y) for x, y in zip(v, c)) if isinstance(v, tuple) else abs(v - c)
                   for v, c in zip(combo, now))

    def pick(tier, now, ranked, total, started, at, keeping=None):
        # `keeping`: (the writes swept on, the draws after kept there)
        writes, after = keeping or (search.writes, [])
        also = f" keeping the {len(after)} draw{'s' * (len(after) != 1)} after" if after else ""
        print(f"  resync {' '.join(_name(a) for a, _ in tier)} @{at}{also}: {len(ranked)} of "
              f"{total} values tried, furthest {max((r for r, _ in ranked), default=None)} "
              f"(lost {lost}), {time.time() - started:.0f}s", flush=True)
        best = None
        for reach, combo in ranked:
            what = write(tier, combo, at) + also
            if what in exclude or reach == avoid:
                continue
            key = (-reach, change(combo, now))
            if best is None or key < best[0]:
                best = (key, reach, combo, what)
        if best and best[1] >= lost + MARGIN:
            _, reach, combo, what = best
            combo = nearest(tier, now, ranked, at, writes, reach, combo)
            what = write(tier, combo, at) + also
            found = Candidate(what, masks=masks, first=first_of(at), prior=0.0, reach=reach)
            found.writes = _with(writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
            return found
        return None

    def nearest(tier, now, ranked, at, writes, reach, combo):
        # Of the writes tied furthest, the one that keeps nearest the video
        # from the write on, the nearest the old value first: a damage 1 off
        # shows as one digit of the HP, text under TEXT_LIMIT (1,417,861:
        # AERODACTYL's hit on BLASTOISE, 89 in the video, 88 to 90 playing
        # as far; 90, nearest the emulator's 180, was taken, and the HP 1
        # off lost sync 1,300 frames on, with SURF's damage).
        tied = sorted({c for r, c in ranked if r == reach and write(tier, c, at) not in exclude},
                      key=lambda c: change(c, now))[:PARTIAL_TIES]
        if len(tied) < 2:
            return combo
        best = None
        for c in tied:
            if search.out_of_time():
                break
            w = _with(writes, at, ((a, v) for (a, _), v in zip(tier, c)))
            if search.reach(masks, first_of(at), lost, cap, last=max(at, until or at),
                            writes=w, cost_from=at) != reach:
                continue
            if best is None or search.last_cost < best[0] - COST_EPS:
                best = (search.last_cost, c)
        return combo if best is None else best[1]

    def short(tier, now, ranked, at):
        # The writes tied furthest, if that is past the loss at all, played
        # here for how near the video they keep: of the girl's many values
        # that hold her a few frames longer, only the steady ones let the A
        # reach her.
        # A write read from the video too where it plays no further alone:
        # an edit may need it (665,911: the bag a cut changed, shown where
        # the labels lose sync down a list the video's player tapped DOWN
        # through, the IDM reading UP held).
        floor = lost - 1 if id(tier) in shown else lost
        top = max((r for r, _ in ranked), default=lost)
        out, tried = [], set()
        for combo in sorted({c for r, c in ranked if r == top > floor}, key=lambda c: change(c, now)):
            what = write(tier, combo, at)
            if len(tried) >= PARTIAL_TIES or search.out_of_time():
                break
            if what in exclude:
                continue
            tried.add(what)
            writes = _with(search.writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
            reach = reach_of(at, writes)
            if reach > floor and reach != avoid:
                found = Candidate(what, masks=masks, first=first_of(at), prior=0.0, reach=reach)
                found.cost, found.writes = search.last_cost, writes
                out.append(found)
        return out

    def off(at, writes):
        # Frames out of sync from `at` to the horizon, the loss played through.
        rep = search.rep
        rep.load(latest(search.snapshots, first_of(at))[1])
        rep.masks, rep.writes = masks, writes
        count = 0
        while True:
            out = rep.step()
            if out is None:
                continue
            v, share, text = out
            if v >= cap:
                return count
            count += v >= at and share is not None and not in_sync(share, text)

    def rejoined(tier, ranked, at):
        # Writes of a tier read from the video that play no further but,
        # the loss played through, are MARGIN frames fewer out of sync to
        # the horizon than the labels: what the video shows, the presses
        # off around it (397,994: the EXP "NIDORINA grew to level 19!"
        # needs, its text 2 frames sooner and late, 43 frames out of sync,
        # the labels' A on "gained 393 EXP. Points!" 16 frames after the
        # video's player's, which the IDM did not see).
        out, labels = [], None
        for reach, combo in ranked:
            what = write(tier, combo, at)
            if what in exclude or reach == avoid or search.out_of_time():
                continue
            writes = _with(search.writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
            labels = off(at, search.writes) if labels is None else labels
            if off(at, writes) + MARGIN <= labels:
                found = Candidate(what, masks=masks, first=first_of(at), prior=0.0, reach=reach)
                found.cost, found.writes = 0.0, writes
                out.append(found)
                back.add(what)
        return out

    def kinds(tier, now, at):
        k = next((i for i, (a, _) in enumerate(tier) if a in RANDOM_BYTES), None)
        if k is None:
            return []
        rep = search.rep
        seen: dict = {}
        read: dict = {}
        for value in tier[k][1]:
            if search.out_of_time():
                break
            combo = tuple(int(value) if j == k else c for j, c in enumerate(now))
            rep.load(latest(search.snapshots, at)[1])
            rep.masks = masks
            rep.writes = _with(search.writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
            reads = getattr(rep, "reads", None)
            if reads is not None:
                reads.clear()
            while rep.e + rep.offset < at + OUTCOME:
                rep.step()
            memory = getattr(rep, "pyboy", rep).memory
            seen.setdefault(tuple(_read(memory, a) for a in (*SPRITES, *STATUSES)), []).append(combo)
            read[combo] = next((x for f, x in reads or () if f == at), None)
        out = []
        for combos in sorted(seen.values(), key=len, reverse=True):
            if tuple(now) in combos or len(out) >= KINDS:
                continue
            combo = min(combos, key=lambda c: change(c, now))
            writes = _with(search.writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
            found = Candidate(write(tier, combo, at), masks=masks, first=first_of(at), prior=0.0,
                              reach=reach_of(at, writes))
            found.cost, found.writes = search.last_cost, writes
            out.append(found)
            if found.reach < lost + MARGIN and read[combo] is not None:
                moved = led(read[combo], at)
                if moved is not None:
                    out.append(moved)
                    if moved.reach >= lost + MARGIN:
                        break
        return out

    def going_in(at, snapshot, address):
        # A byte as the recorded path goes into video frame `at`, its writes
        # there made -- before the frame's own stirring of the random bytes,
        # as a write there is; None if the offset tracker steps over `at`.
        rep = search.rep
        rep.load(snapshot[1])
        rep.masks, rep.writes = masks, search.writes
        while rep.e + rep.offset < at:
            rep.step()
        if rep.e + rep.offset != at:
            return None
        written = dict(search.writes.get(at, ()))
        return written.get(address, _read(getattr(rep, "pyboy", rep).memory, address))

    def keeping(at, snapshot):
        # The random bytes as the recorded path went into each draw after
        # `at`, before the loss and the edits, written there: (writes, those
        # draws). At 348,948 the draw that picked SPEAROW's PECK (the
        # video's LEER) drew again for the critical hit and its damage 26
        # frames on, as the video's did -- a write at the first drew those
        # afresh, and no hRandomAdd picked LEER and kept both.
        before = lost if since is None else min(lost, since)
        writes, after = search.writes, []
        rep = search.rep
        rep.load(snapshot[1])
        rep.masks, rep.writes = masks, search.writes
        for d in sorted(d for d in search.draws if at < d < before):
            while rep.e + rep.offset < d:
                rep.step()
            if rep.e + rep.offset != d:
                continue
            written = dict(search.writes.get(d, ()))
            memory = getattr(rep, "pyboy", rep).memory
            writes = _with(writes, d, ((a, written.get(a, _read(memory, a))) for a in RANDOM_BYTES))
            after.append(d)
        return writes, after

    def led(value, at):
        # The press that made the draw at `at`, moved a frame further each
        # way at a time, the number the draw read kept on it.
        presses = [(s, e, k) for k in range(len(BUTTONS)) for s, e in runs(masks, k)
                   if at - 1 <= s <= at]
        if not presses:
            return None
        s, e, k = max(presses)
        # Every move: the furthest, then the nearest the video -- a press a
        # whole shake (4 frames) off, its frames before forgiven, plays on too.
        best = None
        for d in range(1, LEAD + 1):
            for s2 in (s - d, s + d):
                if search.out_of_time():
                    return None if best is None else best[1]
                e2 = e + s2 - s
                moved = masks.copy()
                moved[s:e] &= ~(1 << k)
                if s2 < 0 or e2 > len(moved) or (moved[s2:e2] >> k & 1).any():
                    continue
                moved[s2:e2] |= 1 << k
                draw_at = min(s2, at)
                writes = _with(search.writes, draw_at, ((DRAW, value),))
                reach = search.reach(moved, min(s, s2), lost, cap, last=max(e, e2), writes=writes)
                if reach > lost and (best is None or (reach, -search.last_cost) > best[0]):
                    found = Candidate(f"lead {BUTTONS[k]} {s}-{e}->{s2} + draw {value} @{draw_at}",
                                      masks=moved, first=min(s, s2), prior=0.0, reach=reach)
                    found.cost, found.writes = search.last_cost, writes
                    best = ((reach, -search.last_cost), found)
        return None if best is None else best[1]

    partial, whole, handed, outcomes, kinds_until, past_until = [], [], set(), set(), None, None
    shown, back = set(), set()     # ids of the tiers read from the video; `rejoined`'s writes
    near = sorted((d for d in search.draws if lost - DRAW_SPAN <= d < lost), reverse=True)[:DRAWS]
    began = onset(search, lost)
    if began is not None:
        near += sorted((d for d in search.draws
                        if began - ONSET_BEFORE <= d <= began + ONSET_AFTER and d < lost),
                       key=lambda d: abs(d - began))[:DRAWS]
    # ... and, before any of them, those nearest where it began on the map
    # the loss is on: coming in loads a map's NPCs afresh, and a difference
    # before, on another map, began nothing there. At 212,057 a frame of a
    # sprite mid-step in Cerulean City, under GAP frames before, hid that
    # the mart's man took his first step on the draw 17 frames after the
    # player came in, 131 before the loss -- and the kinds of what the draw
    # nearest the loss did took the half of the budget the kinds have.
    came = max((v for v in search.entered if v < lost), default=None)
    here = None if came is None else onset(search, lost, since=came)
    entry = []
    if here is not None and here != began:
        entry = sorted((d for d in search.draws
                        if here - ONSET_BEFORE <= d <= here + ONSET_AFTER and d < lost),
                       key=lambda d: abs(d - here))[:DRAWS]
        near = [d for d in near if d not in entry]
    # The end of each run of frames the game worked damage out on, no
    # further back than the deepest lead (154,990: the battle before's, 9,168
    # frames back, took 1,641 of the wall's 2,400 CPU-s).
    deepest = lost - RESYNC_LEADS[-1]
    worked = sorted((d + 1 for d in search.worked
                     if d + 1 not in search.worked and deepest <= d + 1 < lost), reverse=True)[:WORKED]
    # ... and the draws its turn made by the start of each: the enemy's move
    # is picked as the turn starts, its damage worked out after the "used"
    # text (129,568: CATERPIE's TACKLE, drawn 313 frames before it shows).
    for start in sorted((d for d in search.worked
                         if d - 1 not in search.worked and deepest <= d < lost), reverse=True)[:WORKED]:
        near += sorted((d for d in search.draws if start - DRAW_SPAN <= d <= start),
                       reverse=True)[:DRAWS]
    # ... and, before all of them, the draw each wild POKéMON met since the
    # deepest lead was met on: its hRandomSub picked the species and level,
    # which show only after the flashes, the wipe and the slide in (336,795:
    # the video's ABRA, PyBoy's JIGGLYPUFF, drawn 223 frames before the loss).
    # The encounter check's, where there is one: wIsInBattle goes to 1 the
    # frame after, which draws the POKéMON's DVs.
    met = []
    for b in sorted(search.met, reverse=True):
        drew = [d for d in search.draws if b - ONSET_BEFORE <= d <= b]
        if deepest <= b < lost and drew:
            met.append(max([d for d in drew if d in search.checks] or drew))
    near = [d for d in near if d not in met]
    entry = [d for d in entry if d not in met]
    # (lead, the registers alone written there; all where empty)
    plan = [(lead, ()) for lead in leads]
    if kept:
        plan = sorted({(lost - d, RANDOM_BYTES) for d in met + entry + near})
    elif leads == RESYNC_LEADS:
        # The draws where it began on this map, then nearest the loss first: a
        # write further back replays more frames for each value (129,568: 574 s
        # on damage at 128,356, none left for the move drawn at 129,255).
        plan[1:1] = [(lost - d, RANDOM_BYTES) for d in met + entry] + sorted(
            [(lost - at, (DAMAGE,)) for at in worked]
            + [(lost - d, RANDOM_BYTES) for d in near], key=lambda p: p[0])
    # Every entry's in-process writes before any entry's sweep: a sweep on
    # workers takes minutes at each lead (the enemy's stats, the party's and
    # the random bytes, 90 to 190 s each at 154,990), and a write further
    # back -- the enemy's DVs, before its turn's damage, at lead 320 --
    # never had its turn. With `small`, no sweeps.
    def resolve(at, only):
        # Before the edits too: the workers play from here.
        snapshot = latest(search.snapshots, first_of(at))
        search.rep.load(snapshot[1])
        # The memory the write goes into, not the snapshot's up to
        # SNAPSHOT_EVERY frames before or more (629,851: WARTORTLE's EXP and
        # stat exp grow 36 frames before the write at lead 40; the shown
        # tier's level-up made from the snapshot's played 24 frames on, the
        # one made from the write's own memory 384).
        rep = search.rep
        rep.masks, rep.writes = masks, search.writes
        while rep.e + rep.offset < at:
            rep.step()
        memory = getattr(search.rep, "pyboy", search.rep).memory
        # Read before anything else is replayed: a replay leaves the emulator elsewhere.
        resolved = [tier(memory) if callable(tier) else tier for tier in tiers]
        if only:
            resolved = [tuple((a, values) for a, values in tier if a in only) for tier in resolved]
        shown.update(id(r) for r, tier in zip(resolved, tiers) if r and hasattr(tier, "look"))
        resolved = [(tier, [_read(memory, a) for a, _ in tier]) for tier in resolved if tier]
        # Cheapest first, once a tier made from memory has its size.
        resolved.sort(key=lambda t: math.prod(len(values) for _, values in t[0]) > IN_PROCESS)
        return snapshot, resolved

    # First of all, hRandomAdd alone at every draw, the rest at what they
    # are -- what most draws read, 256 values a draw: at 219,349 the
    # trainer's move was drawn as the turn began, the draw furthest back,
    # and the budget ran out on the draw before it, the beams of writes past
    # the loss and every lead's small tiers having had their turns first.
    # Where a wild POKéMON was met, hRandomSub alone: hRandomAdd met it.
    # {at: (the register swept, what it found)}
    first_swept: dict[int, tuple] = {}
    for lead, only in () if small else plan:
        at = max(lost - lead, search.judge_from, 0)
        if only != RANDOM_BYTES or at in first_swept:
            continue
        snapshot, resolved = resolve(at, only)
        for tier, now in resolved:
            total = math.prod(len(values) for _, values in tier)
            if total <= IN_PROCESS or tier[0][0] != RANDOM_BYTES[0]:
                continue
            if search.out_of_time():
                return None
            if sweep is None:
                from scripts.rng_sync import find_state as sweep
            search.rep.masks = masks
            started = time.time()
            k = 1 if at in met and len(tier) > 1 and tier[1][0] == RANDOM_BYTES[1] else 0
            if k:
                # hRandomAdd as it went into the draw that met the POKéMON:
                # the snapshot's is up to SNAPSHOT_EVERY frames of stirring
                # before (336,572: 103, written there; the draw read 4).
                went = going_in(at, snapshot, RANDOM_BYTES[0])
                if went is not None:
                    now = [went, *now[1:]]
            kept_after = keeping(at, snapshot) if kept else None
            first_swept[at] = (k, swept(tuple((a, values if j == k else [now[j]])
                                              for j, (a, values) in enumerate(tier)), snapshot, at,
                                        kept_after and kept_after[0]))
            found = pick(tier, now, first_swept[at][1], total, started, at, kept_after)
            if found is not None:
                return found
    if kept:
        return None
    for sweeping in (False,) if small else (False, True):
        done = set()
        for lead, only in plan:
            at = max(lost - lead, search.judge_from, 0)
            if (at, ()) in done or (at, only) in done:
                continue
            done.add((at, only))
            snapshot, resolved = resolve(at, only)
            for tier, now in resolved:
                total = math.prod(len(values) for _, values in tier)
                started = time.time()
                if (total > IN_PROCESS) != sweeping:
                    continue
                if total <= IN_PROCESS:
                    combos = list(itertools.product(*[list(values) for _, values in tier]))
                    ranked = []
                    for combo, reach in zip(combos, reaches_of(at, [
                            _with(search.writes, at, ((a, v) for (a, _), v in zip(tier, combo)))
                            for combo in combos])):
                        if reach is None:
                            break
                        ranked.append((reach, combo))
                else:
                    if search.out_of_time():
                        return None
                    if sweep is None:
                        from scripts.rng_sync import find_state as sweep
                    # The workers read the replayer's labels: the ones being
                    # repaired, not the last candidate played.
                    search.rep.masks = masks
                    # One register at a time, the others at the best values so far
                    # (the random bytes: hRandomAdd decides an encounter, then
                    # hRandomSub its species).
                    ranked, chosen = [], list(now)
                    for k, (_, values) in enumerate(tier):
                        first = first_swept.get(at) if tier[0][0] == RANDOM_BYTES[0] else None
                        if first is not None and first[0] == k and chosen == list(now):
                            part = first[1]
                        else:
                            part = swept(tuple((a, values if j == k else [chosen[j]])
                                               for j, (a, _) in enumerate(tier)), snapshot, at)
                        if not part:
                            break
                        ranked += part
                        chosen = list(min(part, key=lambda r: (-r[0], change(r[1], now)))[1])
                found = pick(tier, now, ranked, total, started, at)
                if found is not None:
                    return found
                partial += short(tier, now, ranked, at)
                if id(tier) in shown and complete is not None:
                    partial += rejoined(tier, ranked, at)
                if only and complete is not None:
                    drew = kinds(tier, now, at)
                    far = [p for p in drew if p.reach >= lost + MARGIN]
                    if far:
                        return max(far, key=lambda p: p.reach)
                    partial += drew
                    outcomes.update(p.what for p in drew)
                if (lead == leads[0] and IN_PROCESS < total <= WHOLE_MAX
                        and len(tier) > 1):
                    whole.append((tier, now, ranked, total, snapshot, at))
            # Those that play past the loss at all, all of them in half of
            # what was left at the first: at 219,349 writes that put the loss
            # 2 to 14 frames on were each given half of what was left, and the
            # sweep of the draw that picked the enemy's move, 536 frames
            # back, never ran.
            past = [p for p in partial
                    if (p.reach > lost or p.what in back) and p.what not in handed]
            if complete is not None and past and not search.out_of_time():
                if past_until is None and search.deadline is not None:
                    past_until = search.clock() + (search.deadline - search.clock()) / 2
                if past_until is None or search.clock() < past_until:
                    handed.update(p.what for p in past)
                    found = complete(sorted(past, key=lambda c: (-c.reach, c.cost)),
                                     until=past_until)
                    if found is not None:
                        return found
            # ... and each kind of outcome a draw had, before the leads
            # behind it are swept, all of them in half of what was left at
            # the first: at 167,637 PyBoy's player meets a wild POKéMON on
            # the encounter check's draw, the video's walks a step further
            # left, and only the kind without the battle, given that LEFT
            # (115 CPU-s), plays on -- the sweeps at leads 80 to 320 took
            # the budget first.
            drawn = [p for p in partial if p.what in outcomes and p.what not in handed]
            if complete is not None and drawn and not search.out_of_time():
                if kinds_until is None and search.deadline is not None:
                    kinds_until = search.clock() + (search.deadline - search.clock()) / 2
                if kinds_until is None or search.clock() < kinds_until:
                    handed.update(p.what for p in drawn)
                    found = complete(sorted(drawn, key=lambda c: (-c.reach, c.cost)),
                                     until=kinds_until)
                    if found is not None:
                        return found
    rest = [p for p in partial if p.what not in handed]
    if complete is not None and rest and not search.out_of_time():
        found = complete(sorted(rest, key=lambda c: (-c.reach, c.cost)))
        if found is not None:
            return found
    # Every combination last: the random bytes' 65,536 take about 8 minutes,
    # which would leave the rest no time.
    def sweep_whole():
        for tier, now, ranked, total, snapshot, at in whole:
            if search.out_of_time():
                break
            started = time.time()
            ranked = ranked + swept(tier, snapshot, at)
            found = pick(tier, now, ranked, total, started, at)
            if found is not None:
                return found
        return None

    if later is not None:
        if whole:
            later.append(sweep_whole)
        return None
    return sweep_whole()


PAD = tuple(BUTTONS.index(b) for b in ("up", "down", "left", "right"))
A_B = tuple(BUTTONS.index(b) for b in ("a", "b"))
TAPS_BACK = 40      # frames before a loss a run's next tap is tried at


def tapped(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
           exclude: frozenset = frozenset()) -> Candidate | None:
    """The d-pad's presses cleared from where the difference began (or the
    first frame the judge forgave, or COST_SPAN before `lost`) and one of its
    buttons tapped over and over from where that loses sync: each tap the
    one of the TAPS_BACK frames before the loss so far that plays furthest,
    the nearest the video of those (a DOWN 20 frames early still plays as
    far, the cursor forgiven), or of the RUN after it, while each plays further; the labels kept
    from where the last loses
    sync. The first set that beats `lost` by MARGIN, no farther from the
    video before it than the labels' (LUCKY), or None. At 372,194 the
    video's player tapped DOWN 18 times down a bag's list, about 16 frames
    apart, and the IDM -- the items moving up -- read UP held throughout:
    a beam round of 1,800 sets gained a tap, or 3 frames."""
    stop = min(limit, lost + HORIZON)
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    starts = sorted({s for s in (lost - COST_SPAN, onset(search, lost), since)
                     if s is not None and s < lost}, reverse=True)
    # ... and a hold begun after a start kept for its first tap: the press
    # was real, the IDM read the taps after it as more of it (636,509: the
    # start menu's UP to ITEM, then DOWN tapped down the bag every 15 frames;
    # cleared 40 frames before the loss, the menu lost that UP first).
    # ... and after an A or B press ended before the loss: it was real too,
    # the taps after it read as more A and B (826,407: a party menu's SWITCH
    # picked by an A at the start, cleared with the A and B the DOWN taps
    # down the party were read as).
    either = sum(1 << k for k in A_B)
    kept = []
    for start in starts:
        kept.append(start)
        for k in PAD:
            for s, _ in runs(masks[start:lost], k):
                if s > 0 and start + s + TAP_FRAMES < lost and start + s + TAP_FRAMES not in kept:
                    kept.append(start + s + TAP_FRAMES)
        pressed = ((masks[start:lost] & either) != 0).astype(np.int64)
        for _, e in runs(pressed, 0):
            if start + e < lost and start + e not in kept:
                kept.append(start + e)
    # The pad's alone first, then A and B's too: the IDM may read some taps
    # as an A (776,632: a shop's quantity tapped UP to 10, read as three UPs,
    # then A and DOWN; the first A bought 4).
    for start, cleared in itertools.product(kept, (PAD, PAD + A_B)):
        clear = masks.copy()
        clear[start:stop] &= ~sum(1 << k for k in cleared)
        # (A and B: only where there are any to clear.)
        if np.array_equal(clear, masks) or (cleared != PAD and not (
                masks[start:stop] & sum(1 << k for k in A_B)).any()):
            continue
        for k in PAD:
            m, taps = clear, []
            cur = search.reach(m, start, lost, stop, cost_from=cost_from)
            while not search.out_of_time():
                best = None
                lo = max(start, cur - TAPS_BACK, taps[-1] + TAP_FRAMES + 1 if taps else start)
                # ... and up to RUN frames past it: a loss in a run the judge
                # forgave is dated to its first frame, before the tap that
                # ends it (833,518: a bag's list scrolled by DOWN taps).
                for t in range(lo, cur + RUN):
                    if search.out_of_time():
                        break
                    edited = m.copy()
                    edited[t:t + TAP_FRAMES] |= 1 << k
                    x = search.reach(edited, start, lost, stop, cost_from=cost_from)
                    if (best is None or x > best[1]
                            or (x == best[1] and search.last_cost < best[3] - COST_EPS)):
                        best = (t, x, edited, search.last_cost)
                if best is None or best[1] <= cur:
                    break
                taps.append(best[0])
                m, cur = best[2], best[1]
            if not taps:
                continue
            end = max(cur, taps[-1] + TAP_FRAMES)
            out = m.copy()
            out[end:] = masks[end:]
            what = (f"pad{'' if cleared == PAD else ', a and b'} cleared {start}-{end} + "
                    f"{len(taps)} taps of {BUTTONS[k]} {taps[0]}..{taps[-1]}")
            if what in exclude:
                continue
            reach = search.reach(out, start, lost, stop, cost_from=cost_from)
            if reach >= lost + MARGIN and search.last_before <= before + LUCKY:
                found = Candidate(what, masks=out, first=start, reach=reach)
                found.cost, found.before = search.last_cost, search.last_before
                return found
            # ... and short of MARGIN, an A after the last tap, where it plays
            # furthest: a menu's taps end with the pick (868,071: DOWN tapped
            # down a bag to SUPER POTION and A on it; the taps alone played
            # 15 frames on, with the A 86).
            picked = None
            for t in range(taps[-1] + TAP_FRAMES, cur + RUN):
                if search.out_of_time():
                    return None
                if (out[t:t + TAP_FRAMES] >> A_B[0] & 1).any():
                    continue
                edited = out.copy()
                edited[t:t + TAP_FRAMES] |= 1 << A_B[0]
                x = search.reach(edited, start, lost, stop, cost_from=cost_from)
                if (x >= lost + MARGIN and search.last_before <= before + LUCKY
                        and (picked is None or x > picked.reach)
                        and f"{what} + a {t}" not in exclude):
                    picked = Candidate(f"{what} + a {t}", masks=edited, first=start, reach=x)
                    picked.cost, picked.before = search.last_cost, search.last_before
            if picked is not None:
                return picked
            if search.out_of_time():
                return None
    return None


SCROLL_LEAD = 3     # frames a direction is held before its run's first scrolling frame
SCROLL_TAIL = 1     # ... and released before its last
SCROLL_GAP = 3      # frames without a shift a run of one direction goes on over
SCROLL_MIN = 4      # scrolling frames a run needs: a step, not a blip or a shake
# Share of a frame a scroll's shift must match: at 383,221 the Game Corner's
# machines and players animate, a walk's 2 px matched 0.955, a frame
# standing still itself 0.97, any other shift 0.8 at most.
SCROLL_MATCH = 0.93


def scroll_runs(video, lo: int, hi: int) -> list[tuple[int, int, int]]:
    """[(first, last, button)]: the runs of video frames in [lo, hi) the
    overworld scrolls one way in (`poke.label_rules.scroll`), going on over
    SCROLL_GAP frames without a shift (a walk or a ride scrolls every
    other frame), SCROLL_MIN scrolling frames at least."""
    from poke.label_rules import scroll

    lo, hi = max(lo, 1), min(hi, len(video))
    try:
        frames = np.stack([np.asarray(video[v]) for v in range(lo - 1, hi)])
    except IndexError:                  # before the window the run judges
        return []
    out = []
    for i, d in enumerate(scroll(frames, SCROLL_MATCH)[1:] if len(frames) > 1 else []):
        v = lo + i
        if d < 0:
            continue
        if out and out[-1][2] == d and v - out[-1][1] <= SCROLL_GAP:
            out[-1][1], out[-1][3] = v, out[-1][3] + 1
        else:
            out.append([v, v, int(d), 1])
    return [(s, e, k) for s, e, k, count in out if count >= SCROLL_MIN]


def side_effects(search: Search, masks: np.ndarray, lost: int, limit: int, values, after: list,
                 drew: list, exclude: frozenset = frozenset(), avoid: int | None = None,
                 workers: int = 4, sweep=None) -> Candidate | None:
    """hRandomAdd written at each draw of `after` (a move's side effect,
    drawn after its damage), one value for each status it can leave other
    than the recorded path's (SIDE_EFFECTS, OUTCOME frames on); where that
    alone plays short of MARGIN, hRandomAdd at the draws `drew` (the turn's,
    as it began, if any) on top of it. Nearest the loss first."""
    cap = min(search.limit, lost + HORIZON)
    rep = search.rep
    add = RANDOM_BYTES[0]

    def statuses(at, writes):
        rep.load(latest(search.snapshots, at)[1])
        rep.masks, rep.writes = masks, writes
        while rep.e + rep.offset < at + OUTCOME:
            rep.step()
        memory = getattr(rep, "pyboy", rep).memory
        return tuple(_read(memory, a) for a in SIDE_EFFECTS)

    for at in after:
        if search.out_of_time():
            return None
        recorded = statuses(at, search.writes)
        kinds: dict = {}
        for value in values:
            if search.out_of_time():
                return None
            writes = _with(search.writes, at, ((add, int(value)),))
            kinds.setdefault(statuses(at, writes), int(value))
        for left, value in kinds.items():
            if left == recorded:
                continue
            what = f"write {_name(add)}={value} @{at}"
            writes = _with(search.writes, at, ((add, value),))
            reach = search.reach(masks, at, lost, cap, writes=writes)
            if reach >= lost + MARGIN and what not in exclude and reach != avoid:
                found = Candidate(what, masks=masks, first=at, prior=0.0, reach=reach)
                found.writes = writes
                return found
            leads = tuple(lost - d for d in drew if d < at)
            if not leads:
                continue
            prefix = what + " + "
            skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
            saved = search.writes
            search.writes = writes
            try:
                found = resync(search, masks, lost, limit, (((add, values),),), skip, avoid,
                               workers, sweep, None, small=True, later=[],
                               leads=leads)
            finally:
                search.writes = saved
            if found is not None:
                both = Candidate(prefix + found.what, masks=masks, first=min(at, found.first),
                                 prior=0.0, reach=found.reach)
                both.writes = found.writes
                return both
    return None


def scrolled(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
             exclude: frozenset = frozenset()) -> Candidate | None:
    """The d-pad as the video scrolls, where it scrolls within COST_SPAN of
    `lost`: from COST_SPAN before it to HORIZON after, each run's direction
    held from SCROLL_LEAD frames before its first scrolling frame to
    SCROLL_TAIL before its last, the d-pad's presses cleared from the first
    run to the last, or within each run only (a turn on the spot scrolls
    nothing), and another direction's held into a run whole; and each of
    those with the other buttons' presses within the
    runs dropped too (on the move they do nothing the video shows). The one
    that plays furthest past `lost` by MARGIN, no farther from the video
    before it than the labels' (LUCKY), or None. At 373,028 the video's
    player rode the bike north, then west, the town 4 px further on every
    other frame; the IDM, never shown a bike, read DOWN, RIGHT, A and
    START by turns: the video's scrolling played 643 frames on."""
    video = getattr(search.rep, "video", None)
    if video is None:
        return None
    stop = min(limit, lost + HORIZON)
    rides = scroll_runs(video, lost - COST_SPAN, stop)
    if not any(s <= lost + COST_SPAN for s, _, _ in rides):
        return None
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    pad = sum(1 << k for k in PAD)
    rest = (1 << len(BUTTONS)) - 1 & ~pad
    first = rides[0][0] - SCROLL_LEAD
    best = None
    for spanned in (True, False):
        for quiet in (False, True):
            out = masks.copy()
            if spanned:
                out[first:rides[-1][1] + 1] &= ~pad
            for s, e, k in rides:
                # A press held into the run goes whole, but for its own
                # direction's from the run on: a ride before the window
                # held into it is the same ride.
                for j in PAD:
                    for ps, pe in runs(out, j):
                        if ps <= e and pe > s - SCROLL_LEAD:
                            out[ps if j != k else max(ps, s - SCROLL_LEAD):pe] &= ~(1 << j)
                if quiet:
                    out[s - SCROLL_LEAD:e + 1] &= ~rest
                out[s - SCROLL_LEAD:e - SCROLL_TAIL + 1] |= 1 << k
            what = (f"scrolled {rides[0][0]}-{rides[-1][1]}" + ("" if spanned else " runs")
                    + (" quiet" if quiet else ""))
            if what in exclude or np.array_equal(out, masks) or search.out_of_time():
                continue
            reach = search.reach(out, first, lost, stop, cost_from=cost_from)
            if (reach >= lost + MARGIN and search.last_before <= before + LUCKY
                    and (best is None or reach > best.reach)):
                best = Candidate(what, masks=out, first=first, reach=reach)
                best.cost, best.before = search.last_cost, search.last_before
    return best


STEP_BACK = 600     # frames before a loss an NPC's step the emulator missed is looked for in
STEP_LEADS = (3, 2, 4, 1, 6, 8)   # frames before its patch is off a missed step starts
TURN_LAGS = (2, 4, 1, 6, 8, 12)   # frames after it a missed turn is written
NPC_PATCH = 20      # pixels of an NPC's 16x16 patch off the video's: not where the video's is


STEP_NEAR = 4       # writes nearer the video than the labels, short of MARGIN, completed


def _completed_near(search: Search, near: list, complete) -> Candidate | None:
    """The STEP_NEAR of `near` nearest the video before the loss (then
    furthest), completed by `complete`: the first that passes, or None."""
    if complete is None or not near or search.out_of_time():
        return None
    near.sort(key=lambda p: (p.before, -p.reach))
    return complete(near[:STEP_NEAR])


def stepped(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
            exclude: frozenset = frozenset(), complete=None) -> Candidate | None:
    """A step of an NPC that moves at random the emulator's did not take:
    its patch off the video's into the loss (`Search.missed_steps`), its
    movement delay written 1 and hRandomAdd -- which way it goes, read the
    frame it does -- each of 256, STEP_LEADS frames before the patch is
    off. The first lead's that plays furthest past `lost` by MARGIN, no
    farther from the video before it than the labels' (LUCKY), or None. At
    383,221 a Game Corner gambler stepped down in the video at 383,149; the
    emulator's stayed, in the player's way, 72 frames on. Neither his delay
    alone (when) nor the random bytes alone (which way) at the leads
    before the loss does it.
    Given `complete`, the STEP_NEAR writes of a lead nearest the video
    before the loss -- nearer than the labels by LUCKY, past the loss but
    short of MARGIN -- are completed first, before the write that plays
    furthest: at 585,935 a Pokemon Center boy written to step down sooner
    played 59 frames on, off the video's all along under the share's
    slack, into the player's way 300 frames later; written to face the
    counter, as the video's, he played 17 on, where the player's LEFT,
    held on into him, ends sooner. Turns too (604,845: a Route 24 boy
    turned down, as the video's, played 20 frames on)."""
    stop = min(limit, lost + HORIZON)
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    for first, k in search.missed_steps(masks, max(lost - STEP_BACK, search.judge_from), lost):
        delay = SPRITE_DELAYS + 16 * k
        # One that turns (STAY): the way it faces written TURN_LAGS frames
        # after its patch is off, its delay held or not -- a turn draws the
        # next delay as well, so one made to come with a random byte comes
        # again (477,454: a Route 6 trainer the video's faced down from
        # 477,437; the emulator's turned left at 477,440 and spotted the
        # player).
        if search._byte(SPRITE_MOVEMENTS + 16 * k) == RANDOM_MOVEMENTS[1]:
            for lag in TURN_LAGS:
                at, best, near = first + lag, None, []
                for (name, _, _, face), held in itertools.product(PLACES, (True, False)):
                    if search.out_of_time():
                        return best
                    what = f"turn sprite {k} {name}{' held' if held else ''} @{at}"
                    if what in exclude:
                        continue
                    pairs = ((SPRITE_PLACE[2] + 16 * k, face),)
                    pairs += ((delay, HELD_DELAY),) if held else ()
                    writes = _with(search.writes, at, pairs)
                    reach = search.reach(masks, at, lost, stop, writes=writes, cost_from=cost_from)
                    if (reach >= lost + MARGIN and search.last_before <= before + LUCKY
                            and (best is None or reach > best.reach)):
                        best = Candidate(what, masks=masks, first=at, reach=reach)
                        best.cost, best.before, best.writes = (search.last_cost, search.last_before,
                                                               writes)
                    elif lost <= reach < lost + MARGIN and search.last_before + LUCKY < before:
                        p = Candidate(what, masks=masks, first=at, reach=reach)
                        p.cost, p.before, p.writes = search.last_cost, search.last_before, writes
                        near.append(p)
                found = _completed_near(search, near, complete)
                if found is not None:
                    return found
                if best is not None:
                    return best
        # Near ones that only reach the loss too: a press the IDM missed may
        # be what plays on (1,140,928: a PIKACHU after a door kept where the
        # video's is, which the video's player then talks to with an A).
        for lead in STEP_LEADS:
            at, best, near = first - lead, None, []
            for r in range(256):
                if search.out_of_time():
                    return best
                what = f"write {_name(delay)}=1 {_name(RANDOM_BYTES[0])}={r} @{at}"
                if what in exclude:
                    continue
                writes = _with(search.writes, at, ((delay, 1), (RANDOM_BYTES[0], r)))
                reach = search.reach(masks, at, lost, stop, writes=writes, cost_from=cost_from)
                if (reach >= lost + MARGIN and search.last_before <= before + LUCKY
                        and (best is None or reach > best.reach)):
                    best = Candidate(what, masks=masks, first=at, reach=reach)
                    best.cost, best.before, best.writes = search.last_cost, search.last_before, writes
                elif lost <= reach < lost + MARGIN and search.last_before + LUCKY < before:
                    p = Candidate(what, masks=masks, first=at, reach=reach)
                    p.cost, p.before, p.writes = search.last_cost, search.last_before, writes
                    near.append(p)
            found = _completed_near(search, near, complete)
            if found is not None:
                return found
            if best is not None:
                return best
    return None


PUSH_BACK = 600     # frames before a loss a STRENGTH push cut short is looked for in
PUSH_SETTLE = 24    # frames after a d-pad run the player may still be stepping in
PUSH_HOLDS = (8, 16, 32)    # frames a push's button is held on for
PUSH_SOONER = (3, 6)        # ... and frames sooner it may start, alone
PUSH_NEAR = 4       # pushes nearer the video that lose sooner, each followed by the next
PUSH_DEPTH = 3      # pushes in a row at most


def pushed(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
           exclude: frozenset = frozenset()) -> Candidate | None:
    """A STRENGTH push the labels cut short (`Search.pushes`): its button
    held on PUSH_HOLDS frames more, alone (the run's other buttons let go,
    and started PUSH_SOONER frames sooner) or not. The furthest that plays
    MARGIN past `lost`, no farther from the video before it than the
    labels' (LUCKY) -- the nearest of those -- or None. At 1,338,944 in
    Victory Road the video's player held RIGHT into a boulder and pushed
    it; the labels let go as the step before ended, the emulator's boulder
    stayed, a boulder's patch off the video's 300 frames under the share's
    slack. Held on, it loses sooner: the next push (UP, read late as a tap
    with an A) is now in the way -- so one nearer the video up to where it
    loses (PUSH_NEAR, the most gained first) is followed by the next push,
    PUSH_DEPTH in a row at most. Started at the labels' tap, the walk after
    it is a frame off the video's, and plays on by luck; 5 frames sooner it
    is the video's."""
    found = _pushed(search, masks, lost, limit, window, exclude, PUSH_DEPTH, 0)
    return found[0] if found else None


def _pushed(search: Search, masks: np.ndarray, lost: int, limit: int, window: int,
            exclude: frozenset, depth: int, after: int) -> list:
    # Each that passes, the furthest first, then the nearest the video.
    stop = min(limit, lost + HORIZON)
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    passed, near = [], []
    for ended, k, first in search.pushes(masks, max(lost - PUSH_BACK, search.judge_from, after),
                                         lost):
        name = BUTTONS[k]
        tries = [(hold, False, 0) for hold in PUSH_HOLDS]
        tries += [(hold, True, sooner) for hold in PUSH_HOLDS for sooner in (0,) + PUSH_SOONER]
        for hold, alone, sooner in tries:
            if search.out_of_time():
                return sorted(passed, key=lambda c: (-c.reach, c.before))
            what = (f"push {name} {first}-{ended}+{hold}" + (" alone" if alone else "")
                    + (f" {sooner} sooner" if sooner else ""))
            if what in exclude:
                continue
            m = masks.copy()
            end = ended + 1 + hold
            m[ended + 1:end] = (m[ended + 1:end] & ~0xF) | 1 << k
            at = first - sooner if alone else ended + 1
            if alone:
                m[at:end] = 1 << k
            reach = search.reach(m, at, lost, stop, cost_from=cost_from)
            if reach >= lost + MARGIN and search.last_before <= before + LUCKY:
                c = Candidate(what, masks=m, first=at, reach=reach)
                c.cost, c.before = search.last_cost, search.last_before
                passed.append(c)
            elif depth > 1 and ended < reach < lost + MARGIN and reach != lost:
                # How far from the video up to where it loses, against the
                # labels' over the same frames.
                search.reach(m, at, reach, stop, cost_from=ended)
                gain = sum(c for u, c in search.base_cost.items() if ended <= u < reach) \
                    - search.last_before
                if gain > LUCKY:
                    p = Candidate(what, masks=m, first=at, reach=reach)
                    p.cost, p.after = gain, end
                    near.append(p)
    if passed:
        return sorted(passed, key=lambda c: (-c.reach, c.before))
    out = []
    for p in sorted(near, key=lambda c: -c.cost)[:PUSH_NEAR]:
        if search.out_of_time():
            break
        start = search.base(p.masks, p.first)
        found = _pushed(search, p.masks, start, limit, window, frozenset(), depth - 1, p.after)
        search.base(masks, p.first)
        for f in found[:PUSH_NEAR]:
            if search.out_of_time() or f.reach < lost + MARGIN:
                break
            at = min(p.first, f.first)
            reach = search.reach(f.masks, at, lost, stop, cost_from=cost_from)
            if reach >= lost + MARGIN and search.last_before <= before + LUCKY:
                both = Candidate(f"{p.what} + {f.what}", masks=f.masks, first=at, reach=reach)
                both.cost, both.before = search.last_cost, search.last_before
                out.append(both)
        if out:
            break
    return sorted(out, key=lambda c: (-c.reach, c.before))


ARRIVE_BACK = 600   # frames before a loss an NPC coming into view is looked for in
ARRIVE_LEAD = 40    # frames before it shows its place is written, while it is hidden
# A tile an NPC may have stepped to: (name, map y, map x, the way it then faces).
PLACES = (("up", -1, 0, 4), ("down", 1, 0, 0), ("left", 0, -1, 8), ("right", 0, 1, 12))
HELD_DELAY = 0x7F   # the longest movement delay the game draws after a step (and $7f)


def _places(movement: int, place: tuple) -> list[tuple[str, tuple]]:
    """Each SPRITE_PLACE an NPC that moves at random may have had in the
    video instead of `place`: one step to a tile next to it (a walker), or
    turned another way."""
    sy, sx, face, dy, dx, my, mx = place
    out = []
    if movement == RANDOM_MOVEMENTS[0]:
        out += [(name, (sy + 16 * y, sx + 16 * x, f, dy + y, dx + x, my + y, mx + x))
                for name, y, x, f in PLACES]
    out += [(f"face {name}", (sy, sx, f, dy, dx, my, mx)) for name, _, _, f in PLACES if f != face]
    return [(name, tuple(value & 0xFF for value in values)) for name, values in out]


def placed(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
           exclude: frozenset = frozenset()) -> Candidate | None:
    """An NPC that moves at random coming into view off the video's place
    (`Search.arrivals`, the latest first), written onto each tile next to
    his own or turned while still hidden: off the screen the game moves no
    NPC, so the video's has stood there since its last time in view. The
    first NPC's that plays furthest past `lost` by MARGIN, no farther from
    the video before it than the labels' (LUCKY), or None. At 384,838 a
    Game Corner gambler came into view at the screen's west edge a tile
    below the video's, and at 384,921 another, whom the video's player
    walks up to and talks to. Each place is tried again with the NPC's
    delay written HELD_DELAY: at 385,667 a gambler came into view a tile
    above the video's and walked on up when his delay ran out, where the
    video's stood for 200 frames."""
    stop = min(limit, lost + HORIZON)
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    before = sum(c for u, c in search.base_cost.items() if cost_from <= u < lost)
    for shown, k, at, movement, place in search.arrivals(masks, max(lost - ARRIVE_BACK, search.judge_from),
                                                         lost):
        best = None
        tries = [(f"place sprite {k} {name}{' held' if held else ''} @{at}", at,
                  tuple((a + 16 * k, value) for a, value in zip(SPRITE_PLACE, values))
                  + (((SPRITE_DELAYS + 16 * k, HELD_DELAY),) if held else ()))
                 for (name, values), held in itertools.product(_places(movement, place), (False, True))]
        # One that turns (STAY): coming into view the game draws its facing
        # and delay afresh, what was written while it was hidden gone -- so
        # it is turned the frame after it shows (477,454: a Route 6 trainer
        # came into view facing left and spotted the player, the video's
        # facing up).
        if movement == RANDOM_MOVEMENTS[1]:
            tries += [(f"face sprite {k} {name}{' held' if held else ''} @{shown + 1}", shown + 1,
                       ((SPRITE_PLACE[2] + 16 * k, face),)
                       + (((SPRITE_DELAYS + 16 * k, HELD_DELAY),) if held else ()))
                      for (name, _, _, face), held in itertools.product(PLACES, (False, True))]
        for what, at, pairs in tries:
            if search.out_of_time():
                return best
            if what in exclude:
                continue
            writes = _with(search.writes, at, pairs)
            reach = search.reach(masks, at, lost, stop, writes=writes, cost_from=cost_from)
            if (reach >= lost + MARGIN and search.last_before <= before + LUCKY
                    and (best is None or reach > best.reach)):
                best = Candidate(what, masks=masks, first=at, reach=reach)
                best.cost, best.before, best.writes = search.last_cost, search.last_before, writes
        if best is not None:
            return best
    return None


MEND_BACK = 600     # frames before a loss whose runs out of sync on their text are mended
ENDS_RUN = 2        # frames from a slack run's last a press that acted on it starts within


def _spans(frames) -> list[list[int]]:
    """Runs of consecutive frames, first to last: [[first, last], ...]."""
    spans = []
    for v in sorted(frames):
        if spans and v == spans[-1][1] + 1:
            spans[-1][1] = v
        else:
            spans.append([v, v])
    return spans


def _pressed(masks: np.ndarray, lo: int, hi: int) -> bool:
    """A button press starts on a frame from `lo` to `hi`."""
    lo, hi = max(lo, 1), min(hi, len(masks) - 1)
    return any(int(masks[t]) & ~int(masks[t - 1]) for t in range(lo, hi + 1))


def mended(search: Search, masks: np.ndarray, lost: int, limit: int, window: int = 300,
           exclude: frozenset = frozenset()) -> Candidate | None:
    """A tap in the ONSET_BEFORE frames before a run of frames the judge
    forgave on their text alone (a cursor, a letter), MEND_BACK at most
    before `lost`, that leaves fewer frames out of sync up to the run's end
    and loses sync no sooner than the labels -- alone, or with each set the
    last beam found that got further (`search.nearer`). The first that beats
    `lost` by MARGIN, no farther from the video from the tap to the loss
    than the labels' (LUCKY), or None: runs nearest the loss first, each
    one's taps nearest the video first, the latest of those. At 372,810 the video's player pressed SELECT on the
    BICYCLE at the bottom of a bag, its hollow cursor 16 frames forgiven
    350 frames before the loss, and SELECT again on the POTION at the top,
    which the IDM read as an A: the A swapped for SELECT there played 16
    frames on alone, the first SELECT alone none.
    Also a run in sync on the text check's slack alone that a press ends
    (one starts within ENDS_RUN of its last frame: the press acted on what
    the emulator showed), a tap mending it when it leaves no more frames out
    of sync and fewer on the slack. At 429,431 the labels missed the UP that
    moved a move menu's cursor from MEGA PUNCH to EMBER: the stale cursor's
    tiles matched the video's from before the UP up to the A, which picked
    MEGA PUNCH; that showed 380 frames on, past a turn near the video."""
    stop = min(limit, lost + HORIZON)
    since = forgiven(search, lost, window)
    cost_from = lost - COST_SPAN if since is None else min(lost - COST_SPAN, since)
    spans = _spans(v for v in search.text_only if lost - MEND_BACK <= v < lost)
    spans += [r for r in _spans(v for v in search.slacked if lost - MEND_BACK <= v < lost)
              if _pressed(masks, r[1] - ENDS_RUN, r[1] + ENDS_RUN)]
    for s, e in sorted(spans, key=lambda r: r[1], reverse=True):
        lo = max(s - ONSET_BEFORE, search.judge_from)
        off = sum(1 for u in range(lo, e + 1) if u in search.unsynced)
        slack = sum(1 for u in range(lo, e + 1) if u in search.slacked)
        # Nearness counts from where the tap goes, its run's frames among
        # them: at 372,810 the swap mode the first SELECT starts put 10
        # frames out of sync after the window, its 16 forgiven came back.
        near_from = min(cost_from, lo)
        before = sum(c for u, c in search.base_cost.items() if near_from <= u < lost)
        mends = []
        for k in range(len(BUTTONS)):
            for t in range(lo, s):
                if search.out_of_time():
                    return None
                if masks[t] >> k & 1 or (t > 0 and masks[t - 1] >> k & 1):
                    continue
                edited = _set(masks, k, t, t + TAP_FRAMES, True)
                if (search.reach(edited, t, lost, e + 1, cost_from=lo) == e + 1
                        and (search.last_off, search.last_slack) < (off, slack)):
                    mends.append((search.last_off, search.last_slack, search.last_cost, k, t,
                                  edited))
        # Of taps alike, the latest: a press shows within frames (the video's
        # SELECT at 372,441; the earliest that mends, 372,432).
        for _, _, _, k, t, edited in sorted(mends, key=lambda m: (m[0], m[1], m[2], -m[4])):
            what = f"add {BUTTONS[k]} {t}"
            sets = [Candidate(what, masks=edited, first=t)]
            sets += [Candidate(f"{what} + {c.what}", masks=_set(c.masks, k, t, t + TAP_FRAMES, True),
                               first=min(t, c.first)) for c in search.nearer]
            # ... and with a press that starts as the run ends dropped, one
            # button's at a time: it acted on the stale cursor (875,553: A and
            # B read at once on "Bring out which POKéMON?", the B cancelling
            # the pick; the B dropped alone, the A picks the one already out).
            for j in range(len(BUTTONS)):
                for ps, pe in runs(edited, j):
                    if e - ENDS_RUN <= ps <= e + 1 + ENDS_RUN:
                        sets.append(Candidate(f"{what} + drop {BUTTONS[j]} {ps}-{pe}",
                                              masks=_set(edited, j, ps, pe, False), first=t))
            for i, c in enumerate(sets):
                if c.what in exclude:
                    continue
                if search.out_of_time():
                    return None
                c.reach = search.reach(c.masks, c.first, lost, stop, cost_from=near_from)
                if c.reach >= lost + MARGIN and search.last_before <= before + LUCKY:
                    c.cost, c.before = search.last_cost, search.last_before
                    return c
                if i == 0 and c.reach < lost:
                    break                 # the tap alone loses sooner: not the video's
    return None


def _picks(masks: np.ndarray, at: int, low: int) -> list[int]:
    """The frames the last PICKS A presses of `masks` before `at` (from
    `low` on) began, the latest first: where an open menu's item is picked."""
    a = 1 << BUTTONS.index("a")
    pressed = np.flatnonzero((masks[low:at] & a) != 0) + low
    return [int(f) for f in pressed[::-1] if not masks[f - 1] & a][:PICKS]


def repair(search: Search, masks: np.ndarray, held_p: np.ndarray, onset_p: np.ndarray,
           lost: int, limit: int, max_edits: int, max_backtracks: int, width: int = 4,
           depth: int = 12, window: int = 300, max_window: int = 2400, cap: int = 400,
           stuck_budget: float | None = None, tiers=(), workers: int = 4, sweep=None,
           progress=None, progress_every: int = SAVE_EVERY):
    """Greedy repair with backtracking: (masks, video frame sync is lost at, edits).

    Each step takes the best set of edits at the current loss of sync
    (`beam`), widening the window up to `max_window` when none helps. When
    still none helps, the most recent sets are undone one at a time and the
    next-best set at that point is tried instead -- a weak early fix can put
    the emulator on a wrong track that only shows later. The
    furthest-reaching labels found are returned.
    A stuck point that takes more than `stuck_budget` CPU seconds, searching
    and backtracking, ends the run: a wall no edit passes (the tile
    animation at 13,048) is a stop, not hours of search.
    The furthest labels so far go to `progress(masks, lost, edits, writes)`
    each time they reach `progress_every` frames past the last it was given.
    """
    def size(tier):
        return int(np.prod([len(values) for _, values in tier]))

    # A tier made from memory at the write (the party's DVs) has no size yet.
    def small(tier):
        return getattr(tier, "small", False) if callable(tier) else size(tier) <= IN_PROCESS

    cheap = tuple(t for t in tiers if small(t))
    costly = tuple(t for t in tiers if not small(t))

    def completed(m, at, exclude, avoid):
        # A write that gains less than MARGIN, then the narrow beam from
        # where it loses sync: at 22,760 a random byte 160 frames back keeps
        # the girl beside the player, and an A 32 frames earlier talks to her.
        # Before the beam, a write of a small tier where the first one took
        # it past the loss, then at the nearest lead: at 135,890 the byte
        # that paralyses WEEDLE plays 18 frames on, into a shake the video
        # shows a frame later (a shift of 1, which 40 frames back would land
        # in the HP bar's drain).
        # Given `until`, none goes on past that clock.
        # Writes tied where they lose differ only after it, so first each of
        # the first SHALLOW gets one round (438,968: two water writes tie
        # where the player sticks behind Pikachu; the nearer change's deep
        # beams took the time, the other's UP 16 frames sooner plays on).
        def shallow(partials, until):
            if len(partials) < 2:
                return None
            for p in partials[:SHALLOW]:
                if search.out_of_time() or (until is not None and search.clock() >= until):
                    return None
                kept = search.writes
                search.writes = p.writes
                start = search.base(m, p.first)
                prefix = p.what + " + "
                skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
                found = beam(search, m, held_p, onset_p, start, limit, width, 1, window, cap,
                             skip, avoid)
                search.writes = kept
                search.base(m, p.first)
                if found is not None and found.reach >= at + MARGIN:
                    both = Candidate(prefix + found.what, masks=found.masks,
                                     first=min(p.first, found.first), prior=found.prior,
                                     reach=found.reach)
                    both.writes = found.writes if found.writes is not None else p.writes
                    return both
            return None

        def complete(partials, until=None):
            found = shallow(partials, until)
            if found is not None:
                return found
            for p in partials:
                if search.out_of_time() or (until is not None and search.clock() >= until):
                    return None
                kept, full = search.writes, search.deadline
                search.writes = p.writes
                start = search.base(m, p.first)
                if full is not None:
                    search.deadline = search.clock() + (full - search.clock()) / 2
                if until is not None:
                    search.deadline = until if full is None else min(search.deadline, until)
                prefix = p.what + " + "
                skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
                found = None
                if cheap:
                    found = resync(search, m, start, limit, cheap, skip, avoid, small=True,
                                   later=[], leads=(start - at, RESYNC_LEADS[0]))
                # A run of taps read as a hold, before the beam: a replay a
                # frame tried (665,911: DOWN down the bag a cut changed).
                # Half the write's time at most: the beam after it gets the
                # rest (1,127,675: the taps took 925 of the 2,400 CPU-s
                # after the party menu's cursor written, the beam 24 s;
                # alone it drops the B and adds the A in two rounds).
                if found is None:
                    mine = search.deadline
                    if mine is not None:
                        search.deadline = search.clock() + (mine - search.clock()) / 2
                    found = tapped(search, m, start, limit, window, skip)
                    search.deadline = mine
                if found is None:
                    found = beam(search, m, held_p, onset_p, start, limit, width, depth, window,
                                 cap, skip, avoid)
                # ... and the small tiers after each edit the beam got nearer
                # the video but short of MARGIN (604,845: the boy turned
                # down, the A closing the girl's talk 3 frames sooner, 8
                # frames on, then the flowers' animation phase).
                # Each at its own loss: the write shows past it. The closer
                # too, furthest first: the nearer keep one edit a button
                # (604,845: the A's end 2 frames sooner, no further, took
                # the place of its start 3 frames sooner).
                these = {c.what: c for c in search.nearer + search.closer if c.reach > start}
                for q in (sorted(these.values(), key=lambda c: -c.reach)[:SHALLOW]
                          if found is None and cheap else ()):
                    if search.out_of_time():
                        break
                    found = written(m, max(start, q.reach), [q], skip, avoid, cheap)
                    if found is not None:
                        break
                search.deadline, search.writes = full, kept
                search.base(m, p.first)
                if found is not None and found.reach >= at + MARGIN:
                    both = Candidate(prefix + found.what, masks=found.masks,
                                     first=min(p.first, found.first), prior=found.prior,
                                     reach=found.reach)
                    both.writes = found.writes if found.writes is not None else p.writes
                    return both
            return None
        return complete

    def topped(m, at, exclude, avoid):
        # A write that gains less than MARGIN, then the small tiers where it
        # loses and each lead back from there, no beam: at 1,419,207 SURF's
        # damage played 21 frames on, into the text the video's game, slower
        # over the wave (959,587), printed 18 frames later -- a shift before
        # the HP bar's drain, 80 frames back, plays 900 frames on. The
        # beams and the tiers at the loss took the budget, and the damage
        # was never tried again.
        def complete(partials, until=None):
            for p in partials[:SHALLOW]:
                if search.out_of_time() or (until is not None and search.clock() >= until):
                    return None
                kept = search.writes
                search.writes = p.writes
                start = search.base(m, p.first)
                prefix = p.what + " + "
                skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
                found = resync(search, m, start, limit, cheap, skip, avoid, small=True, later=[],
                               leads=tuple(dict.fromkeys((start - at, *RESYNC_LEADS))))
                search.writes = kept
                search.base(m, p.first)
                if found is not None and found.reach >= at + MARGIN:
                    both = Candidate(prefix + found.what, masks=found.masks,
                                     first=min(p.first, found.first), prior=found.prior,
                                     reach=found.reach)
                    both.writes = found.writes if found.writes is not None else p.writes
                    return both
            return None
        return complete if cheap else None

    def written(m, at, nearer, exclude, avoid, which=None, large=False, complete=False):
        # An edit that got nearer the video but no further, then a write of
        # a small tier (of `which`, or of all): at 52,257 an A 7 frames
        # earlier starts the talk to Pikachu, and only then does its
        # happiness (95, where the video's is over 100) show. With `large`,
        # the large tiers too, a register at a time -- first the random
        # bytes at each edit's draws, what the draws after drew kept
        # (348,948: the A on "Critical hit!" 8 frames earlier, then
        # SPEAROW's LEER, drawn as the turn began). NEARER_FIRST at most,
        # the widening waits. Each lead counts back from the edit's own loss
        # where that is sooner.
        def given(p, tiers_here, **how):
            prefix = p.what + " + "
            differ = np.flatnonzero(p.masks != m)
            if not differ.size:
                return None
            skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
            # With `complete`, a write short of MARGIN is completed on the
            # edit's own labels.
            found = resync(search, p.masks, at, limit, tiers_here, skip,
                           avoid, workers, sweep, small=not large, later=[],
                           edited=(int(differ[0]), int(differ[-1])),
                           complete=completed(p.masks, at, skip, avoid) if complete else None, **how)
            if found is None:
                return None
            # A completed write's beam edits its labels too.
            masks = found.masks if getattr(found, "masks", None) is not None else p.masks
            both = Candidate(prefix + found.what, masks=masks,
                             first=min(p.first, found.first), prior=p.prior,
                             reach=found.reach)
            both.writes = found.writes
            return both

        full = search.deadline
        if full is not None:
            search.deadline = search.clock() + min((full - search.clock()) / 2, NEARER_FIRST)
        try:
            # Nearest lead and cheapest tier first, every edit at each -- a
            # tier read from the video before any: one write (295,489: the A
            # on "gained 196 EXP. Points!" 8 frames earlier, then the EXP
            # "IVYSAUR grew to level 17!" needs; the random bytes' and the
            # NPCs' sweeps took the time first).
            read = tuple(t for t in tiers if hasattr(t, "look"))
            order = which or read + tuple(t for t in cheap + costly if t not in read)
            # Tiers made from memory that are a few values, at each edit,
            # before the sweeps of each (433,342: the A that picks DOUBLE
            # KICK, then the speed that moves NIDOQUEEN first -- the random
            # bytes' sweeps at the edits took the budget first).
            few = tuple(t for t in order if callable(t) and getattr(t, "small", False))
            # The open menu's item at the edit's own last A presses first, as
            # at the labels' (1,037,304: the DOWN 16 frames sooner lost sync
            # sooner, then EXIT, the Safari Zone menu's 6, at its A 20
            # frames on; at a lead's frame the menu was not yet open, and
            # the 7 written instead, under the box, walled 1,037,603).
            for p in nearer if large and MENU_ITEM in few else ():
                if search.out_of_time():
                    return None
                picks = _picks(p.masks, at, max(at - RESYNC_LEADS[-1], at - HORIZON, 1))
                found = given(p, (MENU_ITEM,), leads=tuple(at - f for f in picks)) if picks else None
                if found is not None:
                    return found
            for p in nearer if large and few else ():
                if search.out_of_time():
                    return None
                found = given(p, few)
                if found is not None:
                    return found
            for p in nearer if large else ():
                if search.out_of_time():
                    return None
                found = given(p, order, kept=True)
                if found is not None:
                    return found
            for lead, tier, p in itertools.product(RESYNC_LEADS, order, nearer):
                if search.out_of_time():
                    return None
                found = given(p, (tier,), leads=(lead + at - min(at, p.reach),))
                if found is not None:
                    return found
            return None
        finally:
            search.deadline = full

    def find(m, at, exclude, avoid=None):
        # Cheapest first: the narrow beam, then the resyncs -- small tiers
        # here (the tile tier is 168 replays), large ones on workers (the
        # random bytes' 65,536 take about a minute), and writes an edit
        # completes -- then the wider beams: widening to 2,400 frames can
        # take half an hour, and has rarely found an edit. The whole sweeps of
        # the large tiers wait for the first widening: at 51,620 the A that
        # chose HEAL, 590 frames back, took a 600-frame beam 36 CPU-s, and
        # the random bytes' 65,536 had taken the rest -- no whole sweep has
        # yet found a write.
        w, whole = window, []
        # The d-pad as the video scrolls, first: a few replays, where the
        # narrow beam can take its whole 600 CPU-s on a ride the IDM misread
        # (373,028: the bike, which it was never shown).
        found = scrolled(search, m, at, limit, window, exclude)
        if found is not None and found.reach != avoid:
            return found
        # The damage alone, right after the game last worked it out: a few
        # hundred replays, where the narrow beam and the other tiers used the
        # whole budget before the full resync reached it (507,265: SLOWPOKE's
        # HP after THUNDERSHOCK, 39 in the video, 47 in the emulator). Only
        # the last: a turn's further back replays the most frames (128,356).
        # Not where a damage more than the HP left was cut down to it as it
        # was taken, too late to write (1,373,389: THUNDERBOLT's critical hit
        # KO'd DEWGONG, 318 frames after the roll).
        if tiers:
            deepest = at - RESYNC_LEADS[-1]
            ends = sorted((d + 1 for d in search.worked
                           if d + 1 not in search.worked and deepest <= d + 1 < at
                           and not _cut(search, d + 1)),
                          reverse=True)[:1]
            if ends:
                found = resync(search, m, at, limit, (DAMAGE_ALONE,), exclude,
                               avoid, workers, sweep, topped(m, at, exclude, avoid), small=True,
                               later=[], leads=tuple(at - e for e in ends))
                if found is not None or search.out_of_time():
                    return found
                # ... then with the critical hit the other way (723,725).
                found = resync(search, m, at, limit, (CRITICAL_DAMAGE,), exclude,
                               avoid, workers, sweep, topped(m, at, exclude, avoid), small=True,
                               later=[], leads=tuple(at - e for e in ends))
                if found is not None or search.out_of_time():
                    return found
            # ... then hRandomAdd alone at the draws just before that turn's
            # damage, where the enemy picked its move as the turn began
            # (527,314: MEOWTH's GROWL, drawn 327 frames before the loss; the
            # small tiers and the tied sets used the budget first).
            adds = [values for tier in tiers if not callable(tier)
                    for a, values in tier if a == RANDOM_BYTES[0]]
            starts = sorted((d for d in search.worked
                             if d - 1 not in search.worked and deepest <= d < at), reverse=True)[:1]
            drew = sorted({d for s in starts for d in search.draws
                           if s - DRAW_SPAN <= d <= s and deepest <= d}, reverse=True)[:DRAWS]
            if adds and drew:
                found = resync(search, m, at, limit, (((RANDOM_BYTES[0], adds[0]),),), exclude,
                               avoid, workers, sweep, None, small=True, later=[],
                               leads=tuple(at - d for d in drew))
                if found is not None or search.out_of_time():
                    return found
            if adds and starts:
                # ... and the draws after that turn's damage, where a side
                # effect was drawn: each status they can leave written, and
                # on each the turn's draws again (1,094,116: THUNDERBOLT
                # paralyzed HYPNO on the draw 262 frames after the move was
                # drawn, HYPNO's CONFUSION the video's HEADBUTT; both show
                # on one frame, so a write at either alone plays no further).
                # Where the turn drew nothing near its start too: GRIMER's
                # DISABLE at 1,190,216, its draw 50 frames after the damage,
                # the turn's own 327 before it.
                after = sorted((d for d in search.draws if starts[0] < d < at), reverse=True)[:DRAWS]
                if after:
                    found = side_effects(search, m, at, limit, adds[0], after, drew, exclude,
                                         avoid, workers, sweep)
                    if found is not None or search.out_of_time():
                        return found
            # ... then hRandomSub alone at the draw that met the last wild
            # POKéMON, which picked its slot: species and level (736,202: a
            # GASTLY at L25 in the video, L23 in the emulator, met 440
            # frames before the loss). The full resync sweeps it only after
            # widening.
            subs = [values for tier in tiers if not callable(tier)
                    for a, values in tier if a == RANDOM_BYTES[1]]
            met = sorted((b for b in search.met if deepest <= b < at), reverse=True)[:1]
            drew = [max([d for d in near if d in search.checks] or near)
                    for b in met
                    for near in [[d for d in search.draws if b - ONSET_BEFORE <= d <= b]] if near]
            if subs and drew:
                found = resync(search, m, at, limit, (((RANDOM_BYTES[1], subs[0]),),), exclude,
                               avoid, workers, sweep, None, small=True, later=[],
                               leads=tuple(at - d for d in drew))
                if found is not None or search.out_of_time():
                    return found
            # ... then the tiles' animation stopped just after that battle
            # began, on each of the STILL_AFTER frames: the video's water
            # stopped turning as ARTICUNO's flash began, the emulator's
            # turned on through it (1,161,566). No tier's lead falls in the
            # few frames that stop it on the video's turn.
            still = [b + k for b in met for k in STILL_AFTER if b + k < at]
            if still:
                found = resync(search, m, at, limit, (STILL_TILES,), exclude, avoid, workers,
                               sweep, None, small=True, later=[],
                               leads=tuple(at - f for f in still))
                if found is not None or search.out_of_time():
                    return found
            # ... then the open menu's item at the labels' last A presses,
            # PICKS at most, where each picked: the cursor's arrow a row off
            # may not lose sync, and what it picked show much later (897,302:
            # the party menu's A 250 frames before the switch's "Go!"
            # showed WARTORTLE, the video's NIDOQUEEN two DOWNs on).
            if MENU_ITEM in tiers:
                a = 1 << BUTTONS.index("a")
                picks = _picks(m, at, max(deepest, at - HORIZON, 1))
                if picks:
                    found = resync(search, m, at, limit, (MENU_ITEM,), exclude, avoid, workers,
                                   sweep, completed(m, at, exclude, avoid), small=True,
                                   later=[], leads=tuple(at - f for f in picks))
                    if found is not None or search.out_of_time():
                        return found
                # ... and where the A was held with B, the B (which cancels)
                # dropped from that press (904,815: the labels' A+B in the
                # party menu cancelled it; the video's A picked NIDOQUEEN).
                b = 1 << BUTTONS.index("b")
                for f in (f for f in picks if m[f] & b):
                    end = f
                    while end < at and m[end] & a:
                        end += 1
                    what = f"drop b {f}-{end}"
                    if what in exclude:
                        continue
                    dropped = m.copy()
                    dropped[f:end] &= ~b
                    # The B dropped alone first: where the cursor was already
                    # on the video's item, an item written at the A picks
                    # another, and that shows only later (1,081,029: the
                    # arrow on NIDOQUEEN, CHARIZARD written; "Go!" 250
                    # frames on showed it).
                    reach = search.reach(dropped, f, at, limit, end - 1)
                    if reach >= at + MARGIN:
                        found = Candidate(what, masks=dropped, first=f, reach=reach)
                        found.cost, found.before = search.last_cost, search.last_before
                        return found
                    if search.out_of_time():
                        return None
                    prefix = what + " + "
                    skip = frozenset(e[len(prefix):] for e in exclude if e.startswith(prefix))
                    found = resync(search, dropped, at, limit, (MENU_ITEM,), skip, avoid, workers,
                                   sweep, None, small=True, later=[], leads=(at - f,),
                                   edited=(f, end - 1))
                    if found is not None:
                        masks = found.masks if getattr(found, "masks", None) is not None else dropped
                        both = Candidate(prefix + found.what, masks=masks,
                                         first=min(f, found.first), prior=found.prior,
                                         reach=found.reach)
                        both.writes = found.writes
                        return both
                    if search.out_of_time():
                        return None
            # Tiers read from the video near the loss (the party a battle's
            # box shows) are shown this one, and tried alone, the labels as
            # they are, what plays on but short of MARGIN completed: a value
            # a lead (629,851: WARTORTLE's level-up made with the stat exp
            # its box shows played 384 frames on; after each of the 8 edits
            # nearer it lost, and the tied edits' small tiers took the
            # budget before the resync of every tier wrote it alone). Before
            # the beam and the searches after it: at 878,483 WARTORTLE's
            # box again, its one value never tried, the taps, the mends and
            # the steps used the budget first.
            # Half of what is left, READ_FIRST at most: at 880,576 the party
            # box's write played to the loss and no further at each lead, and
            # completing each, the taps used the whole budget before the
            # counters were written after the dropped B.
            read = tuple(t for t in tiers if hasattr(t, "look"))
            for tier in read:
                tier.look(at)
            if read:
                full = search.deadline
                if full is not None:
                    search.deadline = search.clock() + min((full - search.clock()) / 2, READ_FIRST)
                # Where nothing completes it, the furthest write of what the
                # screen shows that plays past the loss at all is kept: the
                # next loss gets the beam (891,402: the SUPER POTIONs' count
                # the bag shows played 5 frames on; the UP and the B closing
                # the bag after it took the beam more than this step had).
                past = []
                complete = completed(m, at, exclude, avoid)

                def keeping(partials, until=None):
                    past.extend(p for p in partials if p.reach > at)
                    return complete(partials, until)

                found = resync(search, m, at, limit, read, exclude, avoid, workers, sweep,
                               keeping, small=True, later=[])
                search.deadline = full
                if found is None and past:
                    found = max(past, key=lambda p: (p.reach, -p.cost))
                if found is not None or search.out_of_time():
                    return found
            # Then the small tiers made from memory (a battle's picked moves,
            # counters, a miss), alone, what plays on completed, READ_FIRST
            # at most: at 895,287 WEEZING's SMOG written played 7 frames on,
            # to the miss the video's shows; the taps and the mends used the
            # budget before any of them.
            few = tuple(t for t in cheap if callable(t) and getattr(t, "small", False)
                        and not hasattr(t, "look"))
            if few:
                full = search.deadline
                if full is not None:
                    search.deadline = search.clock() + min((full - search.clock()) / 2, READ_FIRST)
                found = resync(search, m, at, limit, few, exclude, avoid, workers, sweep,
                               completed(m, at, exclude, avoid), small=True, later=[])
                search.deadline = full
                if found is not None or search.out_of_time():
                    return found
        while True:
            # The narrow beam gets half of what is left while resyncs wait,
            # NARROW_FIRST at most: in a battle's text it can take a whole
            # budget by itself.
            full = search.deadline
            if w == window and tiers and full is not None:
                search.deadline = search.clock() + min((full - search.clock()) / 2, NARROW_FIRST)
            found = beam(search, m, held_p, onset_p, at, limit, width, depth, w, cap,
                         exclude, avoid)
            search.deadline = full
            if found is not None or search.out_of_time():
                return found
            if w == window:
                # The d-pad as the video scrolls after each edit that got
                # nearer the video (479,128: the A that closes "RED got on
                # the BICYCLE!" 4 frames sooner loses where the labels do;
                # the ride north is the scroll's).
                for p in list(search.closer):
                    if search.out_of_time():
                        return None
                    start = search.base(p.masks, p.first)
                    rode = scrolled(search, p.masks, start, limit, window,
                                    frozenset(e[len(p.what) + 3:] for e in exclude
                                              if e.startswith(p.what + " + ")))
                    search.base(m, p.first)
                    if rode is not None and rode.reach >= at + MARGIN and rode.reach != avoid:
                        both = Candidate(f"{p.what} + {rode.what}", masks=rode.masks,
                                         first=min(p.first, rode.first), prior=p.prior,
                                         reach=rode.reach)
                        both.writes = p.writes
                        return both
                # The tiers made from memory that are a few values (a battle's
                # counters), after each edit the beam played past the loss,
                # before the taps: at 880,576 the B dropped from the A+B on
                # THUNDERBOLT played 6 frames on, to "PIKACHU is confused!"
                # where the emulator's counter ran out, and the taps used the
                # budget first.
                few = tuple(t for t in cheap if callable(t) and getattr(t, "small", False))
                past = [p for p in search.nearer if p.reach > at]
                if few and past:
                    found = written(m, at, past, exclude, avoid, few)
                    if found is not None or search.out_of_time():
                        return found
                # A STRENGTH push the labels cut short, far back: a few replays,
                # only where a boulder is in front of the player (1,338,944).
                found = pushed(search, m, at, limit, window, exclude)
                if found is not None and found.reach != avoid:
                    return found
                if search.out_of_time():
                    return None
                # A run of taps the IDM read as a hold of another button, before
                # the resyncs: a replay a frame tried, where a sweep is thousands
                # (372,194: DOWN down a bag's list, read as UP held).
                full = search.deadline
                if tiers and full is not None:
                    search.deadline = search.clock() + min((full - search.clock()) / 2,
                                                           TAPPED_FIRST)
                found = tapped(search, m, at, limit, window, exclude)
                search.deadline = full
                if found is not None and found.reach != avoid:
                    return found
                if search.out_of_time():
                    return None
                # A press whose only sign the judge forgave, far back, with one
                # near the loss (372,810: a bag's SELECT swap, read as an A).
                found = mended(search, m, at, limit, window, exclude)
                if found is not None and found.reach != avoid:
                    return found
                if search.out_of_time():
                    return None
                # An NPC that came into view off the video's place, moved there
                # while hidden (384,838: a gambler who stepped on an earlier
                # visit): a few replays each, before the steps' sweep of 1,536
                # each (385,667: five NPCs' steps took the budget).
                found = placed(search, m, at, limit, window, exclude)
                if found is not None and found.reach != avoid:
                    return found
                if search.out_of_time():
                    return None
                # An NPC's step the emulator's did not take, started where the
                # video's patch shows it (383,221: a Game Corner gambler).
                found = stepped(search, m, at, limit, window, exclude,
                                complete=completed(m, at, exclude, avoid))
                if found is not None and found.reach != avoid:
                    return found
                if search.out_of_time():
                    return None
            if w == window and tiers:
                nearer, sooner, tied = list(search.nearer), list(search.sooner), list(search.tied)
                # The tiers read from the video (shown the loss, and tried
                # alone, before the beam), after each edit that got nearer,
                # before the sweeps use the budget: a write a lead (112,740:
                # an A on ITEM opens the bag, whose POTIONs the video's
                # player has 7 of).
                read = tuple(t for t in tiers if hasattr(t, "look"))
                if read and nearer:
                    found = written(m, at, nearer, exclude, avoid, read)
                    if found is not None or search.out_of_time():
                        return found
                # ... and after the beam's furthest sets of more edits than
                # one, short of MARGIN, completed (663,605: UP and A open the
                # party menu, where the party a cut changed shows; then the
                # labels' A on it is the video's DOWN to IVYSAUR).
                further = [c for c in search.further if " + " in c.what]
                if read and further:
                    found = written(m, at, further, exclude, avoid, read, complete=True)
                    if found is not None or search.out_of_time():
                        return found
                # The tiers made from memory that are a few values, after
                # each edit that lost sync where the labels do (433,342: the
                # A that picks DOUBLE KICK, then NIDOQUEEN's speed).
                few = tuple(t for t in tiers if callable(t) and getattr(t, "small", False))
                if few and search.tied:
                    found = written(m, at, list(search.tied), exclude, avoid, few)
                    if found is not None or search.out_of_time():
                        return found
                # ... and with a write of a small tier of values, after that
                # write alone (and completed), what plays on but short of MARGIN completed by
                # the beam (476,855: the START dropped, then the water's
                # turn, 15 frames on; then LEFT held on -- each of the three
                # alone gains nothing). Before the sweeps use the budget.
                small_values = tuple(t for t in cheap if not callable(t))
                if small_values and tied:
                    found = resync(search, m, at, limit, small_values, exclude, avoid, workers,
                                   sweep, completed(m, at, exclude, avoid), small=True, later=[])
                    if found is not None or search.out_of_time():
                        return found
                    found = written(m, at, tied, exclude, avoid, small_values, complete=True)
                    if found is not None or search.out_of_time():
                        return found
                # Then each edit that plays past the loss, with a write of
                # any tier (117,466: an A when the video's player picks DOUBLE
                # KICK plays on to where ONIX's move shows, which hRandomAdd
                # picks then).
                past = [p for p in nearer if p.reach > at]
                # ... those the IDM doubts after those it reads far likelier
                # that lost sync sooner: an edit it doubts may play on by
                # luck (397,106: an UP before the A moved the cursor to
                # GROWL, under 1 % of the screen; with a write it played to
                # "NIDORINA used GROWL!", 228 frames on, where nothing
                # passed). Each group's leads before the next group's: the
                # draws the labels made come after an earlier press's own
                # (the A's, 4 frames before the labels' pick, which the UP's
                # write went in at).
                doubted = [p for p in past if p.prior < 0]
                trusted = [p for p in past if p.prior >= 0]
                for these in (trusted, search.likelier, doubted):
                    if these:
                        found = written(m, at, these, exclude, avoid, large=True)
                        if found is not None or search.out_of_time():
                            return found
                # ... and each that lost sync sooner with fewer frames out of
                # sync before it, with a write at its own loss (294,924: the
                # UP that picks VINE WHIP, then the random bytes that pick
                # ONIX's TACKLE).
                if sooner:
                    found = written(m, at, sooner, exclude, avoid, large=True)
                    if found is not None or search.out_of_time():
                        return found
                found = resync(search, m, at, limit, cheap + costly, exclude, avoid, workers,
                               sweep, completed(m, at, exclude, avoid), later=whole)
                if found is not None or search.out_of_time():
                    return found
                found = written(m, at, nearer, exclude, avoid)
                if found is not None or search.out_of_time():
                    return found
            if whole and (w > window or w >= max_window):
                found = whole.pop()()
                if found is not None or search.out_of_time():
                    return found
            if w >= max_window:
                return None
            w = min(2 * w, max_window)
            print(f"  nothing within {w // 2} frames: widening to {w}", flush=True)

    # stack entries: (masks before the edit, sync lost before it, edit, tried
    # edits, state writes before it)
    stack: list[tuple[np.ndarray, int, Candidate, set, dict]] = []
    best = (masks, lost, [])
    search.best_writes = dict(search.writes)
    backtracks = 0
    budget_from = None       # the loss the running budget started at
    handed = lost            # the reach `progress` was last given
    failed: set = set()      # winners at this loss whose own replay gained nothing
    while lost < limit and len(stack) < max_edits:
        t, cpu = time.time(), time.process_time()
        # A wall's budget is its own: it starts afresh only once the loss has
        # moved MARGIN past where it last started -- not when backtracking
        # commits an alternative that reaches the same wall.
        if stuck_budget is not None and (budget_from is None or lost >= budget_from + MARGIN):
            search.deadline, budget_from = search.clock() + stuck_budget, lost
        winner = find(masks, lost, frozenset(failed))
        tried: set = set()
        if winner is None:
            # Undo edits until one has an untried alternative that helps.
            undone_first = lost
            while (stack and winner is None and backtracks < max_backtracks
                   and not search.out_of_time()):
                masks, lost, undone, tried, search.writes = stack.pop()
                undone_first = min(undone_first, undone.first)
                tried.add(undone.what)
                backtracks += 1
                search.base(masks, undone_first)
                winner = find(masks, lost, frozenset(tried | failed), undone.reach)
                print(f"  backtrack: undo {undone.what} -> "
                      f"{winner.what if winner else 'no alternative'}", flush=True)
            if winner is None:
                why = (f"over its {stuck_budget:.0f} CPU-s budget" if search.out_of_time()
                       else f"no set of edits plays {MARGIN} frames longer")
                print(f"stuck at video frame {best[1]}: {why}", flush=True)
                break
            first = min(winner.first, undone_first, lost)
        else:
            first = min(winner.first, lost)
        stack.append((masks, lost, winner, tried, dict(search.writes)))
        masks = winner.masks
        if winner.writes is not None:
            search.writes = winner.writes
        new_lost = search.base(masks, first)
        # CPU seconds as well: at nice 19 on battery, wall-clock time is
        # mostly time the job was not run.
        print(f"{winner.what:32s} sync {lost} -> {new_lost}  ({time.time() - t:.0f}s, "
              f"{time.process_time() - cpu:.0f} cpu-s, {search.played} frames played)", flush=True)
        if new_lost <= lost:
            # Replayed, it gains nothing: undone, and not taken again here
            # (137,691: a sweep's workers judged no HP bars, and one write
            # was taken six times, sync 137,691 -> 137,691).
            masks, lost, _, _, search.writes = stack.pop()
            search.base(masks, first)
            failed.add(winner.what)
            continue
        failed = set()
        lost = new_lost
        if lost > best[1]:
            best = (masks, lost, [{"edit": e.what, "at": e.first, "lost_before": lb,
                                   "prior": round(e.prior, 3)} for _, lb, e, _, _ in stack])
            search.best_writes = dict(search.writes)
            if progress is not None and lost >= handed + progress_every:
                progress(*best, dict(search.best_writes))
                handed = lost
    return best


def fresh_reach(make_replayer, masks: np.ndarray, first: int, limit: int, judge_from: int,
                run: int = RUN, writes: dict | None = None) -> int:
    """Where a new emulator (`make_replayer()`), replaying `masks` from the
    anchor under the search's own rule, first loses sync. The search's
    chain of save states is bookkeeping, and PyBoy's save states have lost
    state before (the input latch): what is written as verified is this."""
    replayer = make_replayer()
    search = Search(replayer, replayer.save(), limit, run, judge_from)
    search.writes = dict(writes or {})
    return search.play(replayer.save(), masks, limit)


def should_write(labels, first: int, lost: int) -> bool:
    """False when the labels file already holds a verified reach from
    `first` -- buttons alone or given state writes -- at least as long as
    `lost`: a weaker run must not overwrite it."""
    if "verified" not in labels:
        return True
    held = labels["verified"][first:]
    if "verified_resync" in labels:
        held = held | labels["verified_resync"][first:]
    existing = first + (int(np.argmin(held)) if not held.all() else len(held))
    return lost > existing


def rebuild_from_screens(pyboy, h5, first: int, frames: int, rom: bytes, symbols,
                         step: int = 4) -> dict:
    """Set the party and the bag that the video's own screens show in
    [first, first + frames): the first party menu read the same on two
    frames `step` apart; after it, the moves a battle's menu lists for a
    member (and the PP shown for each), or else the field moves its submenu
    lists; and the first item list. A door's save state has its own party
    and bag; the player's are on screen when they open them."""
    from poke.party import items_by_name, moves_by_name, set_bag, set_field_moves, set_moves, set_party
    from poke.screen_text import font
    from poke.screens import bag_screen, battle_moves, party_screen, party_submenu
    from scripts.sync_opening import text_classes

    glyphs, classes = font(rom, symbols), text_classes(h5["colours"][:])
    items, move_ids = items_by_name(rom, symbols), moves_by_name(rom, symbols)

    def member(name):
        # The member by name: the player may have switched the party since
        # the first read, whose slots everything is kept by.
        named = [k for k, mon in enumerate(out["party"]) if name and mon["name"].startswith(name)]
        return named[0] if len(named) == 1 else None

    out: dict = {}
    previous = None
    for start in range(first, first + frames, 2048):
        block = video_frames(h5, start, min(2048, first + frames - start))
        for i in range(0, len(block), step):
            v = start + i
            if "party" not in out:
                party = party_screen(block[i], classes, glyphs)
                if party and party == previous:
                    out.update(party=party, party_frame=v,
                               guessed=set_party(pyboy, rom, symbols, party))
                previous = party
            else:
                shown = party_submenu(block[i], classes, glyphs)
                slot = member(shown[1]) if shown else None
                if slot is not None:
                    out.setdefault("field_moves", {}).setdefault(slot, shown[2])
                fight = battle_moves(block[i], classes, glyphs)
                slot = member(fight[0]) if fight else None
                if slot is not None and all(n in move_ids for n in fight[1]):
                    out.setdefault("moves", {}).setdefault(slot, fight[1])
                    if out["moves"][slot] == fight[1]:
                        out.setdefault("pp", {}).setdefault(slot, {}).setdefault(fight[2], fight[3])
            if "bag" not in out:
                # Only names that are items: the START menu's OPTION is a list too.
                bag = [(name, q) for name, q in bag_screen(block[i], classes, glyphs) or []
                       if name in items]
                if bag:
                    set_bag(pyboy, rom, symbols, bag)
                    out.update(bag=bag, bag_frame=v)
    for slot, moves in out.get("field_moves", {}).items():
        set_field_moves(pyboy, rom, symbols, slot, moves)
    for slot, moves in out.get("moves", {}).items():
        set_moves(pyboy, rom, symbols, slot, moves, out["pp"].get(slot))
    return out


def apply_rebuilt(pyboy, rebuilt: dict, rom: bytes, symbols) -> None:
    """Write what `rebuild_from_screens` read into another emulator: the
    fresh replay that confirms a window must start from the same state.
    Takes it as returned or read back from a report's JSON."""
    from poke.party import set_bag, set_field_moves, set_moves, set_party

    if rebuilt.get("party"):
        set_party(pyboy, rom, symbols, rebuilt["party"])
    if rebuilt.get("bag"):
        set_bag(pyboy, rom, symbols, [tuple(item) for item in rebuilt["bag"]])
    for slot, moves in rebuilt.get("field_moves", {}).items():
        set_field_moves(pyboy, rom, symbols, int(slot), moves)
    pp = {int(slot): {int(i): left for i, left in shown.items()}
          for slot, shown in rebuilt.get("pp", {}).items()}
    for slot, moves in rebuilt.get("moves", {}).items():
        set_moves(pyboy, rom, symbols, int(slot), moves, pp.get(int(slot)))


def write_repair(labels, key: str, masks: np.ndarray, first: int, lost: int, limit: int,
                 name: str, edits: int, writes: dict | None = None) -> None:
    """Store a run's buttons and state writes over everything it replayed,
    [first, limit), and mark what it verified -- and only that: from `first`
    on, older claims and writes are cleared, so a rerun under a stricter
    check cannot inherit an earlier run's further reach.
    Frames before the run's first write are `verified` (buttons alone);
    from it to `lost`, `verified_resync` (buttons given the writes)."""
    n = len(labels["buttons"])
    if "buttons_repaired" not in labels:
        labels["buttons_repaired"] = labels[key][:]
    for flag in ("verified", "verified_resync"):
        if flag not in labels:
            labels[flag] = np.zeros(n, bool)
    labels["buttons_repaired"][first:limit] = masks[first:limit].astype(np.uint8)
    mine = {f: p for f, p in (writes or {}).items() if first <= f < limit}
    split = min(min(mine, default=lost), lost)
    verified, resync = labels["verified"][:], labels["verified_resync"][:]
    # The replay is chained: once this run's buttons differ from `first` on,
    # nothing after it stays verified, whatever an older run reached there.
    verified[first:] = False
    resync[first:] = False
    verified[first:split] = True
    resync[split:lost] = True
    labels["verified"][:], labels["verified_resync"][:] = verified, resync
    kept = labels["state_writes"][:] if "state_writes" in labels else np.zeros((0, 3), np.int32)
    kept = kept[kept[:, 0] < first]
    rows = np.concatenate([kept, rows_from_writes(mine)]) if len(mine) else kept
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    if "state_writes" in labels:
        del labels["state_writes"]
    labels["state_writes"] = rows.astype(np.int32)
    labels["verified"].attrs[f"repair_{name}"] = json.dumps(
        {"start": first, "until": lost, "edits": edits, "first_write": split if mine else None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="data/longplay/video.h5")
    parser.add_argument("--labels", default="data/longplay/labels.h5")
    parser.add_argument("--frames", type=int, default=20_000, help="video frames to repair")
    parser.add_argument("--anchor-state", default=None)
    parser.add_argument("--anchor-search", type=int, nargs=2, default=(6000, 7600))
    parser.add_argument("--buttons", default="auto",
                        help="labels to start from: auto = buttons_ruled when present, else buttons")
    parser.add_argument("--max-edits", type=int, default=200)
    parser.add_argument("--max-backtracks", type=int, default=12,
                        help="times to undo recent edits and try the next-best one when stuck")
    parser.add_argument("--settle", type=int, default=150,
                        help="video frames after the start that are not judged (boot screens)")
    parser.add_argument("--width", type=int, default=4, help="beam width")
    parser.add_argument("--depth", type=int, default=12, help="beam rounds")
    parser.add_argument("--window", type=int, default=300,
                        help="frames before the loss of sync that edits may touch")
    parser.add_argument("--max-window", type=int, default=2400)
    parser.add_argument("--cap", type=int, default=400, help="edits tried per member per round")
    # The enemy's before the party's DVs: in a battle its values are what the
    # turns show, and with three members the DVs are six registers (82,129).
    parser.add_argument("--resync",
                        default="tile,random,npc,enemy,enemydvs,speed,trash,repel,enemymove,missed,item,playermove,enemyhp,sleep,trapping,confused,disabled,dvs,pikachu,shown,shift",
                        help="hidden-state tiers to try where no edit helps: tile, menu, badges, "
                             "random, shift (frames the video's game took longer), "
                             "npc (when each NPC steps next), dvs (the party's), enemy "
                             "(its stats, in a battle), enemydvs (its DVs and the stats "
                             "and max HP they make, while its bar is full), pikachu "
                             "(its happiness and mood), shown (the levels, HP, level-ups and bag "
                             "the screens show: a cut in the video), or none")
    parser.add_argument("--rebuild", action="store_true",
                        help="anchored runs: set the party and bag the window's own screens show")
    parser.add_argument("--stuck-budget", type=float, default=None,
                        help="CPU seconds a stuck point may take before the run stops there")
    parser.add_argument("--only-if-better", action="store_true",
                        help="write only if this run verifies further than the file already does")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY,
                        help="video frames of further reach between saves of the labels")
    parser.add_argument("--name", default="poweron")
    parser.add_argument("--workers", type=int, default=4,
                        help="processes the beam's replays and the sweeps run on")
    parser.add_argument("--dry-run", action="store_true", help="do not write the labels file")
    args = parser.parse_args()

    started = time.time()
    with h5py.File(args.video) as h5, h5py.File(args.labels) as labels:
        snapper = Snapper(h5["colours"][:])
        key = args.buttons if args.buttons != "auto" else (
            "buttons_ruled" if "buttons_ruled" in labels else "buttons")
        masks = labels[key][:].astype(np.int64)
        # Labels this repair wrote before carry the state writes they need.
        start_writes = (writes_from_rows(labels["state_writes"][:])
                        if key == "buttons_repaired" and "state_writes" in labels else {})
        print(f"starting from {key}" + (f" with {len(start_writes)} state writes"
                                         if start_writes else ""), flush=True)
        onset_p = labels["onset_p"][:].astype(np.float32)
        held_p = labels["held_p"][:].astype(np.float32)
        env = None
        if args.anchor_state:
            env = anchored(args.anchor_state)
            pyboy = env.pyboy
            anchor, share = find_anchor(env, h5, snapper, *args.anchor_search)
            offset = anchor + 1
            masks = release_carried(masks, offset)
            first_frame = offset
            print(f"anchor {args.anchor_state} = video frame {anchor} ({share:.4f})", flush=True)
            if args.rebuild:
                from poke.symbols import load as load_symbols

                rebuilt = rebuild_from_screens(pyboy, h5, first_frame, args.frames,
                                               Path(ROM).read_bytes(), load_symbols(SYM_PATH))
                print(f"rebuilt from the window's screens: {json.dumps(rebuilt)}", flush=True)
        else:
            offset, _ = align(h5, snapper)
            pyboy = boot()
            first_frame = 0
        limit = first_frame + args.frames
        # Only the frames this run judges (with room for the offset tracker
        # and the text check's slack before the start).
        start = max(first_frame - 64, 0)
        video = VideoWindow(h5, start, limit + 8 - start)
        # Only what the run replays: every candidate's masks are this long.
        masks, onset_p, held_p = masks[:limit + 8], onset_p[:limit + 8], held_p[:limit + 8]
    original = masks.copy()
    replayer = Replayer(pyboy, snapper, video, masks, offset)
    search = Search(replayer, replayer.save(), limit,
                    judge_from=first_frame + (0 if args.anchor_state else args.settle))
    search.writes = dict(start_writes)
    if args.workers > 1 and not args.anchor_state:
        from scripts.reach_pool import ReachPool, VideoReplayers

        search.pool = ReachPool(VideoReplayers(args.video), args.workers)
    lost = search.base(masks, first_frame)
    print(f"labels as decoded: in sync until video frame {lost}", flush=True)
    tiers = parse_tiers(args.resync)
    if Shown in tiers:
        from poke.screen_text import font
        from poke.party import items_by_name
        from poke.screen_text import read_row
        from poke.screens import (bag_screen, battle_hud, battle_moves, level_up_stats,
                                  level_up_text, money_box, party_cursor, party_screen,
                                  pc_box_prompt)
        from poke.symbols import load as load_symbols
        from scripts.sync_opening import text_classes

        rom, symbols = Path(ROM).read_bytes(), load_symbols(SYM_PATH)
        glyphs, classes = font(rom, symbols), text_classes(snapper.colours)
        items = items_by_name(rom, symbols)
        shown = Shown(video, lambda frame: battle_hud(frame, classes, glyphs), rom, symbols,
                      stats=lambda frame: level_up_stats(frame, classes, glyphs),
                      # Only names that are items: the START menu's OPTION is a list too.
                      bag=lambda frame: [(name, q) for name, q
                                         in bag_screen(frame, classes, glyphs, ended=True) or []
                                         if name in items or name == "CANCEL"] or None,
                      party=lambda frame: party_screen(frame, classes, glyphs),
                      grew=lambda frame: level_up_text(frame, classes, glyphs),
                      money=lambda frame: money_box(frame, classes, glyphs),
                      moves=lambda frame: battle_moves(frame, classes, glyphs),
                      cursor=lambda frame: party_cursor(frame, classes, glyphs),
                      box=lambda frame: pc_box_prompt([read_row(frame, classes, glyphs, row)
                                                       for row in (14, 16)]))
        tiers = tuple(shown if tier is Shown else tier for tier in tiers)
    judge_from = first_frame + (0 if args.anchor_state else args.settle)
    fresh_envs = []

    def new_replayer():
        if args.anchor_state:
            fresh_envs.append(anchored(args.anchor_state))
            if args.rebuild:
                from poke.symbols import load as load_symbols

                apply_rebuilt(fresh_envs[-1].pyboy, rebuilt, Path(ROM).read_bytes(),
                              load_symbols(SYM_PATH))
            return Replayer(fresh_envs[-1].pyboy, snapper, video, masks, offset)
        fresh_envs.append(boot())
        return Replayer(fresh_envs[-1], snapper, video, masks, offset)

    def save(masks, searched, edits, writes, final=True):
        # What is written is what a fresh replay verifies, as a run's end
        # and every `--save-every` frames of further reach on the way.
        searched = int(searched)
        lost = min(searched, fresh_reach(new_replayer, masks, first_frame, limit, judge_from,
                                         writes=writes))
        for made in fresh_envs:
            made.close() if args.anchor_state else made.stop(save=False)
        fresh_envs.clear()
        print(f"fresh replay of the result: in sync until {lost} (search: {searched})", flush=True)
        changed = int((masks != original).sum())
        report = {"name": args.name, "start": first_frame, "verified_until": int(lost),
                  "rebuilt": rebuilt if args.anchor_state and args.rebuild else None,
                  "search_reach": searched, "state_writes": rows_from_writes(writes).tolist(),
                  "limit": limit, "edits": edits, "frames_changed": changed,
                  "anchor_state": args.anchor_state, "seconds": round(time.time() - started)}
        print(f"{'' if final else 'saved so far: '}verified video frames {first_frame}-{lost} "
              f"with {len(edits)} edits ({changed} frames changed) in {report['seconds']}s",
              flush=True)
        Path(f"results/repair_{args.name}.json").write_text(json.dumps(report, indent=1))
        if not args.dry_run:
            with h5py.File(args.labels, "a") as labels:
                if args.only_if_better and not should_write(labels, first_frame, int(lost)):
                    print("not written: the labels file already verifies further", flush=True)
                else:
                    write_repair(labels, key, masks, first_frame, int(lost), limit, args.name,
                                 len(edits), writes)

    masks, lost, edits = repair(search, masks, held_p, onset_p, lost, limit, args.max_edits,
                                args.max_backtracks, args.width, args.depth, args.window,
                                args.max_window, args.cap, args.stuck_budget, tiers,
                                workers=args.workers,
                                progress=lambda *best: save(*best, final=False),
                                progress_every=args.save_every)
    if search.pool is not None:
        search.pool.close()
    writes = search.best_writes
    if env:
        env.close()
    else:
        pyboy.stop(save=False)
    save(masks, lost, edits, writes)


if __name__ == "__main__":
    main()
