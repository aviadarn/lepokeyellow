# Reading the buttons off a 7-hour longplay

Back to the [README](../README.md).

The second half of the PokeDreamer work
([pokedreamer_yellow.md](pokedreamer_yellow.md)) reads a human's presses off a
YouTube longplay of Yellow
(`aqr_YgqF2vM`, 6 h 53 min) with an inverse dynamics model, VPT-style, and
writes them in the same schema. The video is exactly 5× the Game Boy screen at
59.94 fps, one video frame per game frame, recorded through Gambatte's colour
correction; `scripts/video_ingest.py` undoes it and snaps every pixel to
Yellow's 42 colours (1,485,634 frames, 528,782 distinct).

`scripts/synth_collect.py` plays the emulator a frame at a time with
human-like timings and pushes every episode through the video's own path
(colour correction, 5× upscale, x264 at the longplay's CRF 28, decode, snap).
Labels per frame: the 8 held buttons, and on one frame in 20 whether flipping
each button would change the screen in the next 32 frames. 540 episodes, 1.8 M
frames: 320 from the start-state pool, 160 where a walk that goes nowhere is
followed by A (people, signs, PCs: 3 such episodes opened 10 text boxes
with A, 120 ordinary ones 19), 60 from power-on, half of them leaving the
intro untouched as the longplay's player did. `scripts/train_idm.py` trains
a patchified CNN + 4-layer transformer over 33 frames with four heads: held,
press onset, could-it-show, and edit cut (trained on spliced windows).

Two checks, because accuracy on held bits says little — on frames where a
press could show, predicting "nothing" is right 93 % of the time:

| | v2 | v3 |
|---|---|---|
| Synthetic replay, same tile path (12 held-out-map episodes × 300-frame segments; ceiling: true buttons one frame late, 0.842; floor: nothing pressed, 0.158) | 0.642 | 0.608 |
| Real video, frames in sync replaying from power-on | 923 | 1,816 |
| Real video, frames in sync replaying from the bedroom save state | 460 | 843 |
| Edit cuts found in 6.9 h (the cut head alone fired 4,294 times) | — | 330 |

The synthetic score cannot see A presses (they rarely change the path walked);
the video can, and v3 got past the bedroom PC where v2 missed the A. The cut
head fired on the game's own palette fades and on menus; `label_video` now
keeps a cut only where under half the pixels survive and no colour-for-colour
swap explains them.

`scripts/repair_labels.py` then lets the emulator correct the labels. It
replays them from power-on, and where the screen stops matching the video it
searches for edits. Nothing in the search knows about walking, menus or
text:
- **One grammar for every button** (`scripts/edits.py`): add a press (a tap,
  20 or 60 frames), drop one, move its start or its end by up to 256 frames
  either way, set its length, split it, or turn it into another button. The
  IDM's own probabilities rank the edits, and the ones nearest the loss of
  sync come first when they say nothing.
- **A beam over sets of edits.** Each member tries the edits at its own loss
  of sync, so presses closer together than one edit can prove add up (typing
  a name is a tap every ~12 frames).
- **Edits that only make the next one possible.** Sets that lose sync at the
  same frame are ranked by how near the video they stay before it, so these
  survive. At 2:32 the RIGHT the labels hold into a girl must stop before
  her A can open the text.
- **A wider window when nothing helps**, up to 2,400 frames (the intro's
  false A at 1,785 shows 1,500 frames on), then backtracking.
- **Speed.** An edit the game shrugs off stops as soon as its state rejoins
  the recorded path.

In sync means two things.
- **At least 98 % of the pixels match.**
- **No 8×8 tile of text differs.** These are tiles made only of the text
  box's paper and ink in both frames, so sprites, the title's Pikachu and
  wandering NPCs are left to the pixel share. Each tile may match the video
  up to 12 frames early or late, tile by tile. The game copies its tile map
  to the screen a third at a time, and at 2:32 the capture emulator shows a
  line of text in batches one letter apart from PyBoy's.

The share alone had passed a player named K where the video says RED, and
menu cursors in the wrong place: under 2 % of the screen. So the opening
once reported verified to 8,097 frames had the name and three menus wrong
(found by replaying five minutes from the labels alone). On 1.26 M frames of
synthetic play replayed with the true buttons, the text check never fired.

From power-on, v3's labels with no hand edits are now verified frame by
frame, every letter and cursor included, to video frame 13,048 (3 min 37 s).
That covers the intro, the title, OPTION, Oak's speech, both naming screens,
the bedroom and its PC, the TV, the girl in Pallet Town, Oak stopping the
player in the grass, and the walk to his lab. One unattended run of the
current code found it, with 32 sets of edits in 90 minutes; a fresh replay of
the result agrees (`results/repair_poweron_generic.json`). Of the stuck
points it solved, the median took 24 CPU-seconds and the 90th percentile 329.

There the flower and water tiles animate out of phase: the two emulators
disagree on a few lag frames earlier, and the animation runs on a frame
counter (`0xFFD8`, `0xD084`). No button reaches that, so where no edit
helps the repair now writes hidden state, 40, 80, 160, 320 and 640 frames
before the loss. It tries the tile counters (168 values), then, one byte at a time
(256 values each, seconds), the random bytes, the party's DVs (two bytes a
member) and, in a battle, the enemy's four stats. A write that gains a few
frames but less than the 30 that count is kept: the ones tied furthest are
played for how near the video they stay, and the narrow beam runs on from
the nearest (a write and an edit together). All 65,536 random pairs come
only after that (about 8 minutes on 4 workers), and no tier is ever swept
whole past 65,536 -- all before widening its window: a beam over 1,200 or
2,400 frames takes up to half an hour, and across the runs so far found an
edit 2 times in 17. The narrow beam gets 330 CPU-s before the writes (9 in
10 of its finds took less); a sweep's workers are charged the CPU they
used, not the hours the Mac slept. A write is recorded with the labels
(`state_writes`), every replay applies it, and the frames after it are
`verified_resync`, never `verified`.

From the code's own verified labels, one more unattended run wrote the tile
counters at 13,008 (`0xFFD8` = 11, `0xD084` = 2) and went on, through Oak's lab, the
choice of Pikachu, and the rival battle against Eevee. The battle's damage
matched to the hit point. It reached video frame 20,281 (5 min 38 s): 11
more button edits and the one write in 66 minutes, confirmed by a fresh replay and by `sync_opening`
with the writes (`results/repair_poweron_resync.json`,
`results/sync_opening_resync.json`). It stops at "PIKACHU grew to level 6!":
the video shows DEFENSE 9, the emulator 10. Pikachu's DVs, its hidden
stats, were rolled when Oak caught it at 3:15, and nothing on screen showed
them until now.

From there one more chain of runs, on 2026-11-05, reached video frame
34,712 (9 min 39 s), confirmed by a fresh replay
(`results/repair_poweron_dvs.json`, `results/repair_poweron_npc.json`).
Each wall it stopped at needed one more kind of fix, now part of the search:
- 20,281: Pikachu's defense DV written (14 → 10, the nearest that shows
  DEFENSE 9).
- 22,760, Oak's lab: the video's player talks to a girl who, in the
  emulator, had stepped down a tile 120 frames before -- unseen, a sprite
  the judge forgives. A tile-counter write 640 frames back keeps her
  beside the player, and an A 32 frames earlier talks to her: a write and
  an edit together.
- 23,952, the first wild battle (Route 1): the flash and the wipe starved
  the encoder, up to 39 % of a frame's pixels far from every palette colour
  (`snap_bad`). Such a frame is now played but not judged.
- 24,071: the video's RATTATA, the emulator's PIDGEY -- the random bytes
  written before the encounter's roll at 23,841.
- 24,859: RATTATA tackles for 3 in the video, 5 in the emulator. Its attack
  (9) came from DVs rolled at the encounter, and a battle never works stats
  out again: the enemy's attack is written, 8.

- 34,712, the blackboard of the Pokémon school in Viridian: the video's
  cursor goes PAR, PSN, SLP, BRN, the labels' stays on PAR. Three edits
  the narrow beam finds in 424 CPU-s, more than it was given.

- 38,174, Pallet Town: the pond's water is a step of its turn off. Only a
  tile-counter write 60 to 110 frames back puts it right (`0xFFD8` = 4,
  `0xD084` = 4 at 38,094), which none of the leads then tried (40, 160,
  640) hit; they are now 40, 80, 160, 320 and 640.
- 44,414, the Town Map: the capture shows near-black where the palette has
  black. Palette colours 8 or less apart (black and near-black, two reds,
  three oranges) now count as one colour for the judge's share; the offset
  tracker still tells them apart. Edits then found the UP taps.
- 46,785 and 47,774: the random bytes, written at 46,465 (`0xFFD3` = 29,
  `0xFFD4` = 179) and 47,454 (246, 33).

- 48,225: the video's PIDGEY gives 47 EXP, the emulator's 39: 55 × 6 / 7
  against 55 × 5 / 7. The encounter rolled the same species a level apart,
  and the level's one digit passed the judge all battle. The enemy's level
  (`0xCFF2`) is now the first register of the enemy tier (6, at 48,185).

Verified and saved to 51,620 (14 min 20 s; `results/repair_poweron_npc.json`),
in a Pokémon Center. There the video's heal runs about 20 frames ahead of
the emulator's: the A that chose HEAL came earlier. It shows first as the
menu closing, in 18 frames too smeared to judge (share 0.73), then only as
Pikachu a few pixels off and text inside the judge's 12 frames, until the
loss 590 frames later. The beam edits the 300 frames before a loss and
widens only after the resyncs, and the sweep of all 65,536 random values
took what they left. A 600-frame beam finds the A in 36 CPU-s
(`add a 51024x60`, to 51,816), so the whole sweeps now wait for the first
widening; none has yet found a write.

The next run stopped at 52,257 (14 min 31 s), outside Viridian's POKéMON
CENTER: the video's player talks to Pikachu, which blinks; the emulator's
walks down a ledge. Talked to, Pikachu reacts by bands of two hidden bytes,
happiness and mood, and the emulator's happiness was 95, the video's over
100. Neither fix shows alone: an A 15 frames earlier starts the talk, but
the bored reaction only gets nearer the video, and a happiness write
changes nothing until the A comes. Two changes to the search:
- a `pikachu` tier: for each band of happiness (7) and mood (5), the value
  in it nearest the emulator's -- 35 writes, searched in-process;
- an edit, then a write: the beam keeps the best single edit of each
  button that got nearer the video without getting further, and the small
  tiers are tried on each (NEARER_FIRST, 300 CPU-s at most). By cost alone
  START menus got nearest and crowded the A out.
`add a 52242` with happiness 101 plays to 52,692; the run that found it
went on to its limit, 54,000 (15 min 0 s), with three more edits.

The next stopped at 57,250 (15 min 54 s) on Route 22: "Go! PIKACHU!"
shows :L9 26/26, the emulator's Pikachu :L6 20/20. The video cut out the
grinding; the grass looks the same either side of the cut, so the chain
had kept in sync through it (a random write gave it the same encounter),
and only the battle's box showed the levels. Of the 330 frames the label
model marks as cuts, most are not (the chain passed 23,868 and 44,213);
this one it did not mark. A `shown` tier now reads the player's box near a
loss (`poke.screens.battle_hud`) and writes the member of that name to
it (`poke.party.level_writes`): level, HP and max HP as shown; the other
stats from its own DVs and stat experience; EXP into the level's range;
moves learned on the way into empty slots (THUNDER WAVE, at 8). It plays
to 57,422, the FIGHT menu matching.

That run stopped at 60,441 (16 min 47 s), in the rival battle on Route 22:
after "PIKACHU gained 111 EXP. Points!" the video's grows to level 10, at
25/28 with ATTACK 18, DEFENSE 13, SPEED 25, SPECIAL 17; the emulator's,
given level 9's least EXP at the cut, never grows. The grinding's EXP and
stat experience are hidden until a level-up shows them. The `shown` tier
now also reads the window a level-up lists (`poke.screens.level_up_stats`)
and, where a later box shows a level more than the emulator's member has,
writes what that level-up needs (`poke.party.levelup_writes`): EXP up to
the level's least, and for each stat shown the least stat experience that
gives it with the member's DVs (HP 530, ATTACK 2,210, SPEED 1,522; DEFENSE
and SPECIAL show as they are). It plays to 60,851.

The run after stopped at 61,714 (17 min 9 s): the video's EEVEE's TACKLE
misses, the emulator's hits, and no write of the random bytes changed it.
Two things undid them. PyBoy's frames end at a fixed point of the
hardware's, and in a battle's waits mostly inside the VBlank handler's
call to Random_, which then stores the byte it had loaded over a write
(195 of 400 frames for hRandomAdd); such a write is now made again where
Random_ returns. And the game's own stirring left nothing of a write made
before the frame the miss was drawn in (61,663, 51 frames before the loss,
which no lead hit). The replayer now notes the frames the game draws a
number on (Random called from anywhere but the VBlank handler), and the
random tier is also written on the nearest four of them within 160 frames
of a loss. At 61,663, 14 of hRandomAdd's 256 values miss (TACKLE's 242 in
256 to hit), and play to 61,813.

The next stop, 65,192 (18 min 7 s), was the bag: the video's lists POTION
x5, TOWN MAP and POKé BALL x10, the emulator's POTION x2 and TOWN MAP --
bought in the grinding the video cut out. The `shown` tier (now
`repair_labels.Shown`) also reads bag lists near a loss and writes the
fullest one first in the bag (`poke.party.bag_writes`); the bag reader had
dropped POKé BALL, a name with an é and a space. It plays to 65,261.

70,174 (19 min 30 s), in Viridian's nickname house: the video's player
walks left, the emulator's is blocked. Its NPCs had walked off differently
on the draws made just after the player came in, at 69,259 -- 900 frames
of a sprite or two out of place, which the judge forgives, before one of
them stood in the way. A write of hRandomAdd on the draw at 69,277 (13
values) or 69,312 (45) puts them right. `onset` finds where the difference
that ran into a loss began: walking back from it, the first frame more than
0.005 off the video after the last 120 frames in a row within it (a talk's
box hides the sprites for 83); the random tier is also written on the
draws nearest it.

71,127 (19 min 46 s), walking from Viridian into Route 2: PyBoy recolours
the grass at once where the map ends, (152, 248, 0) to (128, 248, 32);
the video's emulator does it tile row by tile row as rows are redrawn,
over a few hundred frames, and the share fell to 0.93. Nothing the game
holds differs, so no write helps. The judge now takes colours up to 32
apart (largest channel difference) as one colour, up from 8: the same
shade of two maps' palettes. Shapes still tell a difference; the offset
tracker and the text check keep exact colours. The labels then play to
71,808.

73,829 (20 min 30 s), Viridian Forest: the video's player reads a sign,
the emulator's is seen by a trainer and a battle starts. The trainer had
turned to face the player on the draw at 73,755. Written there, no value
of hRandomAdd plays further on its own -- the labels' A was wrong too --
but after one that keeps the trainer facing away, the narrow beam finds
the A (`add a 73824x60`, to 74,065, 14 CPU-s). On a draw where no value
plays further, the values are now grouped by what they do to the sprites
12 frames on (where each NPC is and faces), and one of each kind, six at
most, goes to the narrow beam as a write an edit may complete.

74,665 (20 min 44 s), further into the forest: in the tall grass the label
model flips between UP and DOWN from frame to frame (both held_p above 0.7)
while the video's player walks on up; the DOWN it was surest of (0.95 at
74,660) turns the emulator's around. Swapping that press to UP plays 70
frames further, and the beam had it -- but screened it out: a swap of DOWN
to UP, A or B shared one group, and its prior came last of four. A swap's
target is now part of its kind, and within the band next to the loss a
group's places go to the nearest edits first, the model being least to be
trusted where it has just been wrong. The beam then finds it in 11 CPU-s.

80,656 (22 min 24 s): the video's last step in the grass ends in a wild
battle, the emulator's in none. The wild-encounter check reads hRandomAdd
itself, calling no Random, so the replayer had not noted its frame
(80,644) as a draw; written just before it, 25 of 256 values give the
encounter (to 80,791). Its read (TryDoWildEncounter, 04:788F) is now a
draw too.

81,221 (22 min 34 s): the video's party menu lists the PIDGEY caught in
the forest at :L6 21/21, the emulator's at :L8 26/26. The `shown` tier
also reads party menus near a loss (`poke.screens.party_screen`) and
writes each member of that slot and name that disagrees, as for a cut
(`poke.party.level_writes`). It plays to 81,257.

82,129 (22 min 49 s): Pikachu's THUNDERSHOCK knocks out a wild PIDGEY in
the emulator and leaves it a sliver of HP in the video. The emulator's
figures are Gen 1's formula exactly (Pikachu :L10 SPECIAL 17, the level-up
window's; PIDGEY :L6 SPECIAL 10, 22 HP: base damage 30, rolled to 28), and
no SPECIAL or HP a :L6 PIDGEY can have, nor any random roll, lets it live:
what differs is not found. The damage of the move in flight (`wDamage`'s
low byte, worked out at 81,832 and taken at 81,970) is shown only by the
HP bar, and is now in the enemy tier; 17 plays to 82,305. A pragmatic
write: if a stat is wrong, it shows again in later damage.

85,864 (23 min 51 s): under PIKACHU's box, "NIDORAN♀ grew to level 3!"
lists SPECIAL 8, the emulator's 7: the DVs of the NIDORAN♀ caught in the
chain (E0 D9) are not the video's. A SPECIAL DV of 10 or more gives 8 at
:L3. The `shown` tier also reads who a level-up names
(`poke.screens.level_up_text`), and for that member, at that level
already, writes the DVs that give the window's stats
(`poke.party.window_writes`): the fewest changed and nearest that keep
its max HP, as no screen shows it. D9 becomes DA; it plays to 86,127.

97,541 (27 min 5 s): in Pewter's museum the money box shows ¥655, the
emulator's ¥3555: the POKé BALLs written at 65,192 for a cut were never
paid for. The `shown` tier also reads the money box
(`poke.screens.money_box`) and writes the first amount it shows
(`poke.party.money_writes`, wPlayerMoney in BCD); it plays to 97,684.

100,253 (27 min 51 s): in the museum's second floor the emulator's boy
(sprite slot 1, WALK, LEFT_RIGHT) steps left at 100,212 and the player,
pressing left, walks after him; the video's boy stays by the player, who
bumps him and talks to him. His step's draw has two outcomes, left or
right, neither the video's: what differs is when he steps, his movement
delay, drawn at his last step. A new `npc` tier (after `random`) holds the
movement delay of each NPC that moves at random, out of battles; written
8 or more at 100,201 he stays, and the loss moves to the talk (100,264).
The first run found it at lead 80 but ran out of budget on the leads
behind before trying it with an edit: a write that plays past the loss is
now completed (write + narrow beam) at the lead it is found.

107,139 (29 min 46 s): a JR.TRAINER♂ in Pewter's gym; the video's battle
opens with the inward spiral, the emulator's with the outward one. The
transition compares the enemy's level with the lead's plus 3: the video's
NIDORAN♀ is :L12 38/38 (grinding cut out), the emulator's :L3. The level
shows first in "Go! NIDORAN♀!", 660 frames after the loss, so the `shown`
tier now reads 900 frames past a loss (was 240); its box's write (as for
57,250) plays to 107,541.

107,946 (29 min 59 s): the move menu. The video's NIDORAN♀ lists SCRATCH,
TACKLE, GROWL, DOUBLE KICK; the emulator's GROWL, TACKLE, SCRATCH,
DOUBLE KICK, where the cut's write put the moves it learned in its empty
slots. The `shown` tier also reads a battle's move menu
(`poke.screens.battle_moves`) and writes the moves of the member it names
in that order, each with its PP (`poke.party.moves_writes`); 26 frames on,
the cursor's presses are an edit's.

111,516 (31 min 0 s): the enemy SANDSHREW faints 13 frames before the
video's. An A at 111,202 picked DOUBLE KICK 13 frames before the video's
player did, and the battle played ahead from there; the frames between
differ only on each hit's flash, which the judge forgives, till the faint
314 frames on. The A was 9 frames outside the narrow beam's 300, and the
budget ran out before the beam widened. The beam also edits the presses
where the difference that ran into the loss began (`onset`, 30 frames
before to 90 after), however far back; dropping that A plays to 111,732.

112,740 (31 min 19 s): the START menu. The video's player presses A on
ITEM, and the bag lists 7 POTIONs; the emulator's has 6. An A alone plays
a frame further, the bag's write alone none; together they play to
112,786. The `shown` tier had both, but the write + edit came after the
resyncs, whose sweeps used the budget. The writes of tiers read from the
video now go with each edit that got nearer right after the narrow beam,
before the sweeps.

117,466 (32 min 37 s): BROCK's ONIX. The video's player picks DOUBLE KICK
24 frames before the emulator's A; an A then plays 26 frames on, to where
ONIX's move shows: BIND, where the video's is TACKLE, picked by the random
bytes at the A. The write + edit pass tried small tiers only. Each edit
that plays past the loss now also gets the large tiers' writes, a register
at a time, right after the screens' pass; hRandomAdd at 117,426 with the A
at 117,468 plays to 117,605. A sweep's workers now start before the edit
as well as before the write: from a snapshot after an edit, it was never
pressed.

118,739 (32 min 59 s): ONIX faints where the video's holds on with a
sliver. Its HP had parted from the video's at 117,747: the write that
passed 117,605 set ONIX's DEFENSE to 44 (45 from its level and DVs) with
the damage of its TACKLE, and every DOUBLE KICK since took 6 where the
video's took 5, the bars a few pixels apart, forgiven. The large tiers'
sweeps had reached lead 80 when the budget ran out; the damage the game
worked out 400 frames back (118,339) is what decides the end. The damage
is now also written right after each of the two nearest frames the game
worked it out on, alone (256 plays here): 4 at 118,340 plays to 118,865.
The DEFENSE write stays a patch: the A that passed 117,466 is 4 to 6
frames after the video's player's, which the replayer's offset absorbed,
and DEFENSE 44 kept the text in step behind it.

119,023 (33 min 4 s): ONIX's SCREECH shakes the screen 7 frames before the
video's does. Through this battle PyBoy runs up to 13 frames ahead of the
video between the player's A's -- text, which the judge lets run 12 frames
early or late, and the hit's HP bar, whose fewer pixels the sound effect's
wait evens out -- and falls back in step at each A the game waits for.
From the A on DOUBLE KICK at 118,865 to the shake nothing waits: an A 6
frames later puts the text behind, and the tracker, which moves 2 frames
at a time on frames that match better, finds none in the shake. A write of
`SHIFT` (no address) now moves the replay k video frames on where it is
written, the frames between pressing and writing nothing; the `shift` tier
tries k from 1 to `TEXT_SLACK` (12) at the resync leads, 12 plays each:
5 to 8 anywhere from 118,866 to 118,990 play to 119,363. Shifts are rows of
`state_writes` with address -1, so they can be counted.

126,547 (35 min 9 s), Route 3: "Go! PIKACHU!" at :L15 38/38, where the
emulator's NIDORAN♀ (:L14) leads PIKACHU and PIDGEY, both :L12. Between
Brock and here the video cut grinding (PIDGEY is :L15 too at 129,080) and
put PIKACHU first; no party menu shows in between. The `shown` tier wrote
the box's level to PIKACHU where it was, second. A battle sends out the
first member with HP, so while the emulator's has not sent its first out
(wFirstMonsNotOutYet) or is not in one, the tier now also swaps the box's
member there, as the party menu's SWITCH does (`poke.party.switch_writes`:
species, data, OT names, nicknames); mid-battle a box is a member switched
in and the order stands. At 126,507: 110 writes (the moves the battle menu
lists too) play to 126,707.

128,423 (35:42): the video's QUICK ATTACK, a critical hit, faints WEEDLE;
PyBoy's leaves it a sliver. The difference began 600 frames before:
WEEDLE's first hit (worked out at 127,613) took it from 29 HP to 5 in the
video and to 8 in PyBoy (24 damage against 21), its bar stopping at 8
pixels against 13 -- coloured, so not text, and 5 pixels under the share.
The run went on and made it up with presses fitted to the shorter drain
and a damage of 1 written at 128,333. Damage 24 at 127,614, those presses
as decoded and that write dropped, plays to the hit, which the drain's 8
frames more then make no critical hit. The judge now reads both HP bars
(`hp_bars`: ink borders and end caps, the fill's pixels) and counts a bar
filled otherwise -- outside the fills the video shows it with within
`TEXT_SLACK`, the two emulators skipping different fills as a bar drains
-- as text. Only from `HP_BARS_FROM` (120,000): before it bars stay a pixel
or a few off for hundreds of frames, verified under the share alone --
18,863, 24,689, 47,419, 59,680, 82,051, 115,693, and ONIX's from 117,768
(a rough count, without the slack). From 120,000 the labels lose sync
under it at 127,838 only, where the damage written right after the
nearest frames the game worked it out on can reach.

128,784 (35:48): it did not need to -- an A added at 127,602 plays past
127,838 with the bars judged -- and the run went on to the BUG CATCHER's "Will RED change
POKéMON?". Its party menu, the first since the cut before Route 3, lists
PIKACHU, PIDGEY :L15 39/39, NIDORAN♀ :L15 46/46; the emulator's has
NIDORAN♀ :L14 second and PIDGEY :L12 third. Two gaps kept the `shown` tier
empty. The menu reader wanted "which POK" on one row, and a battle's "Bring
out which" puts "POKéMON?" two rows below (`poke.screens.PROMPTS`). And the
tier wrote a member's level only where the emulator's of that slot has its
name. It now first switches the members to the order the menu lists, when
it lists the whole party, by the menu's own swaps -- but not the member a
battle has out, which the battle keeps where it is (`wPlayerMonNumber`).
The 90 writes at 128,744 play to 128,805, where the decoded YES, 30 frames
before the video's, has the emulator's menu up in time for an A the
video's ignores; that A dropped plays to 128,967.

129,568 (36:00): the search took the tier's writes and that A (as a DOWN)
and went on to the same battle's CATERPIE, which uses TACKLE in the video
and STRING SHOT in PyBoy. The enemy's move is drawn as the turn starts,
here at 129,255, just after the A that picks GUST -- 313 frames before the
move shows, past the draws near the loss, the screens equal in between
(onset none). 42 of the 256 values of hRandomAdd written there play on.
The random bytes are now also written on the draws a turn made by the
start of each of the `WORKED` nearest runs of damage worked out (here
129,275), where the turn's decisions -- move, critical hit -- are drawn.
The first run with them spent its budget before 129,255: they went after
the damage written at the `WORKED` runs, one of them 1,212 frames back
(574 s at 128,356). The damage and random-byte writes now go nearest the
loss first.

132,762 (36:53): with that, `FFD3=196 FFD4=91 @129255` played to 130,336 and
ten more fixes to 132,762, where the video's player answers the battle's
"Will RED change POKéMON?" and the labels have no press. A B tap 17 to 22
frames back plays 190 to 460 frames on -- if it starts on two frames in
three: one starting on the third plays 20 frames on. Every add was on a
6-frame grid, all of them on that third, and the two places "add b" had
next to the loss were a tap and a hold at 132,760, too late to show. The
grid is now 5 frames (`scripts.edits.GRID`, prime to 2 and 3), and next to
the loss each kind of edit keeps its likeliest edit at each start frame,
`NEAR_STARTS` of them across the band.

133,346 (37:02): `add b 132740` played to 133,180 and an A to 133,346, where
"PIKACHU's DEFENSE fell!" prints in batches a frame or two apart in the
two emulators -- 21 frames out of sync, one over RUN, though every letter
matches a video frame within TEXT_SLACK. The judge took the screen as off
the tile grid and compared whole frames: EKANS's LEER leaves the
background at SCX 2. But the window covers the screen (WX 7, WY 0), and
the text is on its grid. `tile_aligned` now says so, and the labels play
on to 135,606 unedited.

135,890 (37:45): THUNDERSHOCK paralyses the video's WEEDLE, PyBoy's uses
STRING SHOT. The side effect is drawn at 135,886, after the HP bar drains
(the damage, 24, is the only value that keeps the bar); 26 of the 256
values of hRandomAdd there -- the 10 % -- paralyse it, and play on to
135,908, short of MARGIN: the shake that follows shows a frame later in
the video, and a shift of 1 between 135,890 and 135,908 plays to 136,073.
A write short of MARGIN went only to the beam, which edits buttons. It now
first gets a write of each small tier (the shift's among them) where it
took the replay past the loss, then 40 frames before its own loss -- not
only 40: a shift at 135,868 lands in the drain.

137,123 (38:05): `write FFD3=223 FFD4=49 @135850 + shift 2 @135890` played to
136,080, and three more fixes to 137,123, where the video's PIKACHU comes
back for PIDGEY: its player said YES to "Will RED change POKéMON?" and took
PIDGEY on "Bring out which POKéMON?". The labels have a 1-frame UP where
the cursor goes down, and B with the A that takes it, which cancels. The
cursor is off on 136,972-136,982 -- forgiven, and under 1 % of the screen
-- 140 frames before the difference shows; DOWN at 136,960 alone plays no
further, nor nearer over the COST_SPAN before the loss, and dropping the B
alone takes PIKACHU ("is already out!"). Together they play to 137,685.
The first fix (73c4bce) counted nearness from the last run out of sync the
judge forgave in the window: here two frames at 137,119, so no further back
than COST_SPAN, and the run stuck again. Four changes found it, offline in
354 CPU-s before the chain went on:
- nearness counts from the first frame out of sync in the window (136,882);
- a swap of a press shorter than a tap also makes the other button a tap
  (the DOWN's own add had a prior of -22.6, screened out);
- a frame whose text is off costs as much again as one just out of sync on
  its share (`frame_cost`), where the share alone made an A at 136,835 that
  fixes a screen's part nearer than the cursor on PIDGEY;
- the beam keeps a place, first, for the set nearest the video before the
  loss when none of the furthest is as near -- A presses at the loss played
  7 frames on and took every place, each round 300 s.

137,691 (38:14): with those the run played to 137,685, and an A with a
random write to 137,691, where PIDGEY's GUST leaves KAKUNA's HP bar a pixel
off. The run then took `write FFD3=27 FFD4=193 @137651` six times over, sync
137,691 -> 137,691. The sweep's workers count video frames from their
window's first, and HP_BARS_FROM is absolute: they never judged the bars,
and with the bars off the labels play to 138,323. Workers now count it from
their first frame (`rng_sync._worker`), and a winner whose own replay gains
nothing is undone and not taken again at that loss. The bar is the damage:
16 where PyBoy worked out 15, written at 137,428. At 137,427 the random
factor is drawn and scales it -- 15 to 15, so the damage changed only at
137,426, and a write the frame after was scaled over. A draw the frame
after the damage changed now counts in its run.

141,844 (39:24): with those the run played to 141,844, where the video's
PIDGEY grows to level 16 after "PIDGEY gained 138 EXP. Points!" and the
emulator's, 12 EXP short, does not. The shown tier wrote the EXP, but the
level-up made 41/44 where the video's shows 38/41: the chain's PIDGEY has
DVs 19 55 from a switch's write, an HP DV of 15, and that gives 44 at :L16
with no stat exp at all. Stat exp only grows, so where none gives every
stat the box and the "grew to level 16!" window show, the level-up write
now changes the fewest DVs that let it (the ATTACK DV, to an even one),
then adds the least stat exp; it plays to 142,178.

154,990 (43:03, Mt. Moon): with that the run played to 154,990, where the
video's wild PARAS (:L11) drops to 35 pixels of HP bar under TACKLE and
the emulator's to 36. No HP gives 35 of the emulator's max 28: the
video's PARAS has other DVs, rolled at the encounter, and they make both
its max HP (30 or 31, which a full bar hides until the first hit) and the
DEFENSE that takes TACKLE's 8 where the emulator's takes 7. Written
alone, neither plays a frame further, so no register-by-register sweep
finds them. A new tier, `enemydvs`, is one joint register: each value a
whole set of DVs, max HP, HP and stats (the unmodified copies too), one
for each set of stats the DVs make at its level, while the bar is full;
it plays to 155,175. The search never got that far: the damage tier
wrote the last damage worked out, the battle before's at 145,822, 9,168
frames back, and its 256 values took 1,641 of the wall's 2,400 CPU-s.
Damage entries now go no further back than the deepest lead. Then the
run still ran out at lead 160: at each lead every tier ran, the sweeps
of the enemy's stats, the party's and the random bytes on workers for 90
to 190 s each, and the enemy's DVs only help before the turn's damage is
worked out (154,825), at lead 320. A resync now tries every lead's
in-process writes before any lead's sweep: found in 611 CPU-s.

167,637 (46:34, Mt. Moon): with that the run played to 167,637, where
PyBoy's player meets a wild POKéMON on landing a step left (the encounter
check reads hRandomAdd at 167,633) and the video's walks one more tile
left, then down onto the ladder. The labels turn him down a step early,
so out of the battle no value of the random bytes plays a frame further
alone; the edit alone cannot stop the battle. The draw's kinds of outcome
(one per way the sprites end up 12 frames on) are what the beam completes,
but they waited for every lead's sweeps -- the 13 NPCs' delays and the
party's stats at leads 80 to 320 -- and the 2,400 CPU-s ran out first.
Each draw's kinds now go to the beam right after that draw's own entry,
all of them within half of the budget left at the first, the sweeps keeping
the rest: the kind without the battle takes `swap down->left
167635-167700 + add down 167641x60` to 167,758, found in 517 CPU-s.

167,794 (46:37, Mt. Moon): with that the run played to 167,794, a floor
down, where the video's player steps off the ladder 6 frames after
PyBoy's, and its Pikachu comes out 8 later. The labels' RIGHT moved 8
frames later plays on, but the beam never tried it: a start moved later
changes the press's old start frame first, every one alike, and next to
the loss the screen kept one edit for each first frame, the likeliest
(moved 1). A moved start or end's place is now its new frame: the beam
finds it in 17 CPU-s. And the budget went on eight winners that each
lost at 167,775 replayed. A shift of 1 left 167,775 to 167,792 out of
sync, two frames in sync by chance, then out; an A, played from the
snapshot at 167,780, put the frames after in sync, and counting the run
from the snapshot, 15 frames and not 20, it played to 167,833. A replay
from a snapshot (in the search or on the sweeps' workers) now counts on
the run out of sync the recorded path was in there.

181,914 (50:32, Mt. Moon): with that the run played to 181,914, out of the
Super Nerd's battle by the fossils, where the video's player stands still
for 90 frames, then turns to him and talks. The IDM reads A and START at
about 0.8 all through, and the labels hold 3 UPs and 5 STARTs there: PyBoy's
player walks up, then opens the menu. Each one dropped alone plays a few
frames on, so the beam took four rounds and 1,270 CPU-s, more than the 600
the narrow beam gets. An edit now drops every press that starts in a span
(8 to 256 frames from a press's start): `quiet all 181904x128` plays to the
next miss, 182,025, found in 43 CPU-s.

182,025 (50:34, Mt. Moon): with that the run played to 182,025, where the
video's player talks to the Super Nerd. The span dropped also took the
LEFT that turns him to the Super Nerd and the A after it, and each added
back alone plays no further: the turn is only a sprite nearer the video.
The beam keeps four sets of a round to expand, ranked by reach, then
nearness, and four ways of one A in the battle's text, 250 frames back,
were nearer still: the turn was never expanded, in 1,500 CPU-s. The four
now take the best of each button that got further or nearer first, and a
round the budget runs out in is ranked, not dropped: `add left 181995 +
add a 182020x20` plays to 182,434, inside the narrow beam's 600 CPU-s.

187,831 (52:10, Mt. Moon): with that the run played to 187,831, in the
Rocket's battle, where "Go! NIDORAN♀!" is "Go! MAGIKARP!" in PyBoy. On
"Bring out which POKéMON?", 230 frames before, the video's player moves
the cursor UP to NIDORAN♀; the IDM read DOWN (0.7-0.86), in two presses,
and the cursor went two rows down. Only the first swapped to UP with the
second dropped picks NIDORAN♀. A and B presses in the text after it play 3
frames on and took every place in the beam but one, for the set nearest
the video before the loss: both DOWNs dropped, which no edit the screen
kept could finish, the swap 0.004 behind it. Up to half the places now go
to the nearest sets, one for each way of playing those frames (sets as
near to within a millionth played the same): `swap down->up 187600-187605
+ add down 187600x20` (the DOWN held on, no new press) plays to 188,029,
inside the narrow beam's 600 CPU-s.

189,186 (52:33, Mt. Moon): seven sets on, the run stopped at 189,186, in
the battle with the Rocket's MEOWTH, where "NIDORAN♀ used DOUBLE KICK!" is
"used GROWL!" in PyBoy. The move menu opens with the cursor on DOUBLE
KICK, the last move used, and the video's player takes it at about
188,963; the IDM read UP (0.6) over it, and the cursor went to GROWL. The
wall the run had met first was at 188,982: the enemy's move, which the
random bytes at the pick decide, was GROWL, the video's BITE. The set
taken there, `add a 188945x20`, put PyBoy's pick 7 frames after the
video's, the cursor still on GROWL, and BITE came by luck: 156 frames on,
but its frames before the loss were farther from the video than the
labels' (1.19 against 0.79), and two sets later nothing passed. A set that
plays on but is more than 0.1 farther from the video before the loss is
now taken only if no nearer one beats the loss by MARGIN within two more
rounds. From the labels as they were at 188,982 (the two sets after it
undone), the beam takes `add a 188915x20 + add down 188955` (the cursor
back on DOUBLE KICK) to 189,336, in 476 CPU-s.

194,838 (54:07, Mt. Moon): sixteen sets on, the run stopped at 194,838,
where the battle with Jessie and James ends and the map comes back. From
194,502, the last turns of NIDORAN♀'s evolution, the video runs 6 frames
ahead of PyBoy (10 by the map: its white screen is 5 frames shorter), with
no button between that could account for it -- frames the capture dropped.
The offset tracker did not follow: the text that comes next changes every
3 frames, so every third frame the offsets -2 to 0 tie, the tracker takes
0, and its streak never reaches 3. The SHIFT tier had only the video's game
taking longer (1 to 12); it now takes the capture dropping frames too (-1
to -12), PyBoy ticking that many more frames with the buttons held. Any of
-6, -10 and -12, written 40 to 320 frames before the loss, plays to 195,221.

212,057 (58:54, Cerulean's mart): 57 sets on, the run stopped where the
video's player talks to the man who says "Use REPEL to keep bugs and weak
POKéMON away". The man walks at random, and he took his first step on the
draw at 211,926, 17 frames after the player came in: PyBoy's went up a
tile, the video's came down beside the player. The A at 212,055 talked to
no one, PyBoy's player still facing up. The repair writes the random bytes
where the difference that ran into the loss began, but it looked for that
over the map change: a frame of a sprite mid-step in Cerulean City
(211,729), under 120 near frames before the mart, put the start there, and
no draw near it decides anything in the mart. Coming in loads a map's NPCs
afresh, so the difference is now also looked for since the player came
into the map the loss is on (`Search.entered`, where wCurMap changed), and
the draws nearest that go before every other draw: the kinds of what the
draw nearest the loss did had taken half of the budget left. No value of
hRandomAdd at 211,926 plays further alone (161 tie the labels, 79 lose at
211,989), but 77 brings the man down, the frames to the loss much nearer
the video (0.65 against 2.08), and with a RIGHT that turns the player to
him, anywhere from 212,010 to 212,050, the labels play to 212,391.
(Run live, the repair found its own: the random bytes on the draw just
before the player came in, and a RIGHT at 212,026.)

219,161 (1:00:53, a trainer's SHELLDER): THUNDERSHOCK is super effective,
and in the video SHELLDER's half of the screen shakes 2 pixels each way
from 219,161 to 219,192 -- it is paralysed. PyBoy rolls no paralysis, and
TACKLE comes. The roll is a draw at the A on "It's super effective!"
(FreezeBurnParalyzeEffect; the trainer's AI draws next, the same frame),
and of the 256 numbers it may read, 26 paralyse -- but each shakes 38
frames late: the labels put the A at 219,160, where the shake shows, and
the video's player pressed it at 219,122, when the prompt came up, which the
screen does not show. Neither alone plays further: the A moved rolls a
number that does not paralyse, and the number written at a frame is stirred
by every VBlank and by rDIV at the draw (the values that paralyse at
219,121, 219,122 and 219,123 are 33-40, 99-106 and 93-100). So a state
write has a new kind, DRAW: the number the game's next draw from that frame
on reads, where Random reads hRandomAdd back or the encounter check reads
it, wherever a press puts the draw. The draws' kinds of outcome now tell
the battle's statuses apart too (wEnemyMonStatus, wBattleMonStatus and the
six battle status bytes), and a kind that plays no further is tried with
the press that made its draw moved by every frame up to 64 each way, the
number it read kept on it: the furthest, then the nearest the video (a
press a whole shake off is forgiven before it, and plays on too). The A at
219,122, its draw reading 10, plays to 219,389. (Live: `lead a
219160-219165->219122 + draw 0`, to 219,349, in 812 CPU-s.)

219,349 (1:00:56): "Enemy SHELLDER used WITHDRAW!", PyBoy's TACKLE. The
trainer's move was picked on the draw as the turn began
(SelectEnemyMove.chooseRandomMove, 218,813, 536 frames back), and 67 of the
256 values of hRandomAdd written there play to 219,834. The repair never
swept it: writes that put the loss 2 to 14 frames on (the tile-animation
counters, a shift of the text) were each given the narrow beam with half of
what was left, and the sweeps the far draws wait for found the budget gone.
The writes that play past the loss now share half of what was left at the
first of them, as the draws' kinds of outcome do. Run again, the budget
still ran out on the draw before it (218,843): the beams, and every lead's
small tiers (the tile-animation counters, 168 values at five leads), came
before any sweep, and the draws were swept nearest the loss first, each
with both random bytes and its kinds. Now a resync first sweeps hRandomAdd
alone at every draw it will look at, 256 values each, the other byte as it
is: what most draws read.

Verified means the emulator reproduces the screens under the judge, which
forgives, besides the three below: colours up to 32 apart taken as one.

The random numbers part too: from 2:36 Pallet Town's NPCs stand on the same
tiles but face other ways, which the judge forgives (a sprite is ~1 % of the
screen). Writing the random bytes where that shows (at the one point tried,
9,380) changes nothing, because every one of the 65,536 values plays the
same 60 frames. The NPCs decided earlier, so a resync has to find where the
state parts, not the screen (`results/rng_spike.json`).

Verified means the emulator reproduces the screens under the judge, which
forgives three things:
- a run of up to 19 frames out of sync (20 in a row is a loss);
- text up to 12 frames early or late, tile by tile;
- the first 150 frames, the boot screens of the two emulators, which are
  played but not judged;
- video frames whose own pixels did not snap to the palette (`snap_bad`
  over 2 %: a battle's flash, a wipe), played but not judged either.

Nor does it mean that each key is the one the player pressed. The options menu, for one, is matched by presses the
player probably did not make. Nor can it tell apart buttons with the same
effect (A or START on the title screen).

## Checking the whole game, not just the opening

Past the opening nothing can be replayed, but two things the screen itself
shows still say a button was pressed (`poke/label_rules.py`,
`scripts/check_labels.py`, all 1,485,634 frames in 84 s):

- **A step.** The overworld scrolls 2 px on every other frame while the
  player walks, 16 frames a step, with the direction held just before it.
  True synthetic labels satisfy that on 99.0 % of 300 steps.
- **A `▼` answered.** The prompt (tile 0xEE, copied off the cartridge) waits
  for a new A or B press. B answers ordinary text: 11 of the 12 true-label
  waits with no A were answered with B. True labels satisfy it on 98.8 % of
  81 waits.

| | v3 | v4 |
|---|---|---|
| Steps found in the video, labels explaining them | 5,909, 95.9 % | 5,906, 96.2 % |
| ▼ answers found, labels explaining them | 4,875, 95.3 % | 4,875, 95.0 % |

Only the text rule changes labels. Where a wait has no press, it adds an A
where the onset head peaks: with the true press deleted from 42 held-out
synthetic waits, its A lands within 8 frames of it every time (and the true
press was A in 38, B in the others). On the video it added 227 A taps. The
walking rule stays a check: the steps the labels miss are forced movement
(spinner floors), where adding a press was always wrong.

v4 fine-tuned v3 on 200 more episodes aimed at its weak spots, half holding
A or B through text, half with boosted wild encounters. That batch re-applied
the boost only on map changes, and the game resets it after every battle, so
most of its episodes had one boosted battle (battle share 0.26); the boost
now holds all episode long. It replays
the video from power-on twice as far (3,081 frames against 1,816) and its
labels repair with a third of the edits, but it missed three gates narrowly
(bedroom replay 841 against 843, synthetic same-path 0.592 against the 0.60
bar, ▼ answers 95.0 % against 95.3 %) and is no better at A in text boxes
(4 of 12 against 5 of 12). So v3 with the text rule labels the unverified
frames (`results/longplay_v4_gates.json`). The verified opening once came
from v4's labels; the generic repair now starts from v3's own.

## Outputs and how far each step is checked

In `data/longplay/`: `labels.h5` (per frame: held / onset / could-it-show
probabilities, decoded, rule-checked (`buttons_ruled`) and repaired buttons,
`verified`, `rule_event`, `rule_changed`, confirmed cuts), `pokedreamer/`
(61,563 PokeDreamer steps, each with its 24 per-frame held masks and a
confidence) and `longplay_schema3.h5` (24,544 steps for `scripts/train.py`).

Every exported step says how far it is checked:

| field | meaning | PokeDreamer steps |
|---|---|---|
| `verified` | replayed in the emulator frame by frame, buttons alone | 490 |
| `verified_mode` | 2: verified given recorded state writes (`verified_resync`) | 303 steps |
| `rule_events` | steps and ▼ answers the screen shows inside it | > 0 on 10,234 (16.6 %) |
| `rule_unexplained` | of those events, the ones the model's own labels failed | > 0 on 447 (241 steps not held, 227 ▼ waits with no press) |
| `rule_fixed` | frames the text rule changed (a fix can land in the step before its answer) | 1,128 frames |

A step with events and `rule_unexplained == 0` is one the model got right on
its own by the screen's account: 9,787 of the 10,234 checked steps (95.6 %).
A step with no events is the model's reading, unchecked. RAM probes are
unknown (255 / −1): a video has no RAM. The frames come from someone else's
upload, so nothing derived from them is published.

## Reproduce

Each step is a script; every one takes `--help`. Run them one at a time: the
synthetic-play workers need about 1 GB each, and labelling or evaluating needs
about 6 GB of GPU memory.

```bash
# The video (YouTube format 298, 800x720 H.264) into data/video/, then:
uv run python -m scripts.video_ingest            # -> data/longplay/video.h5

# Synthetic play that looks like the video (data/synth/).
uv run python -m scripts.synth_collect --episodes 320 --frames 3000 --workers 4
uv run python -m scripts.synth_collect --episodes 160 --first 20000 --frames 3000 \
    --bump-a 0.6 --tag bump --workers 4
uv run python -m scripts.synth_collect --episodes 0 --intro 30 --frames 6000 --workers 4
uv run python -m scripts.synth_collect --episodes 0 --intro 30 --intro-first 1000 \
    --frames 6000 --intro-idle 1500 3600 --tag intro_idle --workers 4

# Train (v2 from scratch, v3 fine-tuned from it) and check by replay.
uv run python -m scripts.train_idm --steps 15000 --out checkpoints/idm_v2
uv run python -m scripts.train_idm --init checkpoints/idm_v2/last.pt --steps 6000 \
    --lr 1.5e-4 --out checkpoints/idm_v3
uv run python -m scripts.eval_idm --checkpoint checkpoints/idm_v3/last.pt

# Label the video, check it against the screen, repair the opening, export.
uv run python -m scripts.label_video --checkpoint checkpoints/idm_v3/last.pt
uv run python -m scripts.check_labels --name v3 --apply
uv run python -m scripts.repair_labels --name poweron_generic --frames 18000 \
    --only-if-better --stuck-budget 1800  # from v3's labels; stops at 13,048 (~90 min)
uv run python -m scripts.repair_labels --name poweron_resync --buttons buttons_repaired \
    --frames 24000 --only-if-better --stuck-budget 1800  # writes at 13,008; stops at 20,281 (~66 min)
uv run python -m scripts.repair_labels --name poweron_npc --buttons buttons_repaired \
    --frames 160000 --only-if-better --stuck-budget 2400  # saves every 2,000 frames; run again after each fix; 54,000 with --frames 54000
uv run python -m scripts.sync_opening --buttons buttons_repaired
uv run python -m scripts.export_video

# v4 (not promoted): 200 more episodes, then fine-tune from v3.
uv run python -m scripts.synth_collect --episodes 100 --first 30000 --frames 3000 \
    --bump-a 0.6 --text-hold 0.4 --tag text --workers 4
uv run python -m scripts.synth_collect --episodes 100 --first 31000 --frames 3000 \
    --encounters --tag battle --workers 4
uv run python -m scripts.train_idm --init checkpoints/idm_v3/last.pt --steps 6000 \
    --lr 1.5e-4 --out checkpoints/idm_v4
```
