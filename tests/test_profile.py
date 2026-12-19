"""Game profile: RAM addresses from pret's symbol files, per game."""

import pytest

from poke import profile
from poke.games import GAMES
from poke.symbols import load


def test_default_game_is_yellow(monkeypatch):
    monkeypatch.delenv("POKE_GAME", raising=False)
    assert profile.game_from_env() == "yellow"


def test_unknown_game_is_refused():
    with pytest.raises(ValueError, match="green"):
        profile.load_profile("green")


def test_yellow_resolves_the_old_literals():
    yellow = profile.load_profile("yellow")
    assert yellow.addr("hRandomAdd") == 0xFFD3
    assert yellow.addr("hRandomSub") == 0xFFD4
    assert yellow.addr("wEnemyMonHP") == 0xCFE5
    assert yellow.addr("hUILayoutFlags") == 0xFFFA
    assert yellow.addr("wCurMap") == 0xD35D
    assert yellow.addr("wPartyCount") == 0xD162
    assert yellow.addr("wDamage", 1) == 0xD0D7
    assert yellow.addr("wEventFlags", 44) == 0xD772
    assert yellow.addr("wPikachuHappiness") == 0xD46F
    assert yellow.addr("wPikachuMood") == 0xD470
    assert yellow.rom == "pokeyellow.gbc"
    assert yellow.has_pikachu


def test_red_addresses():
    red = profile.load_profile("red")
    assert red.addr("wEnemyMonHP") == 0xCFE6
    assert red.addr("wCurMap") == 0xD35E
    assert red.addr("wPartyCount") == 0xD163
    assert red.addr("hUILayoutFlags") == 0xFFF6
    assert red.addr("hRandomAdd") == 0xFFD3
    assert red.addr("wEventFlags", 44) == 0xD773
    assert red.rom == "pokered.gb"
    assert not red.has_pikachu


def test_missing_symbol_names_it():
    red = profile.load_profile("red")
    with pytest.raises(KeyError, match="wPikachuHappiness"):
        red.addr("wPikachuHappiness")


def test_routines_carry_their_bank():
    assert profile.load_profile("yellow").bank_addr("Random_") == (0x3D, 0x67DC)
    assert profile.load_profile("red").bank_addr("Random_") == (0x04, 0x7A8F)


def test_vblank_random_return_matches_the_old_literal():
    yellow = profile.load_profile("yellow")
    assert yellow.addr("VBlank") + yellow.vblank_random_return == 0x1E2B


def test_active_profile_is_yellow_by_default():
    if profile.GAME != "yellow":
        pytest.skip("POKE_GAME is not yellow")
    assert profile.addr("wEnemyMonHP") == 0xCFE5
    assert profile.ROM == "pokeyellow.gbc"
    assert profile.HAS_PIKACHU


@pytest.mark.parametrize("key", ["yellow", "red"])
def test_games_ram_map_agrees_with_sym(key):
    symbols = load(profile.load_profile(key).sym_path)
    names = {"party_count": "wPartyCount", "party_species": "wPartySpecies",
             "cur_map": "wCurMap", "y_coord": "wYCoord", "x_coord": "wXCoord",
             "in_battle": "wIsInBattle", "event_flags": "wEventFlags",
             "num_bag_items": "wNumBagItems",
             "facing": "wSpritePlayerStateData1FacingDirection",
             "badges": "wObtainedBadges", "party_hp": "wPartyMon1HP",
             "party_max_hp": "wPartyMon1MaxHP", "party_level": "wPartyMon1Level",
             "map_scripts": "wGameProgressFlags"}
    ram = GAMES[key].ram
    for field, name in names.items():
        assert getattr(ram, field) == symbols[name][1], field
