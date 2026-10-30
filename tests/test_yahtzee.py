import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import lib.envs  # noqa: F401
from lib.envs import yahtzee as y
from lib.envs.yahtzee import BLANK, NUM_KEEP_ACTIONS, YahtzeeEnv, compute_action_mask
from lib.envs.yahtzee import score_category


def dice(*values):
    return np.array(sorted(values))


def enter(category):
    return NUM_KEEP_ACTIONS + category


def set_state(env, values, filled=None, roll_count=1):
    """Put a reset env in a given position. filled maps category to points."""
    env.dice = dice(*values)
    env.roll_count = roll_count
    env.scorecard[:] = BLANK
    for category, points in (filled or {}).items():
        env.scorecard[category] = points


def categories(mask):
    return set(np.flatnonzero(mask[NUM_KEEP_ACTIONS:]).tolist())


@pytest.fixture
def env():
    env = YahtzeeEnv()
    env.reset(seed=0)
    return env


@pytest.mark.parametrize(
    "values, category, expected",
    [
        ((1, 1, 2, 3, 4), y.ONES, 2),
        ((6, 6, 6, 1, 2), y.SIXES, 18),
        ((1, 2, 3, 4, 5), y.SIXES, 0),
        ((3, 3, 3, 4, 5), y.THREE_OF_A_KIND, 18),
        ((3, 3, 4, 4, 5), y.THREE_OF_A_KIND, 0),
        ((2, 2, 2, 2, 5), y.FOUR_OF_A_KIND, 13),
        ((2, 2, 2, 5, 5), y.FOUR_OF_A_KIND, 0),
        ((2, 2, 2, 5, 5), y.FULL_HOUSE, 25),
        ((2, 2, 5, 5, 6), y.FULL_HOUSE, 0),
        ((2, 2, 2, 2, 2), y.FULL_HOUSE, 0),
        ((1, 2, 3, 4, 6), y.SMALL_STRAIGHT, 30),
        ((2, 3, 3, 4, 5), y.SMALL_STRAIGHT, 30),
        ((3, 4, 5, 6, 6), y.SMALL_STRAIGHT, 30),
        ((1, 2, 3, 5, 6), y.SMALL_STRAIGHT, 0),
        ((1, 2, 3, 4, 5), y.LARGE_STRAIGHT, 40),
        ((2, 3, 4, 5, 6), y.LARGE_STRAIGHT, 40),
        ((1, 2, 3, 4, 6), y.LARGE_STRAIGHT, 0),
        ((4, 4, 4, 4, 4), y.YAHTZEE, 50),
        ((4, 4, 4, 4, 5), y.YAHTZEE, 0),
        ((1, 2, 3, 4, 6), y.CHANCE, 16),
    ],
)
def test_scoring(values, category, expected):
    assert score_category(dice(*values), category) == expected


@pytest.mark.parametrize(
    "category, expected",
    [(y.FULL_HOUSE, 25), (y.SMALL_STRAIGHT, 30), (y.LARGE_STRAIGHT, 40)],
)
def test_joker_scoring(category, expected):
    assert score_category(dice(2, 2, 2, 2, 2), category, joker=True) == expected


def test_passes_gymnasium_checker():
    check_env(YahtzeeEnv(), skip_render_check=True)


def test_gym_make():
    env = gym.make("Yahtzee-v0")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.step(env.action_space.sample(mask=info["action_mask"]))


def test_reset_observation(env):
    obs, info = env.reset(seed=1)
    assert obs.shape == (19,)
    assert list(obs[:5]) == sorted(obs[:5])
    assert obs[5] == 1
    assert (obs[6:] == BLANK).all()
    assert info["action_mask"].all()


def test_seeding():
    a, b = YahtzeeEnv(), YahtzeeEnv()
    assert (a.reset(seed=7)[0] == b.reset(seed=7)[0]).all()
    assert (a.step(0)[0] == b.step(0)[0]).all()
    # Reset without a seed continues the stream, so games differ.
    openings = {tuple(a.reset()[0][:5]) for _ in range(20)}
    assert len(openings) > 1


def test_keep_mask_keeps_set_bits(env):
    set_state(env, (1, 2, 3, 4, 5))
    obs, reward, *_ = env.step(0b00101)  # keep the 1 and the 3
    assert reward == 0
    assert obs[5] == 2
    remaining = list(obs[:5])
    remaining.remove(1)
    remaining.remove(3)
    assert len(remaining) == 3


def test_keep_all_only_uses_a_roll(env):
    set_state(env, (1, 2, 3, 4, 5))
    obs, *_ = env.step(31)
    assert list(obs[:5]) == [1, 2, 3, 4, 5]
    assert obs[5] == 2


def test_no_reroll_after_third_roll(env):
    set_state(env, (1, 2, 3, 4, 5), roll_count=3)
    assert not env.action_mask()[:NUM_KEEP_ACTIONS].any()
    with pytest.raises(ValueError):
        env.step(0)


def test_filled_slot_is_illegal(env):
    set_state(env, (1, 2, 3, 4, 5), {y.CHANCE: 15})
    assert y.CHANCE not in categories(env.action_mask())
    with pytest.raises(ValueError):
        env.step(enter(y.CHANCE))


def test_scratching_stores_zero_and_starts_new_round(env):
    set_state(env, (1, 2, 3, 5, 6), roll_count=3)
    obs, reward, terminated, *_ = env.step(enter(y.LARGE_STRAIGHT))
    assert reward == 0
    assert obs[6 + y.LARGE_STRAIGHT] == 0
    assert obs[5] == 1
    assert not terminated


def test_upper_bonus_paid_once_on_crossing(env):
    filled = {y.ONES: 3, y.TWOS: 6, y.THREES: 9, y.FOURS: 12, y.FIVES: 15}
    set_state(env, (6, 6, 6, 1, 2), filled)
    _, reward, _, _, info = env.step(enter(y.SIXES))
    assert reward == 18 + 35
    assert info["upper_bonus"]
    assert info["upper_total"] == 63


def test_upper_bonus_not_paid_below_threshold(env):
    filled = {y.ONES: 3, y.TWOS: 6, y.THREES: 9, y.FOURS: 12, y.FIVES: 15}
    set_state(env, (6, 6, 1, 2, 3), filled)
    _, reward, _, _, info = env.step(enter(y.SIXES))
    assert reward == 12
    assert not info["upper_bonus"]


def test_upper_threshold_is_configurable():
    env = YahtzeeEnv(upper_threshold=3)
    env.reset(seed=0)
    set_state(env, (1, 1, 1, 2, 3))
    _, reward, *_ = env.step(enter(y.ONES))
    assert reward == 3 + 35


def test_rolling_yahtzee_with_open_slot_has_no_joker(env):
    set_state(env, (2, 2, 2, 2, 2), {y.TWOS: 4})
    mask = env.action_mask()
    assert y.ONES in categories(mask)
    _, reward, *_ = env.step(enter(y.FULL_HOUSE))
    assert reward == 0


def test_yahtzee_bonus_and_forced_upper(env):
    set_state(env, (2, 2, 2, 2, 2), {y.YAHTZEE: 50})
    assert categories(env.action_mask()) == {y.TWOS}
    _, reward, _, _, info = env.step(enter(y.TWOS))
    assert reward == 10 + 100
    assert info["yahtzees"] == 2


def test_joker_after_scratched_yahtzee_pays_no_bonus(env):
    set_state(env, (2, 2, 2, 2, 2), {y.YAHTZEE: 0, y.TWOS: 4})
    assert y.ONES not in categories(env.action_mask())
    _, reward, _, _, info = env.step(enter(y.LARGE_STRAIGHT))
    assert reward == 40
    assert info["yahtzees"] == 0


def test_joker_falls_back_to_upper_when_lower_is_full(env):
    filled = {c: 0 for c in range(y.THREE_OF_A_KIND, y.CHANCE + 1)}
    filled[y.YAHTZEE] = 50
    filled[y.TWOS] = 4
    set_state(env, (2, 2, 2, 2, 2), filled)
    assert categories(env.action_mask()) == {y.ONES, y.THREES, y.FOURS, y.FIVES, y.SIXES}
    _, reward, *_ = env.step(enter(y.ONES))
    assert reward == 100


def test_game_ends_after_last_slot(env):
    set_state(env, (1, 2, 3, 4, 6), {c: 0 for c in range(y.CHANCE)})
    obs, reward, terminated, truncated, info = env.step(enter(y.CHANCE))
    assert (reward, terminated, truncated) == (16, True, False)
    assert env.observation_space.contains(obs)
    assert not info["action_mask"].any()
    with pytest.raises(RuntimeError):
        env.step(0)


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        YahtzeeEnv().step(0)


def test_random_games_stay_consistent():
    env = YahtzeeEnv()
    obs, info = env.reset(seed=3)
    rng = np.random.default_rng(3)
    for _ in range(300):
        total, steps = 0, 0
        terminated = False
        while not terminated:
            assert (compute_action_mask(obs) == info["action_mask"]).all()
            assert (obs[6:] == BLANK).sum() == 14 - info["round"]
            action = rng.choice(np.flatnonzero(info["action_mask"]))
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert not truncated
            total += reward
            steps += 1
        assert 13 <= steps <= 39
        assert total == info["score"]
        filled = obs[6:].sum()
        bonus = 35 * info["upper_bonus"]
        assert (total - filled - bonus) % 100 == 0
        obs, info = env.reset()
