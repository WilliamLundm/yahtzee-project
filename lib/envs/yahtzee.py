import gymnasium as gym
import numpy as np

from gymnasium import spaces


NUM_DICE = 5
MAX_ROLLS = 3
NUM_KEEP_ACTIONS = 2**NUM_DICE  # 0-31, bit i set = keep die i
NUM_CATEGORIES = 13  # 32-44, enter the dice in a scorecard slot
NUM_ACTIONS = NUM_KEEP_ACTIONS + NUM_CATEGORIES

BLANK = -1  # A scorecard slot not entered yet. 0 means scratched.

ONES, TWOS, THREES, FOURS, FIVES, SIXES = range(6)
THREE_OF_A_KIND, FOUR_OF_A_KIND, FULL_HOUSE = 6, 7, 8
SMALL_STRAIGHT, LARGE_STRAIGHT, YAHTZEE, CHANCE = 9, 10, 11, 12

CATEGORY_NAMES = [
    "Ones",
    "Twos",
    "Threes",
    "Fours",
    "Fives",
    "Sixes",
    "Three of a Kind",
    "Four of a Kind",
    "Full House",
    "Small Straight",
    "Large Straight",
    "Yahtzee",
    "Chance",
]
CATEGORY_MAX = [5, 10, 15, 20, 25, 30, 30, 30, 25, 30, 40, 50, 30]
NUM_FEATURES = 74  # Length of encode_state()

FULL_HOUSE_SCORE = 25
SMALL_STRAIGHT_SCORE = 30
LARGE_STRAIGHT_SCORE = 40
YAHTZEE_SCORE = 50
YAHTZEE_BONUS = 100

# Slices of the flat observation vector
DICE_SLICE = slice(0, NUM_DICE)
ROLL_INDEX = NUM_DICE
SCORECARD_SLICE = slice(NUM_DICE + 1, NUM_DICE + 1 + NUM_CATEGORIES)


def is_joker(dice, scorecard):  # Five of a kind with the Yahtzee slot already used?
    return dice[0] == dice[-1] and scorecard[YAHTZEE] != BLANK


def score_category(dice, category, joker=False):
    """
    Points the dice (sorted, values 1-6) are worth in a category. With joker=True
    Full House and the straights pay out in full (official Joker rules). The
    Yahtzee bonus is not part of this; it is paid by the environment.
    """
    counts = np.bincount(dice, minlength=7).tolist()
    if category <= SIXES:
        return counts[category + 1] * (category + 1)
    if category == THREE_OF_A_KIND:
        return int(sum(dice)) if max(counts) >= 3 else 0
    if category == FOUR_OF_A_KIND:
        return int(sum(dice)) if max(counts) >= 4 else 0
    if category == FULL_HOUSE:
        return FULL_HOUSE_SCORE if joker or sorted(counts)[-2:] == [2, 3] else 0
    if category == SMALL_STRAIGHT:
        straight = any(all(counts[v + i] for i in range(4)) for v in range(1, 4))
        return SMALL_STRAIGHT_SCORE if joker or straight else 0
    if category == LARGE_STRAIGHT:
        straight = any(all(counts[v + i] for i in range(5)) for v in range(1, 3))
        return LARGE_STRAIGHT_SCORE if joker or straight else 0
    if category == YAHTZEE:
        return YAHTZEE_SCORE if max(counts) == 5 else 0
    return int(sum(dice))  # Chance


def open_categories(dice, scorecard):
    """
    Boolean array of the categories that can be entered. Every blank slot, unless
    the dice are a Joker, which (forced Joker rule) must go in the matching upper
    slot if blank, else in any blank lower slot, else in any blank upper slot.
    """
    blank = scorecard == BLANK
    if not is_joker(dice, scorecard):
        return blank
    matching = np.zeros(NUM_CATEGORIES, dtype=bool)
    matching[dice[0] - 1] = True
    if blank[dice[0] - 1]:
        return matching
    lower = blank.copy()
    lower[: SIXES + 1] = False
    return lower if lower.any() else blank


def compute_action_mask(obs):
    """
    The legal actions in an observation, as an int8 array of length NUM_ACTIONS
    (1 = legal). All zeros once the game is over. The mask depends on the
    observation alone, so a policy can call this directly, and it can be passed
    straight to env.action_space.sample(mask=...).
    """
    categories = open_categories(obs[DICE_SLICE], obs[SCORECARD_SLICE])
    mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
    mask[NUM_KEEP_ACTIONS:] = categories
    if obs[ROLL_INDEX] < MAX_ROLLS and categories.any():
        mask[:NUM_KEEP_ACTIONS] = 1
    return mask


def encode_state(obs, upper_threshold=63):
    """
    Feature vector phi(s) of an observation, for neural network solvers. This is
    the best representation from Pape 2025 (arXiv:2601.00007), sections 4.2 and 5.2:

        30  one-hot of each sorted die
         6  count of each face, divided by 5
        13  closed scorecard slots (u(c))
         1  upper total / threshold, clamped to 1 (bonus progress)
         1  filled slots / 12 (game progress)
         3  one-hot of the roll
         1  Joker active
         6  entering the dice in this open upper slot reaches the bonus (lock-in)
        13  what the dice score in each open slot, divided by that slot's maximum

    The paper names the last feature but does not define it, so its form is ours.
    """
    dice = obs[DICE_SLICE]
    scorecard = obs[SCORECARD_SLICE]
    closed = scorecard != BLANK
    joker = is_joker(dice, scorecard)
    potential = np.array(
        [score_category(dice, c, joker) for c in range(NUM_CATEGORIES)]
    )
    upper_total = scorecard[: SIXES + 1][closed[: SIXES + 1]].sum()
    lock_in = (upper_total + potential[: SIXES + 1] >= upper_threshold) & ~closed[: SIXES + 1]
    return np.concatenate(
        (
            np.eye(6)[dice - 1].ravel(),
            np.bincount(dice, minlength=7)[1:] / NUM_DICE,
            closed,
            [min(upper_total / upper_threshold, 1)],
            [closed.sum() / 12],
            np.eye(MAX_ROLLS)[obs[ROLL_INDEX] - 1],
            [joker],
            lock_in,
            potential / CATEGORY_MAX * ~closed,
        ),
        dtype=np.float32,
    )


class YahtzeeEnv(gym.Env):
    """Single player Yahtzee under the official rules
    A game is 13 rounds. Each round starts with all five dice rolled. The player
    may then twice choose dice to keep and reroll the others, and ends the round
    by entering the dice in one blank scorecard slot.

    Upper section bonus: 35 points once Ones to Sixes add up to 63 or more.
    Yahtzee bonus: 100 points for each further Yahtzee once the Yahtzee slot
    holds 50. Five of a kind with the Yahtzee slot already used (50 or scratched)
    is a Joker and follows the forced Joker rule, see open_categories().

    Observation: a flat MultiDiscrete vector of 19 integers
        [0:5]   the dice, values 1-6, always sorted ascending
        [5]     roll count, 1-3
        [6:19]  scorecard in CATEGORY_NAMES order, -1 = blank, 0 = scratched
    The dice are sorted because their order never matters, which shrinks the
    state space. The vector is Markov: the upper total can be read off the
    scorecard, and whether a Yahtzee bonus is still available off the Yahtzee slot.

    Actions: Discrete(45)
        0-31    keep the dice whose bit is set in the action and reroll the
                others, where bit i refers to position i of the sorted dice
                (31 keeps all five and only uses up a roll)
        32-44   enter the dice in scorecard slot (action - 32)
    Which actions are legal changes every step, see compute_action_mask(). The
    mask is also in info["action_mask"]. An illegal action raises a ValueError.

    Reward: the points the step adds to the game score, so 0 for a reroll, and
    the bonuses are paid on the step that earns them. The undiscounted return of
    a game equals its final score. Reward shaping does not belong in here; apply
    it in a wrapper or in AbstractSolver.calc_reward.

    Info: action_mask, score, upper_total, upper_bonus (bool, threshold reached),
    yahtzees (number scored, bonus Yahtzees included), round (1-13).

    upper_threshold and upper_bonus can be changed to study how the distance to
    the bonus affects learning. 63 and 35 are the official values.

    reset(options={"scorecard": [...]}) starts a game from a partly filled
    scorecard instead of an empty one. The score then starts at the points
    already on it, plus the upper bonus if it is already reached.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, render_mode=None, upper_threshold=63, upper_bonus=35):
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.upper_threshold = upper_threshold
        self.upper_bonus = upper_bonus

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.MultiDiscrete(
            [6] * NUM_DICE + [MAX_ROLLS] + [m + 2 for m in CATEGORY_MAX],
            dtype=np.int64,
            start=[1] * NUM_DICE + [1] + [BLANK] * NUM_CATEGORIES,
        )
        self.nA = NUM_ACTIONS
        self.name = "Yahtzee"

        self.dice = None
        self.scorecard = None
        self.roll_count = 0
        self.score = 0
        self.yahtzee_bonuses = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.scorecard = np.full(NUM_CATEGORIES, BLANK, dtype=np.int64)
        self.score = 0
        self.yahtzee_bonuses = 0
        if options and options.get("scorecard") is not None:
            # Start mid-game, at the first roll of a round (curriculum learning)
            scorecard = np.asarray(options["scorecard"], dtype=np.int64)
            if scorecard.shape != (NUM_CATEGORIES,) or not (scorecard == BLANK).any():
                raise ValueError("scorecard must have 13 slots, at least one blank")
            self.scorecard = scorecard.copy()
            self.score = int(scorecard[scorecard != BLANK].sum())
            if self.upper_total() >= self.upper_threshold:
                self.score += self.upper_bonus
        self._start_round()
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.scorecard is None or self._game_over():
            raise RuntimeError("step() called before reset() or after the game ended")
        action = int(action)
        if not 0 <= action < NUM_ACTIONS or not self.action_mask()[action]:
            raise ValueError(f"Illegal action {action} in state {self._get_obs()}")

        if action < NUM_KEEP_ACTIONS:
            reward = 0
            self._reroll(action)
        else:
            reward = self._enter(action - NUM_KEEP_ACTIONS)
            self.score += reward
            if not self._game_over():
                self._start_round()

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), self._game_over(), False, self._get_info()

    def action_mask(self):
        return compute_action_mask(self._get_obs())

    def upper_total(self):
        upper = self.scorecard[: SIXES + 1]
        return int(upper[upper != BLANK].sum())

    def render(self):
        if self.scorecard is None:
            return None
        lines = [
            f"Dice: {self.dice.tolist()}  Roll: {self.roll_count}/{MAX_ROLLS}",
        ]
        for name, value in zip(CATEGORY_NAMES, self.scorecard):
            lines.append(f"  {name:<16}{'-' if value == BLANK else value:>4}")
        lines.append(f"  {'Upper total':<16}{self.upper_total():>4}")
        lines.append(f"  {'Score':<16}{self.score:>4}")
        text = "\n".join(lines)
        if self.render_mode == "human":
            print(text + "\n")
        return text

    def _start_round(self):
        self.dice = np.sort(self.np_random.integers(1, 7, size=NUM_DICE))
        self.roll_count = 1

    def _reroll(self, keep):
        for i in range(NUM_DICE):
            if not keep >> i & 1:
                self.dice[i] = self.np_random.integers(1, 7)
        self.dice.sort()
        self.roll_count += 1

    def _enter(self, category):
        reward = 0
        joker = is_joker(self.dice, self.scorecard)
        if joker and self.scorecard[YAHTZEE] == YAHTZEE_SCORE:
            reward += YAHTZEE_BONUS
            self.yahtzee_bonuses += 1

        upper_before = self.upper_total()
        points = score_category(self.dice, category, joker)
        self.scorecard[category] = points
        reward += points
        if upper_before < self.upper_threshold <= self.upper_total():
            reward += self.upper_bonus
        return reward

    def _game_over(self):
        return not (self.scorecard == BLANK).any()

    def _get_obs(self):
        return np.concatenate((self.dice, [self.roll_count], self.scorecard))

    def _get_info(self):
        return {
            "action_mask": self.action_mask(),
            "score": self.score,
            "upper_total": self.upper_total(),
            "upper_bonus": self.upper_total() >= self.upper_threshold,
            "yahtzees": int(self.scorecard[YAHTZEE] == YAHTZEE_SCORE)
            + self.yahtzee_bonuses,
            "round": min(int((self.scorecard != BLANK).sum()) + 1, NUM_CATEGORIES),
        }
