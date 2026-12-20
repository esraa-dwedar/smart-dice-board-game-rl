"""Random-dice extension (spec Challenge 1 + Challenge 2, and graduate environment B).

MDP revision (spec "Important Modeling Note"): the dice value is now ENVIRONMENT randomness, not an action.
With no decisions the game is just a Markov reward process, so to keep it an RL problem the agent gets
ONE limited special action (Challenge 2):  after seeing the rolled value it may either
    action 0 = ACCEPT the roll and move,
    action 1 = RE-ROLL (allowed only while `rerolls` tokens remain; the roll is replaced by a new random one).
State  = (square, rerolls_left, rolled_value)   -> observation Discrete(N*(K+1)*6)
Rewards/transition rules are the same as the core game (goal +100, ladder +20, normal -1, snake -20, invalid -10);
a re-roll itself costs `reroll_cost` (default 0).
Objective: maximise expected return (equivalently, here, minimise expected rolls on boards without reward loops).
Exact optimum comes from value iteration over the known model (used only for evaluation).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from smart_dice_env import DEFAULT_REWARDS, Board, generate_board


class RandomDiceEnv(gym.Env):
    def __init__(self, board: Board | None = None, board_size=50, n_snakes=5, n_ladders=5, board_seed=0,
                 rerolls: int = 1, reroll_cost: float = 0.0, max_steps: int | None = None):
        super().__init__()
        self.board = board or generate_board(board_size, n_snakes, n_ladders, board_seed)
        self.n, self.K, self.reroll_cost = self.board.n, rerolls, reroll_cost
        self.max_steps = max_steps or 3 * self.n
        self.observation_space = spaces.Discrete(self.n * (self.K + 1) * 6)
        self.action_space = spaces.Discrete(2)

    def _obs(self):
        return ((self.pos - 1) * (self.K + 1) + self.tokens) * 6 + (self.dice - 1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos, self.tokens, self.t = 1, self.K, 0
        self.dice = int(self.np_random.integers(1, 7))
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        terminated, reward = False, 0.0
        if action == 1 and self.tokens > 0:
            self.tokens -= 1
            reward = self.reroll_cost
        else:                                   # accept (re-roll with no tokens left == accept)
            self.pos, reward, terminated, _ = self.board.step(self.pos, self.dice)
        self.dice = int(self.np_random.integers(1, 7))
        return self._obs(), reward, terminated, (not terminated) and self.t >= self.max_steps, {}


def solve_exact(board: Board, K: int, reroll_cost: float = 0.0, tol=1e-10):
    """Value iteration. V[k, s] = expected optimal return from square s with k rerolls, BEFORE the dice is
    rolled. Returns V and the best action table pol[k, s, d] (0 accept / 1 reroll)."""
    n = board.n
    V = np.zeros((K + 1, n + 1))
    def q_accept(k, s, d):
        ns, r, term, _ = board.step(s, d)
        return r + (0.0 if term else V[k, ns])
    for _ in range(50_000):
        delta = 0.0
        for k in range(K + 1):
            for s in range(1, n):
                tot = 0.0
                for d in range(1, 7):
                    best = q_accept(k, s, d)
                    if k > 0:
                        best = max(best, reroll_cost + V[k - 1, s])
                    tot += best / 6
                delta = max(delta, abs(tot - V[k, s])); V[k, s] = tot
        if delta < tol:
            break
    pol = np.zeros((K + 1, n + 1, 7), dtype=int)
    for k in range(1, K + 1):
        for s in range(1, n):
            for d in range(1, 7):
                pol[k, s, d] = int(reroll_cost + V[k - 1, s] > q_accept(k, s, d))
    return V, pol


def evaluate(env: RandomDiceEnv, policy, games=5000, seed=0):
    """policy(obs)->action. Returns mean return, mean moves, win rate within the step limit."""
    rets, moves, wins = [], [], []
    for g in range(games):
        o, _ = env.reset(seed=seed + g)
        tot = 0.0
        while True:
            o, r, te, tr, _ = env.step(policy(o))
            tot += r
            if te or tr:
                break
        rets.append(tot); moves.append(env.t); wins.append(te)
    return dict(ret=float(np.mean(rets)), moves=float(np.mean(moves)), win=float(np.mean(wins)))
