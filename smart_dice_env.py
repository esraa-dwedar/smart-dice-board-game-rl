"""
Smart Dice Board Game  -  Gymnasium environment + classical reference solvers.

Core (deterministic) version from the course project:
  * Board squares 1..N, start = 1, goal = N (must be reached by EXACT landing).
  * Action  a in {0..5}  means "roll dice value a+1"   (agent CHOOSES the dice).
  * Observation = current square, Discrete(N) (obs = square-1).
  * Rewards: goal +100, ladder +20, normal -1, snake -20, invalid move -10.
  * Invalid-action rule (documented, as the spec requires): a move that would go
    beyond square N is *penalised* (-10), the agent *stays* where it is, and the
    step still counts toward the episode limit.
  * Episode ends when the goal is reached (terminated) or after `max_steps`
    moves (truncated).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DEFAULT_REWARDS = dict(goal=100.0, ladder=20.0, normal=-1.0, snake=-20.0, invalid=-10.0)


# --------------------------------------------------------------------------- #
# Board
# --------------------------------------------------------------------------- #
@dataclass
class Board:
    n: int
    snakes: dict = field(default_factory=dict)    # head -> tail  (tail < head)
    ladders: dict = field(default_factory=dict)   # base -> top   (top > base)

    def step(self, pos: int, dice: int, rewards=DEFAULT_REWARDS):
        """Pure transition function. Returns (new_pos, reward, terminated, kind)."""
        target = pos + dice
        if target > self.n:
            return pos, rewards["invalid"], False, "invalid"
        if target == self.n:
            return target, rewards["goal"], True, "goal"
        if target in self.ladders:
            return self.ladders[target], rewards["ladder"], False, "ladder"
        if target in self.snakes:
            return self.snakes[target], rewards["snake"], False, "snake"
        return target, rewards["normal"], False, "normal"


def generate_board(n: int, n_snakes: int, n_ladders: int, seed: int = 0,
                   allow_reward_loops: bool = False) -> Board:
    """Random but reproducible board.

    All snake/ladder end points are distinct squares in 2..N-1 (no chaining, so the
    'apply the transition immediately' rule is unambiguous). Each snake/ladder spans
    at least max(3, N//10) squares. Boards where the goal is unreachable or the
    shortest path is trivially short are rejected. Unless `allow_reward_loops`, boards
    that contain a positive-reward loop under the default rewards are rejected too, so
    that "maximise return" and "reach the goal" are consistent objectives.
    """
    rng = random.Random(seed)
    min_span = max(3, n // 10)
    for _ in range(10_000):
        used: set[int] = set()
        snakes, ladders = {}, {}
        ok = True
        for _ in range(n_ladders):
            for _ in range(200):
                base = rng.randint(2, n - 1 - min_span)
                top = rng.randint(base + min_span, n - 1)
                if base not in used and top not in used and base != top:
                    used |= {base, top}
                    ladders[base] = top
                    break
            else:
                ok = False
        for _ in range(n_snakes):
            for _ in range(200):
                head = rng.randint(2 + min_span, n - 1)
                tail = rng.randint(2, head - min_span)
                if head not in used and tail not in used and head != tail:
                    used |= {head, tail}
                    snakes[head] = tail
                    break
            else:
                ok = False
        if not ok:
            continue
        b = Board(n, snakes, ladders)
        d = bfs_moves_to_goal(b)
        if np.isfinite(d[1]) and d[1] >= max(4, n // 12) and \
                (allow_reward_loops or not has_positive_cycle(b)):
            return b
    raise RuntimeError("could not generate a valid board")


# --------------------------------------------------------------------------- #
# Classical reference solvers (used ONLY for evaluation, never for learning)
# --------------------------------------------------------------------------- #
def bfs_moves_to_goal(board: Board) -> np.ndarray:
    """dist[s] = minimum number of dice rolls from square s to the goal (BFS on the
    reversed graph). Index 0 unused."""
    n = board.n
    rev = {s: [] for s in range(1, n + 1)}
    for s in range(1, n):
        for d in range(1, 7):
            ns, _, _, kind = board.step(s, d)
            if kind != "invalid":
                rev[ns].append(s)
    dist = np.full(n + 1, np.inf)
    dist[n] = 0
    frontier = [n]
    while frontier:
        nxt = []
        for v in frontier:
            for u in rev[v]:
                if dist[u] == np.inf:
                    dist[u] = dist[v] + 1
                    nxt.append(u)
        frontier = nxt
    return dist


def bfs_path(board: Board, start: int = 1):
    """One shortest sequence of dice values (greedy on the BFS distance table)."""
    dist = bfs_moves_to_goal(board)
    pos, dice_seq, total = start, [], 0.0
    while pos != board.n:
        best = min(range(1, 7), key=lambda d: dist[board.step(pos, d)[0]]
                   if board.step(pos, d)[3] != "invalid" else np.inf)
        pos, r, _, _ = board.step(pos, best)
        dice_seq.append(best)
        total += r
    return dice_seq, total


def value_iteration(board: Board, rewards=DEFAULT_REWARDS, gamma: float = 1.0, tol=1e-9):
    """Optimal values/policy for the *reward-maximising* objective (planner with a
    full model). Returns V (index 0 unused) and greedy policy pi[s] in 1..6."""
    n = board.n
    V = np.zeros(n + 1)
    for _ in range(20_000):
        delta = 0.0
        for s in range(1, n):
            best = -np.inf
            for d in range(1, 7):
                ns, r, term, _ = board.step(s, d, rewards)
                best = max(best, r + (0.0 if term else gamma * V[ns]))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < tol:
            break
    pi = np.zeros(n + 1, dtype=int)
    for s in range(1, n):
        qs = []
        for d in range(1, 7):
            ns, r, term, _ = board.step(s, d, rewards)
            qs.append(r + (0.0 if term else gamma * V[ns]))
        pi[s] = int(np.argmax(qs)) + 1
    return V, pi


def has_positive_cycle(board: Board, rewards=DEFAULT_REWARDS) -> bool:
    """True if a loop of moves exists whose total reward is > 0 (reward hacking:
    e.g. +20 ladder, +20 ladder, -20 snake, repeat). Bellman-Ford style test: with
    no positive cycle, values converge within ~N sweeps; otherwise they keep growing."""
    n = board.n
    V = np.zeros(n + 1)
    for _ in range(4 * n):
        newV = V.copy()
        for s_ in range(1, n):
            newV[s_] = max(r + (0.0 if t else V[ns])
                           for ns, r, t, _ in (board.step(s_, d, rewards) for d in range(1, 7)))
        if np.abs(newV - V).max() < 1e-9:
            return False
        V = newV
    return True


# --------------------------------------------------------------------------- #
# Gymnasium environment
# --------------------------------------------------------------------------- #
class SmartDiceEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, board: Board | None = None, board_size: int = 30,
                 n_snakes: int = 3, n_ladders: int = 3, board_seed: int = 0,
                 max_steps: int | None = None, rewards: dict | None = None,
                 render_mode: str | None = None, allow_reward_loops: bool = False):
        super().__init__()
        self.board = board or generate_board(board_size, n_snakes, n_ladders, board_seed,
                                             allow_reward_loops)
        self.n = self.board.n
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        self.max_steps = max_steps or 3 * self.n
        self.render_mode = render_mode
        self.observation_space = spaces.Discrete(self.n)        # square-1
        self.action_space = spaces.Discrete(6)                  # dice value-1
        self.pos, self.t = 1, 0

    def _obs(self):
        return self.pos - 1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = int((options or {}).get("start", 1))
        self.t = 0
        return self._obs(), {"position": self.pos}

    def step(self, action):
        dice = int(action) + 1
        self.pos, reward, terminated, kind = self.board.step(self.pos, dice, self.rewards)
        self.t += 1
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"position": self.pos, "dice": dice, "event": kind, "success": terminated}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        return f"step {self.t:3d}  square {self.pos}/{self.n}"


# --------------------------------------------------------------------------- #
# Evaluation helpers shared by every algorithm
# --------------------------------------------------------------------------- #
def rollout(env: SmartDiceEnv, act_fn, start: int = 1, record: bool = False):
    """Play one game greedily. act_fn(obs:int)->action:int. Returns dict."""
    obs, _ = env.reset(options={"start": start})
    total, moves, success, trace = 0.0, 0, False, [start]
    while True:
        obs, r, term, trunc, info = env.step(act_fn(obs))
        total += r
        moves += 1
        trace.append(info["position"])
        if term or trunc:
            success = term
            break
    out = dict(success=success, moves=moves, reward=total)
    if record:
        out["trace"] = trace
    return out


def evaluate_all_starts(env: SmartDiceEnv, act_fn):
    """Greedy policy from EVERY non-goal square: success rate and mean moves
    (only over successes). Measures policy quality over the whole state space,
    not just along the path from square 1."""
    res = [rollout(env, act_fn, s) for s in range(1, env.n)]
    succ = [r for r in res if r["success"]]
    return dict(success_rate=len(succ) / len(res),
                mean_moves=float(np.mean([r["moves"] for r in succ])) if succ else float("nan"))


# Register so the env can be created with gym.make("SmartDice-v0", board_size=50, ...)
if "SmartDice-v0" not in gym.registry:
    gym.register(id="SmartDice-v0", entry_point="smart_dice_env:SmartDiceEnv")
