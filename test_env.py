"""Sanity checks: Gymnasium API compliance (SB3 check_env) and BFS / value-iteration consistency.
Run: python test_env.py"""
import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_checker import check_env

import smart_dice_env  # noqa: F401  (registers SmartDice-v0)
from smart_dice_env import SmartDiceEnv, bfs_moves_to_goal, bfs_path, rollout, value_iteration

for n, sn, la in [(30, 3, 3), (50, 5, 5), (100, 8, 8)]:
    env = gym.make("SmartDice-v0", board_size=n, n_snakes=sn, n_ladders=la, board_seed=0)
    check_env(env.unwrapped, warn=True)
    b = env.unwrapped.board
    # transition rules
    assert b.step(n - 1, 6)[3] == "invalid" and b.step(n - 1, 6)[0] == n - 1
    assert b.step(n - 1, 1)[3] == "goal"
    # BFS path really reaches the goal in dist[1] moves
    seq, _ = bfs_path(b)
    assert len(seq) == bfs_moves_to_goal(b)[1]
    # value-iteration greedy policy achieves V[1]
    V, pi = value_iteration(b)
    r = rollout(env.unwrapped, lambda o: int(pi[o + 1]) - 1)
    assert r["success"] and abs(r["reward"] - V[1]) < 1e-6, (r, V[1])
    print(f"N={n}: check_env OK, BFS={len(seq)} moves, optimal return={V[1]:.0f}")
print("all tests passed")
