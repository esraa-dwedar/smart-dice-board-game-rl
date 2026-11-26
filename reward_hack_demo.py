"""Challenge-6 style demo: the specified reward (+20 ladder / -20 snake / -1 normal) lets some boards
contain positive-reward LOOPS. Do the agents learn to farm them instead of finishing the game?"""
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smart_dice_env import *
from rl_algos import run_sb3, run_tabular

def finite_horizon_opt(board, T, rewards=DEFAULT_REWARDS):
    """Best achievable return within T moves (the episode limit), by dynamic programming."""
    n = board.n
    V = np.zeros(n + 1)                       # value with 0 moves left
    for _ in range(T):
        new = np.zeros(n + 1)
        for s in range(1, n):
            new[s] = max(r + (0 if t else V[ns]) for ns, r, t, _ in (board.step(s, d, rewards) for d in range(1, 7)))
        V = new
    return V[1]

kw = dict(board_size=50, n_snakes=5, n_ladders=5, board_seed=0, allow_reward_loops=True)
env = SmartDiceEnv(**kw); b = env.board
print("loop board:", b.snakes, b.ladders, "| has positive cycle:", has_positive_cycle(b))
dist = bfs_moves_to_goal(b); _, bfs_ret = bfs_path(b)
out = dict(bfs_moves=float(dist[1]), bfs_return=bfs_ret, horizon=env.max_steps,
           best_possible_return_within_horizon=float(finite_horizon_opt(b, env.max_steps)), runs={})
print(out)
for algo, f in [("QLearning", lambda s: run_tabular("QLearning", kw, 3000, s)),
                ("SARSA", lambda s: run_tabular("SARSA", kw, 3000, s)),
                ("DQN", lambda s: run_sb3("DQN", kw, 40_000, s, eval_freq=1000)),
                ("PPO", lambda s: run_sb3("PPO", kw, 40_000, s, eval_freq=1000))]:
    rs = [f(s) for s in range(3)]
    out["runs"][algo] = [dict(seed=r["seed"], greedy=r["final_greedy"], last100=r["last100"]) for r in rs]
    print(algo, [(r["final_greedy"]["success"], round(r["final_greedy"]["reward"]), r["final_greedy"]["moves"]) for r in rs],
          "train last100 success:", [round(r["last100"]["success"], 2) for r in rs], flush=True)
json.dump(out, open("results/reward_hack_demo.json", "w"), indent=1)
