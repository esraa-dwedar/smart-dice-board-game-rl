"""Run the full experiment grid. Results -> results/<board>_<algo>_s<seed>.json (skips finished runs)."""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from rl_algos import run_sb3, run_tabular, random_policy_stats
from smart_dice_env import SmartDiceEnv, bfs_moves_to_goal, bfs_path, value_iteration

BOARDS = {30: dict(n_snakes=3, n_ladders=3, steps=15_000, eps=1000, eval_freq=500),
          50: dict(n_snakes=5, n_ladders=5, steps=40_000, eps=2000, eval_freq=1000),
          100: dict(n_snakes=8, n_ladders=8, steps=120_000, eps=5000, eval_freq=1000)}
DRL_SEEDS, TAB_SEEDS = [0, 1, 2], [0, 1, 2, 3, 4]

def main():
    # reference info (board layout, BFS optimum, optimal return, random policy)
    ref = {}
    for N, c in BOARDS.items():
        kw = dict(board_size=N, n_snakes=c["n_snakes"], n_ladders=c["n_ladders"], board_seed=0)
        env = SmartDiceEnv(**kw); b = env.board
        dist = bfs_moves_to_goal(b); seq, ret = bfs_path(b); V, pi = value_iteration(b)
        ref[N] = dict(snakes={int(k): v for k, v in b.snakes.items()}, ladders={int(k): v for k, v in b.ladders.items()},
                      bfs_moves=float(dist[1]), bfs_dice=seq, bfs_path_return=ret, optimal_return=float(V[1]),
                      max_steps=env.max_steps, random=random_policy_stats(kw), steps=c["steps"], episodes=c["eps"])
    json.dump(ref, open("results/reference.json", "w"), indent=1)

    for N, c in BOARDS.items():
        kw = dict(board_size=N, n_snakes=c["n_snakes"], n_ladders=c["n_ladders"], board_seed=0)
        jobs = [(a, s) for a in ["QLearning", "SARSA"] for s in TAB_SEEDS] + \
               [(a, s) for a in ["DQN", "PPO", "A2C"] for s in DRL_SEEDS]
        for algo, seed in jobs:
            path = f"results/{N}_{algo}_s{seed}.json"
            if os.path.exists(path):
                continue
            t0 = time.time()
            if algo in ("QLearning", "SARSA"):
                res = run_tabular(algo, kw, c["eps"], seed)
            else:
                res = run_sb3(algo, kw, c["steps"], seed, eval_freq=c["eval_freq"])
            json.dump(res, open(path, "w"))
            print(f"[{time.strftime('%H:%M:%S')}] N={N} {algo} seed={seed} {time.time()-t0:.0f}s "
                  f"greedy_moves={res['final_greedy']['moves']} reward={res['final_greedy']['reward']:.0f} "
                  f"last100_succ={res['last100']['success']:.2f}", flush=True)

if __name__ == "__main__":
    main()
