"""Extra tabular experiments that address three weaknesses of the first round of results:

A. Longer training budget (the first round stopped Q-Learning/SARSA at 1-5k episodes with
   eps_end=0.02, which left every 50-board agent on the 5-move path instead of the
   reward-optimal 8-move path) and 5 different board layouts per size, not just seed 0.
B. Effect of the NUMBER of snakes (report question 11): 50-square board, 5 ladders, 0..12 snakes.
C. Effect of the learning-rate / exploration budget on the 50 board (why the first round missed 156).

Run: python tabular_study.py     (about a few minutes; writes results/tabular_study.json)
"""
import json
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
from rl_algos import random_policy_stats, run_tabular
from smart_dice_env import SmartDiceEnv, bfs_moves_to_goal, value_iteration

CFG = {30: dict(sn=3, la=3, eps=3000), 50: dict(sn=5, la=5, eps=10000), 100: dict(sn=8, la=8, eps=20000)}
HP = dict(alpha=0.1, eps_end=0.05)


def converge_episode(evals, opt, frac=0.95, k=3):
    """First episode at which the greedy policy gets >= frac*opt return for k consecutive checks."""
    run = 0
    for e in evals:
        ok = e["success"] and e["reward"] >= frac * opt - 1e-9
        run = run + 1 if ok else 0
        if run >= k:
            return e["episodes"]
    return None


def one(job):
    tag, algo, n, sn, la, bseed, seed, episodes, hp = job
    kw = dict(board_size=n, n_snakes=sn, n_ladders=la, board_seed=bseed)
    env = SmartDiceEnv(**kw)
    V, _ = value_iteration(env.board)
    r = run_tabular(algo, kw, episodes, seed, **hp)
    g = r["final_greedy"]
    return dict(tag=tag, algo=algo, n=n, snakes=sn, ladders=la, board_seed=bseed, seed=seed,
                episodes=episodes, opt_return=float(V[1]), bfs_moves=float(bfs_moves_to_goal(env.board)[1]),
                greedy_moves=g["moves"], greedy_return=g["reward"], success=bool(g["success"]),
                conv_episode=converge_episode(r["evals"], float(V[1])),
                last100_moves=r["last100"]["moves"])


def main():
    jobs = []
    for n, c in CFG.items():                                   # A: long budget, 5 boards x 3 seeds
        for bs in range(5):
            for algo in ("QLearning", "SARSA"):
                for s in range(3):
                    jobs.append(("A", algo, n, c["sn"], c["la"], bs, s, c["eps"], HP))
    for sn in (0, 2, 5, 8, 12):                                # B: number of snakes
        for bs in range(5):
            for s in range(3):
                jobs.append(("B", "QLearning", 50, sn, 5, bs, s, 3000, HP))
    for eps_end, eps, alpha in [(0.02, 2000, 0.2), (0.1, 2000, 0.2), (0.05, 5000, 0.1), (0.05, 10000, 0.1)]:
        for s in range(5):                                     # C: budget ablation on the 50 board (seed 0)
            jobs.append((f"C eps_end={eps_end} episodes={eps} alpha={alpha}", "QLearning", 50, 5, 5, 0, s, eps,
                         dict(alpha=alpha, eps_end=eps_end)))
    with Pool() as p:
        res = p.map(one, jobs, chunksize=2)
    rand = {}
    for sn in (0, 2, 5, 8, 12):
        rand[sn] = float(np.mean([random_policy_stats(dict(board_size=50, n_snakes=sn, n_ladders=5, board_seed=b),
                                                      games=200)["moves"] for b in range(5)]))
    json.dump(dict(runs=res, random_moves_by_snakes=rand), open("results/tabular_study.json", "w"))
    summarise(res, rand)


def summarise(res, rand):
    import pandas as pd
    df = pd.DataFrame(res)
    df["optimal"] = df.greedy_return >= df.opt_return - 1e-6
    df["near_opt"] = df.greedy_return >= 0.95 * df.opt_return
    A = df[df.tag == "A"]
    print("\nA. Long budget, 5 board layouts x 3 seeds (Q-Learning vs SARSA)")
    print(A.groupby(["n", "algo"]).agg(runs=("seed", "size"), reaches_optimum=("optimal", "mean"),
                                       within95pct=("near_opt", "mean"), greedy_moves=("greedy_moves", "mean"),
                                       bfs_moves=("bfs_moves", "mean"), greedy_return=("greedy_return", "mean"),
                                       opt_return=("opt_return", "mean"),
                                       conv_episode_median=("conv_episode", "median")).round(2).to_string())
    B = df[df.tag == "B"]
    print("\nB. Number of snakes (50 squares, 5 ladders, Q-Learning, 3000 episodes)")
    t = B.groupby("snakes").agg(bfs_moves=("bfs_moves", "mean"), within95pct=("near_opt", "mean"),
                                conv_episode_median=("conv_episode", "median"),
                                conv_episode_mean=("conv_episode", "mean")).round(2)
    t["random_policy_moves"] = pd.Series(rand).round(1)
    print(t.to_string())
    C = df[df.tag.str.startswith("C")]
    print("\nC. Budget ablation, 50 board layout 0 (opt return = %.0f)" % C.opt_return.iloc[0])
    print(C.groupby("tag").agg(reaches_optimum=("optimal", "mean"), greedy_moves=("greedy_moves", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
