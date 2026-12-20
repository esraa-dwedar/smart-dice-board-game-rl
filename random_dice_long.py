"""Long-budget follow-up to random_dice_experiment.py: Q-Learning with a small constant learning rate and
400k episodes (stochastic dice need far more experience than the deterministic game).
Run: python random_dice_long.py <board_size> <seed>   -> results/extra/random_dice_long_<N>_s<seed>.json"""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
src = open("random_dice_experiment.py").read().split("out = {}")[0]
exec(src)
n, seed = int(sys.argv[1]), int(sys.argv[2])
sn, la, _ = CFG[n]
env = RandomDiceEnv(board_size=n, n_snakes=sn, n_ladders=la, board_seed=0, rerolls=1)
V, _ = solve_exact(env.board, 1)
Q, curve = train(env, "QLearning", 400_000, seed, alpha=0.02)
ev = evaluate(env, lambda o: int(np.argmax(Q[o])), seed=777)
print(n, seed, "exact optimum", round(float(V[1, 1]), 1), "Q-Learning", ev)
json.dump(dict(n=n, seed=seed, optimum=float(V[1, 1]), eval=ev, curve=curve), open(f"results/extra/random_dice_long_{n}_s{seed}.json", "w"))
