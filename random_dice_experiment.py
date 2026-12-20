"""Random dice + one re-roll token. Compare: never re-roll (pure chance), exact optimum (value iteration, uses the
model), tabular Q-Learning and SARSA (model-free).  Boards: same 30/50/100 configurations as the core project.
Run: python random_dice_experiment.py   -> results/random_dice.json"""
import json
import warnings
import numpy as np
warnings.filterwarnings("ignore")
from random_dice_env import RandomDiceEnv, evaluate, solve_exact

CFG = {30: (3, 3, 20000), 50: (5, 5, 60000), 100: (8, 8, 150000)}


def train(env, algo, episodes, seed, alpha=0.1, gamma=1.0, eps_end=0.05):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, 2))
    decay = eps_end ** (1 / (episodes // 2)); eps = 1.0
    pick = lambda s, e: int(rng.integers(2)) if rng.random() < e else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
    curve = []
    for ep in range(1, episodes + 1):
        s, _ = env.reset(seed=int(rng.integers(1 << 30))); a = pick(s, eps); tot = 0.0
        while True:
            s2, r, te, tr, _ = env.step(a); a2 = pick(s2, eps); tot += r
            tgt = r if te else r + gamma * (Q[s2].max() if algo == "QLearning" else Q[s2, a2])
            Q[s, a] += alpha * (tgt - Q[s, a]); s, a = s2, a2
            if te or tr: break
        eps = max(eps_end, eps * decay)
        if ep % (episodes // 20) == 0:
            curve.append((ep, evaluate(env, lambda o: int(np.argmax(Q[o])), games=300, seed=10**6)["ret"]))
    return Q, curve


out = {}
for n, (sn, la, eps) in CFG.items():
    env = RandomDiceEnv(board_size=n, n_snakes=sn, n_ladders=la, board_seed=0, rerolls=1)
    V, pol = solve_exact(env.board, 1)
    V0, _ = solve_exact(env.board, 0)
    dec = lambda o: (o // 6 // 2 + 1, o // 6 % 2, o % 6 + 1)          # obs -> (square, tokens, dice)
    def opt_policy(o):
        s, k, d = dec(o); return int(pol[k, s, d]) if k else 0
    res = dict(exact_no_reroll=float(V0[0, 1]) if False else float(V0[0, 1]), exact_one_reroll=float(V[1, 1]),
               never_reroll=evaluate(env, lambda o: 0),
               optimal_policy=evaluate(env, opt_policy))
    for algo in ("QLearning", "SARSA"):
        runs = []
        for seed in range(3):
            Q, curve = train(env, algo, eps, seed)
            runs.append(dict(eval=evaluate(env, lambda o: int(np.argmax(Q[o])), seed=777), curve=curve))
        res[algo] = runs
    out[n] = res
    print(f"N={n}: exact E[return] no reroll {res['exact_no_reroll']:.1f} | with 1 reroll {res['exact_one_reroll']:.1f} | "
          f"sim never {res['never_reroll']['ret']:.1f} (moves {res['never_reroll']['moves']:.1f}, win {res['never_reroll']['win']:.2f}) | "
          f"sim optimal {res['optimal_policy']['ret']:.1f} (moves {res['optimal_policy']['moves']:.1f}, win {res['optimal_policy']['win']:.2f})")
    for algo in ("QLearning", "SARSA"):
        print("   ", algo, [(round(r['eval']['ret'], 1), round(r['eval']['moves'], 1), r['eval']['win']) for r in res[algo]], flush=True)
json.dump(out, open("results/random_dice.json", "w"))
