"""Why can Q-learning and SARSA end up with different policies?  Hold epsilon FIXED (no decay) so that
exploration noise is permanently part of the behaviour, then compare ONLINE performance (what the agent
actually earns while exploring) and the greedy policy each one learned.
Board: 100 squares (8 snakes). Many seeds, because tabular learning is cheap."""
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smart_dice_env import SmartDiceEnv, rollout

def run(algo, env_kw, eps, episodes, seed, alpha=0.2, gamma=0.99):
    rng = np.random.default_rng(seed)
    env = SmartDiceEnv(**env_kw); Q = np.zeros((env.n, 6))
    def pick(s):
        if rng.random() < eps: return int(rng.integers(6))
        q = Q[s]; return int(rng.choice(np.flatnonzero(q == q.max())))
    rets, snakes, lens = [], [], []
    for ep in range(episodes):
        s, _ = env.reset(); a = pick(s); R = 0; sn = 0
        while True:
            s2, r, te, tr, info = env.step(a); a2 = pick(s2); R += r; sn += info["event"] == "snake"
            tgt = r if te else r + gamma * (Q[s2].max() if algo == "QLearning" else Q[s2, a2])
            Q[s, a] += alpha * (tgt - Q[s, a]); s, a = s2, a2
            if te or tr: break
        rets.append(R); snakes.append(sn); lens.append(env.t)
    g = rollout(SmartDiceEnv(board=env.board), lambda o: int(np.argmax(Q[o])), record=True)
    # exposure of the greedy path: how many snake heads lie within one dice roll (1-6 squares ahead) of each square visited
    heads = set(env.board.snakes)
    exposure = sum(any((p + d) in heads for d in range(1, 7)) for p in g["trace"][:-1])
    return dict(online_return=float(np.mean(rets[-500:])), online_snakes=float(np.mean(snakes[-500:])),
                online_moves=float(np.mean(lens[-500:])), greedy_moves=g["moves"], greedy_return=g["reward"],
                path=g["trace"], exposure=int(exposure), exposure_frac=exposure / max(1, g["moves"]))

out = {}
for N, ns in [(100, 8)]:
    kw = dict(board_size=N, n_snakes=ns, n_ladders=ns, board_seed=0)
    for eps in [0.1, 0.3]:
        for algo in ["QLearning", "SARSA"]:
            rs = [run(algo, kw, eps, 3000, s) for s in range(20)]
            out[f"{N}_eps{eps}_{algo}"] = rs
            print(f"N={N} eps={eps} {algo:9s} online return {np.mean([r['online_return'] for r in rs]):7.1f} | snakes/ep {np.mean([r['online_snakes'] for r in rs]):.2f} | "
                  f"online moves {np.mean([r['online_moves'] for r in rs]):5.1f} | greedy moves {np.mean([r['greedy_moves'] for r in rs]):5.1f} "
                  f"| greedy return {np.mean([r['greedy_return'] for r in rs]):6.1f} | snake-exposed path squares {np.mean([r['exposure_frac'] for r in rs]):.2f}")
        pq = [tuple(r["path"]) for r in out[f"{N}_eps{eps}_QLearning"]]; ps = [tuple(r["path"]) for r in out[f"{N}_eps{eps}_SARSA"]]
        print(f"   distinct greedy paths -> Q-learning: {len(set(pq))}, SARSA: {len(set(ps))}, shared: {len(set(pq) & set(ps))}")
json.dump(out, open("results/qlearn_vs_sarsa_extra.json", "w"))
