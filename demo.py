"""Project demonstration (spec section 8): board -> random policy -> learning -> learned policy,
plus Q-Learning vs SARSA.   Run: python demo.py [board_size]   (default 50; ~10 s)
Writes figures/fig6_demo.png and prints a text log (also see demo_log.txt if you redirect it)."""
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
from rl_algos import run_tabular
from smart_dice_env import SmartDiceEnv, bfs_moves_to_goal, bfs_path, rollout, value_iteration

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
CFG = {30: (3, 3, 600), 50: (5, 5, 2000), 100: (8, 8, 4000)}
SN, LA, EPISODES = CFG.get(N, (max(1, N // 10), max(1, N // 10), 2000))
kw = dict(board_size=N, n_snakes=SN, n_ladders=LA, board_seed=0)
env = SmartDiceEnv(**kw)
b = env.board
dist = bfs_moves_to_goal(b)
V, _ = value_iteration(b)


def xy(sq):                                   # boustrophedon layout, square 1 bottom-left
    row, col = divmod(sq - 1, 10)
    if row % 2 == 1:
        col = 9 - col
    return col + 0.5, row + 0.5


def draw_board(ax, title, path=None, colour="tab:blue"):
    rows = int(np.ceil(N / 10))
    for s in range(1, N + 1):
        x, y = xy(s)
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#f4f4f4" if s % 2 else "white", ec="#cccccc"))
        ax.text(x - .42, y + .32, str(s), fontsize=6, color="#777777")
    for a, t in b.ladders.items():
        ax.annotate("", xy=xy(t), xytext=xy(a), arrowprops=dict(arrowstyle="->", color="green", lw=2))
    for h, t in b.snakes.items():
        ax.annotate("", xy=xy(t), xytext=xy(h), arrowprops=dict(arrowstyle="->", color="red", lw=2, ls="--"))
    if path:
        pts = np.array([xy(s) for s in path])
        ax.plot(pts[:, 0] + .12, pts[:, 1] - .12, "-o", color=colour, ms=4, lw=1.2, alpha=.9)
    ax.set_xlim(0, 10); ax.set_ylim(0, rows); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)


def board_text():
    return (f"Board: {N} squares | ladders (base->top): {b.ladders} | snakes (head->tail): {b.snakes}\n"
            f"BFS minimum rolls = {int(dist[1])}   |   best possible return (value iteration) = {V[1]:.0f}")


print("=" * 78, f"\n1. BOARD\n{board_text()}")

# ---- 2. before training: random policy -------------------------------------------------------------
rng = np.random.default_rng(0)
games = [rollout(env, lambda o: int(rng.integers(6)), record=True) for _ in range(500)]
rand_path = games[0]["trace"]
print("=" * 78, "\n2. BEFORE TRAINING (uniform random dice choice, 500 games)")
print(f"   mean moves {np.mean([g['moves'] for g in games]):.1f} | mean return {np.mean([g['reward'] for g in games]):.1f}")
print(f"   example game: {rand_path}")

# ---- 3. learning -----------------------------------------------------------------------------------
print("=" * 78, f"\n3. LEARNING ({EPISODES} episodes, epsilon-greedy, epsilon 1.0 -> 0.05)")
runs = {a: run_tabular(a, kw, EPISODES, seed=0, alpha=0.1, eps_end=0.05, eval_every=5)
        for a in ("QLearning", "SARSA")}
ev = runs["QLearning"]["evals"]
for ep in [5, 20, 50, 100, 250, 500, EPISODES]:
    e = min((x for x in ev if x["episodes"] >= ep), key=lambda x: x["episodes"])
    print(f"   after {e['episodes']:5d} episodes: greedy policy reaches goal={e['success']} in {e['moves']:3d} moves, return {e['reward']:.0f}")

# ---- 4. after training -----------------------------------------------------------------------------
Q = np.array(runs["QLearning"]["Q"])
act = lambda o: int(np.argmax(Q[o]))
learned = rollout(env, act, record=True)
bfs_seq, bfs_ret = bfs_path(b)
print("=" * 78, "\n4. AFTER TRAINING (greedy learned policy; no BFS used for learning)")
print(f"   path {learned['trace']}  moves={learned['moves']}  return={learned['reward']:.0f}")
print(f"   BFS shortest path: {int(dist[1])} moves, return {bfs_ret:.0f};   best possible return {V[1]:.0f}")
if learned["reward"] > bfs_ret:
    print("   note: the learned policy beats the BFS path on RETURN because the spec's rewards (+20 ladders) "
          "make the shortest path not the reward-optimal one.")

# ---- 5. Q-Learning vs SARSA ------------------------------------------------------------------------
print("=" * 78, "\n5. Q-LEARNING vs SARSA (same seed/hyper-parameters)")
for a, r in runs.items():
    g = r["final_greedy"]
    print(f"   {a:9s}: greedy moves {g['moves']}, return {g['reward']:.0f} | last-100 training moves {r['last100']['moves']:.1f}")

fig = plt.figure(figsize=(14, 7))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1])
draw_board(fig.add_subplot(gs[0, 0]), "Board (green = ladder, red dashed = snake)")
draw_board(fig.add_subplot(gs[0, 1]), f"Before training: random policy ({games[0]['moves']} moves)", rand_path, "tab:red")
draw_board(fig.add_subplot(gs[0, 2]), f"After training: learned policy ({learned['moves']} moves)", learned["trace"], "tab:green")
ax = fig.add_subplot(gs[1, :2])
for a, r in runs.items():
    e = r["evals"]
    ax.plot([x["episodes"] for x in e], [x["reward"] for x in e], label=a, alpha=.8)
ax.axhline(V[1], color="k", ls=":", label="optimal return"); ax.set_xscale("log")
ax.set_xlabel("training episodes"); ax.set_ylabel("greedy return from square 1"); ax.legend(); ax.set_title("Learning progress")
ax = fig.add_subplot(gs[1, 2])
ax.hist([g["moves"] for g in games], bins=25, color="tab:red", alpha=.6, label="random policy")
ax.axvline(learned["moves"], color="tab:green", lw=2, label="learned policy"); ax.axvline(dist[1], color="k", ls=":", label="BFS")
ax.set_xlabel("moves per game"); ax.legend(); ax.set_title("Moves: random vs learned")
plt.tight_layout(); plt.savefig("figures/fig6_demo.png", dpi=130)
print("\nsaved figures/fig6_demo.png")
