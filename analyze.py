"""Aggregate results -> summary tables + figures."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
REF = {int(k): v for k, v in json.load(open("results/reference.json")).items()}
BOARDS = [30, 50, 100]
DRL = ["DQN", "PPO", "A2C"]
TAB = ["QLearning", "SARSA"]
ALL = DRL + TAB
COL = {"DQN": "#1f77b4", "PPO": "#d62728", "A2C": "#2ca02c", "QLearning": "#ff7f0e", "SARSA": "#9467bd"}
LABEL = {"QLearning": "Q-Learning"}

def load():
    runs = {}
    for f in sorted(glob.glob("results/[0-9]*_s[0-9].json")):
        r = json.load(open(f))
        budget = 2 * REF[r["n"]]["bfs_moves"]
        r["train"]["eff_success"] = [int(su and ln <= budget) for su, ln in zip(r["train"]["success"], r["train"]["lengths"])]
        r["last100"]["eff_success"] = float(np.mean(r["train"]["eff_success"][-100:]))
        runs.setdefault((r["n"], r["algo"]), []).append(r)
    return runs

def smooth(x, w):
    x = np.asarray(x, float)
    if len(x) < w:
        return x
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty(len(x))
    out[w - 1:] = (c[w:] - c[:-w]) / w
    for i in range(w - 1):
        out[i] = c[i + 1] / (i + 1)
    return out

def convergence(run, n, tol=0.95, consec=3):
    """First checkpoint i s.t. checkpoints i..i+consec-1 ALL reach the goal with a greedy
    return >= tol * optimal return (value-iteration optimum). Returns (episodes, env_steps)."""
    opt = REF[n]["optimal_return"]
    ev = run["evals"]
    ok = [e["success"] and e["reward"] >= tol * opt for e in ev]
    for i in range(len(ev) - consec + 1):
        if all(ok[i:i + consec]):
            return ev[i]["episodes"], ev[i]["t"]
    return np.nan, np.nan

def convergence_fast(run, n, factor=1.25, consec=3):
    """Shortest-path-quality criterion: greedy policy reaches the goal in <= factor x BFS-minimum
    moves for `consec` consecutive checkpoints. Returns (episodes, env_steps)."""
    lim = factor * REF[n]["bfs_moves"]
    ev = run["evals"]
    ok = [e["success"] and e["moves"] <= lim for e in ev]
    for i in range(len(ev) - consec + 1):
        if all(ok[i:i + consec]):
            return ev[i]["episodes"], ev[i]["t"]
    return np.nan, np.nan

def curve(runs, key, w, grid_n=200, xkey="episodes"):
    """Mean/std over seeds of a smoothed per-episode metric on a common episode grid."""
    series = [smooth(r["train"][key], w) for r in runs]
    m = min(len(s) for s in series)
    idx = np.unique(np.linspace(0, m - 1, grid_n).astype(int))
    arr = np.array([s[idx] for s in series])
    return idx + 1, arr.mean(0), arr.std(0)

# --------------------------------------------------------------------------- #
def random_eff(n):
    from smart_dice_env import SmartDiceEnv, rollout
    cfg = {30: (3, 3), 50: (5, 5), 100: (8, 8)}[n]
    env = SmartDiceEnv(board_size=n, n_snakes=cfg[0], n_ladders=cfg[1], board_seed=0)
    rng = np.random.default_rng(1)
    res = [rollout(env, lambda o: int(rng.integers(6))) for _ in range(2000)]
    return 100 * np.mean([r["success"] and r["moves"] <= 2 * REF[n]["bfs_moves"] for r in res])

def tables(runs):
    rows = []
    for n in BOARDS:
        ref = REF[n]
        rows.append(dict(Board=n, Algorithm="Random policy", **{"Train last-100 success within 2xBFS %": random_eff(n),
            "Greedy moves": ref["random"]["moves"], "Greedy reward": ref["random"]["reward"],
            "Success % (greedy, from sq.1)": 100 * ref["random"]["success"]}))
        rows.append(dict(Board=n, Algorithm="BFS (min moves)", **{
            "Greedy moves": ref["bfs_moves"], "Greedy reward": ref["bfs_path_return"],
            "Success % (greedy, from sq.1)": 100.0}))
        rows.append(dict(Board=n, Algorithm="Value iteration (max return)", **{
            "Greedy reward": ref["optimal_return"], "Success % (greedy, from sq.1)": 100.0}))
        for a in ALL:
            rs = runs.get((n, a), [])
            if not rs:
                continue
            conv = np.array([convergence(r, n) for r in rs], float)
            ncv = int(np.isfinite(conv[:, 0]).sum())
            cf = np.array([convergence_fast(r, n) for r in rs], float)
            ncf = int(np.isfinite(cf[:, 0]).sum())
            rows.append({
                "Board": n, "Algorithm": LABEL.get(a, a), "Seeds": len(rs),
                "Greedy moves": np.mean([r["final_greedy"]["moves"] for r in rs]),
                "Greedy reward": np.mean([r["final_greedy"]["reward"] for r in rs]),
                "Success % (greedy, from sq.1)": 100 * np.mean([r["final_greedy"]["success"] for r in rs]),
                "Success % (greedy, all start squares)": 100 * np.mean([r["all_starts"]["success_rate"] for r in rs]),
                "Train last-100 moves": np.mean([r["last100"]["moves"] for r in rs]),
                "Train last-100 reward": np.mean([r["last100"]["reward"] for r in rs]),
                "Train last-100 success %": 100 * np.mean([r["last100"]["success"] for r in rs]),
                "Train last-100 success within 2xBFS %": 100 * np.mean([r["last100"]["eff_success"] for r in rs]),
                "Converged seeds": f"{ncv}/{len(rs)}",
                "Conv. episodes (median)": np.nanmedian(conv[:, 0]) if ncv else np.nan,
                "Conv. env steps (median)": np.nanmedian(conv[:, 1]) if ncv else np.nan,
                "Fast-conv. seeds": f"{ncf}/{len(rs)}",
                "Fast-conv. episodes (median)": np.nanmedian(cf[:, 0]) if ncf else np.nan,
                "Fast-conv. env steps (median)": np.nanmedian(cf[:, 1]) if ncf else np.nan,
                "Train episodes (total)": np.mean([r["total_episodes"] for r in rs]),
                "Env steps (total)": np.mean([r["total_steps"] for r in rs]),
                "Wall time s": np.mean([r["wall_s"] for r in rs]),
            })
    df = pd.DataFrame(rows)
    df.to_csv("results_summary.csv", index=False)
    return df

# --------------------------------------------------------------------------- #
def draw_board(ax, n, ref, title):
    cols = 10 if n >= 50 else 6
    rows_ = int(np.ceil(n / cols))
    def xy(s):
        r, c = divmod(s - 1, cols)
        if r % 2 == 1:
            c = cols - 1 - c
        return c + 0.5, r + 0.5
    for s in range(1, n + 1):
        x, y = xy(s)
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#f4f1e8" if (s % 2) else "#e8e4d6", ec="#bbb", lw=.5))
        ax.text(x - .44, y + .38, str(s), fontsize=5 if n > 50 else 6, va="top", color="#555")
    for b, t in ref["ladders"].items():
        (x0, y0), (x1, y1) = xy(int(b)), xy(t)
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#2e9e4f", lw=2, alpha=.85))
    for h, t in ref["snakes"].items():
        (x0, y0), (x1, y1) = xy(int(h)), xy(t)
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#d9453d", lw=2, alpha=.85,
                                                           connectionstyle="arc3,rad=0.25"))
    ax.set_xlim(0, cols); ax.set_ylim(0, rows_); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=10)

def fig_boards():
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, n, (s, l) in zip(axs, BOARDS, [(3, 3), (5, 5), (8, 8)]):
        draw_board(ax, n, REF[n], f"{n} squares: {s} snakes (red) / {l} ladders (green)\n"
                                  f"BFS optimum = {int(REF[n]['bfs_moves'])} moves")
    fig.tight_layout(); fig.savefig("figures/fig1_boards.png", dpi=150); plt.close(fig)

def fig_training(runs, algos, fname, title, w=None):
    """Rows = metric (reward / moves / success), columns = board; x = training episodes."""
    metrics = [("returns", "Total reward per episode", "reward"), ("lengths", "Moves per episode", "moves"),
               ("eff_success", "Success rate (goal within 2x BFS moves)", "success")]
    fig, axs = plt.subplots(3, 3, figsize=(15, 10))
    for j, n in enumerate(BOARDS):
        for i, (key, yl, tag) in enumerate(metrics):
            ax = axs[i, j]
            for a in algos:
                rs = runs.get((n, a))
                if not rs:
                    continue
                ww = w or max(10, int(min(r["total_episodes"] for r in rs) / 40))
                x, m, s = curve(rs, key, ww)
                ax.plot(x, m, color=COL[a], label=LABEL.get(a, a), lw=1.6)
                ax.fill_between(x, m - s, m + s, color=COL[a], alpha=.15)
            if tag == "reward":
                ax.axhline(REF[n]["optimal_return"], color="k", ls="--", lw=1, label="optimal return")
            if tag == "moves":
                ax.axhline(REF[n]["bfs_moves"], color="k", ls="--", lw=1, label="BFS minimum")
            if tag == "success":
                ax.set_ylim(-0.02, 1.02)
            ax.set_xscale("log"); ax.grid(alpha=.3)
            if i == 0: ax.set_title(f"{n}-square board", fontsize=12)
            if i == 2: ax.set_xlabel("training episodes (log scale)")
            if j == 0: ax.set_ylabel(yl)
            if i == 0 and j == 0: ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=13); fig.tight_layout(); fig.savefig(fname, dpi=140); plt.close(fig)

def fig_sample_eff(runs):
    """Greedy-policy return vs environment steps (fair across algorithms)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, n in zip(axs, BOARDS):
        for a in ALL:
            rs = runs.get((n, a))
            if not rs: continue
            grid = np.unique(np.geomspace(100, max(r["total_steps"] for r in rs), 120).astype(int))
            ys = []
            for r in rs:
                t = np.array([e["t"] for e in r["evals"]]); v = np.array([e["reward"] for e in r["evals"]])
                ys.append(np.interp(grid, t, v, left=v[0]))
            ys = np.array(ys)
            ax.plot(grid, ys.mean(0), color=COL[a], label=LABEL.get(a, a), lw=1.6)
            ax.fill_between(grid, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=COL[a], alpha=.12)
        ax.axhline(REF[n]["optimal_return"], color="k", ls="--", lw=1)
        ax.set_xscale("log"); ax.grid(alpha=.3); ax.set_title(f"{n}-square board")
        ax.set_xlabel("environment steps (log scale)")
        ax.set_ylim(top=REF[n]["optimal_return"] * 1.15)
    axs[0].set_ylabel("greedy-policy return from square 1"); axs[0].legend(fontsize=8)
    fig.suptitle("Sample efficiency: return of the greedy policy during training", fontsize=13)
    fig.tight_layout(); fig.savefig("figures/fig4_sample_efficiency.png", dpi=140); plt.close(fig)

def fig_final_bars(df):
    d = df[df.Algorithm.isin([LABEL.get(a, a) for a in DRL])]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (col, yl) in zip(axs, [("Conv. env steps (median)", "env steps to converge (median)"),
                                    ("Success % (greedy, all start squares)", "success % from every square"),
                                    ("Wall time s", "wall-clock seconds per run")]):
        w = 0.25
        for k, a in enumerate(DRL):
            vals = [d[(d.Board == n) & (d.Algorithm == a)][col].values[0] for n in BOARDS]
            ax.bar(np.arange(3) + (k - 1) * w, vals, w, color=COL[a], label=a)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{n} sq." for n in BOARDS]); ax.set_ylabel(yl); ax.grid(alpha=.3, axis="y")
    axs[0].legend(); fig.tight_layout(); fig.savefig("figures/fig5_drl_bars.png", dpi=140); plt.close(fig)

def main():
    runs = load()
    df = tables(runs)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(2).to_string(index=False))
    fig_boards()
    fig_training(runs, DRL, "figures/fig2_drl_training_curves.png",
                 "Three DRL algorithms (Stable-Baselines3): training performance vs. episodes (mean ± std, 3 seeds)")
    fig_training(runs, TAB, "figures/fig3_qlearning_vs_sarsa.png",
                 "Q-Learning vs SARSA (tabular, epsilon-greedy): training performance vs. episodes (mean ± std, 5 seeds)")
    fig_sample_eff(runs)
    fig_final_bars(df)

if __name__ == "__main__":
    main()
