"""Smart Dice RL - Streamlit GUI.

Put this file in the ROOT of the repo (next to smart_dice_env.py) and run:

    pip install streamlit
    streamlit run app.py

Tabs
  1. Play          - you choose the dice value (1-6) each turn; optional optimal-move hint
  2. Train & watch - train Q-Learning / SARSA in the browser, then scrub through the learned game
  3. Saved results - browse results/*.json (DQN, PPO, A2C, ...) and the project figures
"""
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
from smart_dice_env import (SmartDiceEnv, bfs_path, generate_board, rollout,  # noqa: E402
                            value_iteration)

ROOT = Path(__file__).parent
PRESETS = {30: (3, 3), 50: (5, 5), 100: (8, 8)}          # board size -> (snakes, ladders) used in the report
EVENT_ICON = {"normal": "·", "ladder": "🪜 ladder", "snake": "🐍 snake", "goal": "🏁 goal",
              "invalid": "⛔ too far"}

st.set_page_config(page_title="Smart Dice RL", page_icon="🎲", layout="wide")


# --------------------------------------------------------------------------- #
# Cached helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_board(n, n_snakes, n_ladders, seed):
    return generate_board(n, n_snakes, n_ladders, seed)


@st.cache_data(show_spinner=False)
def get_reference(n, n_snakes, n_ladders, seed):
    """Exact optimum for this board: BFS shortest path and value-iteration policy/return."""
    b = get_board(n, n_snakes, n_ladders, seed)
    seq, bfs_ret = bfs_path(b)
    V, pi = value_iteration(b)
    return dict(bfs_moves=len(seq), bfs_return=float(bfs_ret), opt_return=float(V[1]), pi=pi.tolist())


@st.cache_data(show_spinner=False)
def train_tabular(algo, n, n_snakes, n_ladders, seed, episodes, alpha):
    from rl_algos import run_tabular                      # imported lazily (needs torch + SB3 installed)
    kw = dict(board_size=n, n_snakes=n_snakes, n_ladders=n_ladders, board_seed=seed)
    return run_tabular(algo, kw, episodes, seed=0, alpha=alpha, eval_every=max(1, episodes // 100))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def xy(sq):
    """Boustrophedon layout, 10 columns, square 1 at the bottom-left."""
    row, col = divmod(sq - 1, 10)
    if row % 2 == 1:
        col = 9 - col
    return col + 0.5, row + 0.5


def draw_board(board, token=None, path=None, path_colour="tab:blue", title=None):
    n = board.n
    rows = int(np.ceil(n / 10))
    fig, ax = plt.subplots(figsize=(6.2, 0.62 * rows + 0.5))
    for s in range(1, n + 1):
        x, y = xy(s)
        face = "#fff3b0" if s == n else ("#f1f1f1" if s % 2 else "white")
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc=face, ec="#cccccc"))
        ax.text(x - .44, y + .30, str(s), fontsize=6.5, color="#777777")
    for a, t in board.ladders.items():
        ax.annotate("", xy=xy(t), xytext=xy(a), arrowprops=dict(arrowstyle="->", color="green", lw=2.2))
    for h, t in board.snakes.items():
        ax.annotate("", xy=xy(t), xytext=xy(h),
                    arrowprops=dict(arrowstyle="->", color="red", lw=2.2, ls="--"))
    if path and len(path) > 1:
        pts = np.array([xy(s) for s in path])
        ax.plot(pts[:, 0] + .12, pts[:, 1] - .12, "-o", color=path_colour, ms=3.5, lw=1.2, alpha=.85)
    if token is not None:
        x, y = xy(token)
        ax.plot([x], [y], "o", ms=17, color="tab:blue", mec="black", mew=1.5, zorder=5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Sidebar: board settings (shared by all tabs)
# --------------------------------------------------------------------------- #
st.sidebar.title("🎲 Smart Dice")
st.sidebar.caption("You (or an agent) **choose** the dice value each turn. Reach the last square by exact landing.")
n = st.sidebar.selectbox("Board size", [30, 50, 100], index=1)
d_s, d_l = PRESETS[n]
n_snakes = st.sidebar.slider("Snakes", 1, 12, d_s)
n_ladders = st.sidebar.slider("Ladders", 1, 12, d_l)
seed = st.sidebar.number_input("Board seed", 0, 9999, 0, step=1)
st.sidebar.markdown("**Rewards:** goal +100 · ladder +20 · normal −1 · snake −20 · too far −10")

try:
    board = get_board(n, n_snakes, n_ladders, int(seed))
except RuntimeError:
    st.error("Could not generate a valid board with these settings. Try fewer snakes/ladders or another seed.")
    st.stop()
ref = get_reference(n, n_snakes, n_ladders, int(seed))
cfg = (n, n_snakes, n_ladders, int(seed))

st.title("Smart Dice Board Game – Reinforcement Learning")
tab_play, tab_agent, tab_saved = st.tabs(["🎮 Play", "🤖 Train & watch an agent", "📊 Saved results"])


# --------------------------------------------------------------------------- #
# Tab 1 - human play
# --------------------------------------------------------------------------- #
def new_game():
    env = SmartDiceEnv(board=board)
    env.reset()
    st.session_state.update(cfg=cfg, env=env, trace=[1], log=[], total=0.0, done=None)


def roll(d):
    s = st.session_state
    if s.done:
        return
    _, r, term, trunc, info = s.env.step(d - 1)
    s.total += r
    s.trace.append(info["position"])
    s.log.append({"Move": s.env.t, "Dice": d, "Square": info["position"],
                  "Event": EVENT_ICON[info["event"]], "Reward": r, "Total": s.total})
    if term:
        s.done = "win"
    elif trunc:
        s.done = "limit"


if st.session_state.get("cfg") != cfg:
    new_game()
S = st.session_state

with tab_play:
    col_b, col_c = st.columns([3, 2])
    with col_c:
        m1, m2, m3 = st.columns(3)
        m1.metric("Square", f"{S.trace[-1]} / {n}")
        m2.metric("Moves", S.env.t)
        m3.metric("Return", f"{S.total:.0f}")
        st.caption(f"Best possible: {ref['bfs_moves']} moves (BFS) · return {ref['opt_return']:.0f} (optimal)")

        if S.done == "win":
            st.success(f"🏁 You reached square {n} in {S.env.t} moves with return {S.total:.0f}.")
        elif S.done == "limit":
            st.warning(f"Move limit ({S.env.max_steps}) reached without finishing.")
        else:
            st.write("**Choose your dice value:**")
            cols = st.columns(6)
            for d, c in zip(range(1, 7), cols):
                c.button(f"{d}", key=f"dice{d}", on_click=roll, args=(d,), use_container_width=True)

        hint = st.checkbox("💡 Show the reward-optimal dice value")
        if hint and not S.done:
            st.info(f"Best roll from square {S.trace[-1]}: **{ref['pi'][S.trace[-1]]}**")
        st.button("🔄 New game", on_click=new_game)
        if S.log:
            st.dataframe(pd.DataFrame(S.log).iloc[::-1], hide_index=True, height=260)
    with col_b:
        show(draw_board(board, token=S.trace[-1], path=S.trace,
                        title="Green = ladder · red dashed = snake · blue dots = your path"))


# --------------------------------------------------------------------------- #
# Tab 2 - train a tabular agent and replay it
# --------------------------------------------------------------------------- #
with tab_agent:
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1])
    algo = c1.selectbox("Algorithm", ["QLearning", "SARSA"])
    episodes = c2.slider("Training episodes", 100, 5000, 1000, step=100)
    alpha = c3.slider("Learning rate α", 0.05, 0.5, 0.2, step=0.05)
    c4.write("")
    train_clicked = c4.button("▶ Train", type="primary", use_container_width=True)

    if train_clicked:
        try:
            with st.spinner("Training…"):
                res = train_tabular(algo, *cfg, episodes, alpha)
            S.agent = dict(cfg=cfg, algo=algo, episodes=episodes, res=res)
        except ImportError as e:
            st.error(f"Could not import rl_algos ({e}). Run `pip install -r requirements.txt` first.")

    agent = S.get("agent")
    if not agent or agent["cfg"] != cfg:
        st.info("Pick settings and press **Train**. The trained greedy policy then plays one game that you can scrub through.")
    else:
        Q = np.array(agent["res"]["Q"])
        out = rollout(SmartDiceEnv(board=board), lambda o: int(np.argmax(Q[o])), record=True)
        trace = out["trace"]
        a, b_ = st.columns([3, 2])
        with b_:
            k1, k2 = st.columns(2)
            k1.metric("Agent moves", out["moves"], delta=f"{out['moves'] - ref['bfs_moves']:+d} vs BFS",
                      delta_color="inverse")
            k2.metric("Agent return", f"{out['reward']:.0f}", delta=f"{out['reward'] - ref['opt_return']:+.0f} vs optimal")
            if not out["success"]:
                st.warning("The greedy policy did not reach the goal – train for more episodes.")
            step = st.slider("Move shown", 0, len(trace) - 1, len(trace) - 1)
            if step > 0:
                ev = board.step(trace[step - 1], int(np.argmax(Q[trace[step - 1] - 1])) + 1)[3]
                st.write(f"Move {step}: square {trace[step - 1]} → **{trace[step]}** "
                         f"(rolled {int(np.argmax(Q[trace[step - 1] - 1])) + 1}, {EVENT_ICON[ev]})")
            ev = agent["res"]["evals"]
            fig, ax = plt.subplots(figsize=(5, 2.8))
            ax.plot([e["episodes"] for e in ev], [e["reward"] for e in ev], label=agent["algo"])
            ax.axhline(ref["opt_return"], color="k", ls=":", label="optimal return")
            ax.set_xlabel("training episodes")
            ax.set_ylabel("greedy return from square 1")
            ax.legend()
            ax.set_title("Learning progress", fontsize=10)
            fig.tight_layout()
            show(fig)
        with a:
            show(draw_board(board, token=trace[step], path=trace[: step + 1], path_colour="tab:green",
                            title=f"{agent['algo']} after {agent['episodes']} episodes"))


# --------------------------------------------------------------------------- #
# Tab 3 - saved results from results/*.json
# --------------------------------------------------------------------------- #
with tab_saved:
    summary = ROOT / "results_summary.csv"
    if summary.exists():
        st.subheader("Summary table")
        st.dataframe(pd.read_csv(summary), hide_index=True)

    files = sorted((ROOT / "results").glob("[0-9]*_*_s*.json"))
    if files:
        st.subheader("Greedy path of a saved run")
        meta = [f.stem.split("_") for f in files]                       # ['50', 'DQN', 's0']
        r1, r2, r3 = st.columns(3)
        sn = r1.selectbox("Board", sorted({int(m[0]) for m in meta}), key="saved_n")
        algs = sorted({m[1] for m in meta if int(m[0]) == sn})
        sa = r2.selectbox("Algorithm", algs, key="saved_algo")
        seeds = sorted({m[2] for m in meta if int(m[0]) == sn and m[1] == sa})
        ss = r3.selectbox("Seed", seeds, key="saved_seed")
        run = json.load(open(ROOT / "results" / f"{sn}_{sa}_{ss}.json"))
        sb = get_board(sn, *PRESETS[sn], 0)                              # run_all.py used board_seed=0
        sref = get_reference(sn, *PRESETS[sn], 0)
        left, right = st.columns([3, 2])
        with left:
            tr = run["final_greedy"]["trace"]
            show(draw_board(sb, token=tr[-1], path=tr, path_colour="tab:purple",
                            title=f"{sa} ({ss}) – final greedy policy from square 1"))
        with right:
            fg = run["final_greedy"]
            k1, k2 = st.columns(2)
            k1.metric("Greedy moves", fg["moves"], delta=f"{fg['moves'] - sref['bfs_moves']:+d} vs BFS",
                      delta_color="inverse")
            k2.metric("Greedy return", f"{fg['reward']:.0f}", delta=f"{fg['reward'] - sref['opt_return']:+.0f} vs optimal")
            st.write(f"Success from every start square: **{run['all_starts']['success_rate']:.0%}**")
            st.write(f"Training: {run['total_episodes']} episodes, {run['total_steps']} env steps, {run['wall_s']:.1f}s")
            ev = run["evals"]
            fig, ax = plt.subplots(figsize=(5, 2.8))
            ax.plot([e["t"] for e in ev], [e["reward"] for e in ev])
            ax.axhline(sref["opt_return"], color="k", ls=":", label="optimal return")
            ax.set_xlabel("env steps")
            ax.set_ylabel("greedy return")
            ax.legend()
            fig.tight_layout()
            show(fig)

    figs = sorted((ROOT / "figures").glob("*.png"))
    if figs:
        with st.expander("Project figures"):
            for f in figs:
                st.image(str(f), caption=f.name)
