"""Training / evaluation code for all agents on the Smart Dice board game."""
from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from smart_dice_env import SmartDiceEnv, evaluate_all_starts, rollout

torch.set_num_threads(1)
REWARD_SCALE = 0.1          # DRL nets see rewards/10 (raw +100 would dominate the loss)


# --------------------------------------------------------------------------- #
# Wrappers / callbacks
# --------------------------------------------------------------------------- #
class EpisodeLogger(gym.Wrapper):
    """Logs RAW (unscaled) return, length and success of every training episode."""

    def __init__(self, env):
        super().__init__(env)
        self.rets, self.lens, self.succ, self.t_end = [], [], [], []
        self._r = self._l = 0
        self.total_steps = 0

    def reset(self, **kw):
        self._r, self._l = 0.0, 0
        return self.env.reset(**kw)

    def step(self, a):
        o, r, te, tr, info = self.env.step(a)
        self._r += r
        self._l += 1
        self.total_steps += 1
        if te or tr:
            self.rets.append(self._r)
            self.lens.append(self._l)
            self.succ.append(int(te))
            self.t_end.append(self.total_steps)
        return o, r, te, tr, info


class ScaleReward(gym.RewardWrapper):
    def reward(self, r):
        return r * REWARD_SCALE


class GreedyEvalCallback(BaseCallback):
    """Every `freq` env steps, play ONE greedy game from square 1 (environment and
    greedy policy are deterministic, so one game is exact) and log it."""

    def __init__(self, eval_env, logger_env, freq):
        super().__init__()
        self.eval_env, self.lg, self.freq = eval_env, logger_env, freq
        self.records = []

    def _act(self, obs):
        a, _ = self.model.predict(np.array(obs), deterministic=True)
        return int(a)

    def _on_step(self):
        if self.num_timesteps % self.freq == 0:
            r = rollout(self.eval_env, self._act)
            self.records.append(dict(t=self.num_timesteps, episodes=len(self.lg.rets), **r))
        return True


# --------------------------------------------------------------------------- #
# Deep RL with Stable-Baselines3
# --------------------------------------------------------------------------- #
SB3_CONFIG = {
    # value-based, off-policy: deep version of Q-learning
    "DQN": (DQN, dict(learning_rate=1e-3, buffer_size=50_000, learning_starts=500,
                      batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
                      target_update_interval=250, exploration_fraction=0.4,
                      exploration_final_eps=0.05)),
    # policy-gradient / actor-critic, on-policy, clipped surrogate objective
    "PPO": (PPO, dict(learning_rate=1e-3, n_steps=256, batch_size=64, n_epochs=10,
                      gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)),
    # synchronous advantage actor-critic, on-policy, no clipping / no replay
    "A2C": (A2C, dict(learning_rate=1e-3, n_steps=16, gamma=0.99, gae_lambda=1.0,
                      ent_coef=0.01, vf_coef=0.5)),
}


def run_sb3(algo: str, env_kwargs: dict, timesteps: int, seed: int, eval_freq: int = 500):
    cls, hp = SB3_CONFIG[algo]
    base = SmartDiceEnv(**env_kwargs)
    logger_env = EpisodeLogger(base)
    venv = DummyVecEnv([lambda: ScaleReward(logger_env)])
    eval_env = SmartDiceEnv(board=base.board, max_steps=base.max_steps)
    cb = GreedyEvalCallback(eval_env, logger_env, eval_freq)
    model = cls("MlpPolicy", venv, seed=seed, verbose=0, device="cpu",
                policy_kwargs=dict(net_arch=[64, 64]), **hp)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=cb)
    wall = time.time() - t0

    def act(obs):
        a, _ = model.predict(np.array(obs), deterministic=True)
        return int(a)

    return _package(algo, seed, base, eval_env, act, logger_env, cb.records, wall,
                    n_params=sum(p.numel() for p in model.policy.parameters()))


# --------------------------------------------------------------------------- #
# Tabular baselines (epsilon-greedy)
# --------------------------------------------------------------------------- #
def run_tabular(algo: str, env_kwargs: dict, episodes: int, seed: int,
                alpha=0.2, gamma=0.99, eps_start=1.0, eps_end=0.02, eps_decay_frac=0.5,
                eval_every: int = 10):
    """algo in {'QLearning','SARSA'}. Epsilon decays exponentially to eps_end over
    eps_decay_frac*episodes episodes, then stays constant."""
    rng = np.random.default_rng(seed)
    base = SmartDiceEnv(**env_kwargs)
    logger_env = EpisodeLogger(base)
    eval_env = SmartDiceEnv(board=base.board, max_steps=base.max_steps)
    Q = np.zeros((base.n, 6))
    decay = (eps_end / eps_start) ** (1.0 / max(1, int(eps_decay_frac * episodes)))

    def eps_greedy(s, eps):
        if rng.random() < eps:
            return int(rng.integers(6))
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))       # random tie-break

    def act(obs):
        return int(np.argmax(Q[obs]))

    records, eps = [], eps_start
    t0 = time.time()
    for ep in range(1, episodes + 1):
        s, _ = logger_env.reset(seed=int(rng.integers(1 << 30)))
        a = eps_greedy(s, eps)
        while True:
            s2, r, term, trunc, _ = logger_env.step(a)
            a2 = eps_greedy(s2, eps)
            if term:
                target = r                                             # terminal: no bootstrap
            elif algo == "QLearning":
                target = r + gamma * Q[s2].max()                       # off-policy: max over actions
            else:
                target = r + gamma * Q[s2, a2]                         # SARSA: action actually taken next
            Q[s, a] += alpha * (target - Q[s, a])                      # truncation still bootstraps
            s, a = s2, a2
            if term or trunc:
                break
        eps = max(eps_end, eps * decay)
        if ep % eval_every == 0:
            records.append(dict(t=logger_env.total_steps, episodes=ep, **rollout(eval_env, act)))
    wall = time.time() - t0
    return _package(algo, seed, base, eval_env, act, logger_env, records, wall, n_params=Q.size,
                    extra=dict(Q=Q.tolist()))


# --------------------------------------------------------------------------- #
def _package(algo, seed, base, eval_env, act, lg, records, wall, n_params, extra=None):
    final = rollout(eval_env, act, record=True)
    allst = evaluate_all_starts(eval_env, act)
    k = 100
    out = dict(
        algo=algo, seed=seed, n=base.n, wall_s=wall, n_params=int(n_params),
        train=dict(returns=lg.rets, lengths=lg.lens, success=lg.succ, t_end=lg.t_end),
        evals=records,
        final_greedy=final, all_starts=allst,
        last100=dict(success=float(np.mean(lg.succ[-k:])), moves=float(np.mean(lg.lens[-k:])),
                     reward=float(np.mean(lg.rets[-k:]))),
        total_steps=lg.total_steps, total_episodes=len(lg.rets),
    )
    if extra:
        out.update(extra)
    return out


def random_policy_stats(env_kwargs, games=1000, seed=0):
    env = SmartDiceEnv(**env_kwargs)
    rng = np.random.default_rng(seed)
    res = [rollout(env, lambda o: int(rng.integers(6))) for _ in range(games)]
    return dict(success=float(np.mean([r["success"] for r in res])),
                moves=float(np.mean([r["moves"] for r in res])),
                reward=float(np.mean([r["reward"] for r in res])))
