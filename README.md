# Smart Dice Board Game – Reinforcement Learning

**Author:** [Esraa Hasan Dwedar] · 

Reinforcement learning on a *Smart Dice* snakes-and-ladders game, where the agent **chooses** the dice value (1–6) each turn. The goal is to reach the last square by exact landing, with rewards of +100 goal, +20 ladder, −1 normal square, −20 snake and −10 invalid move.

I wrote a custom [Gymnasium](https://gymnasium.farama.org/) environment and compared **three deep RL algorithms** from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/): **DQN, PPO and A2C**. Tabular **Q-Learning and SARSA** serve as classical baselines, and BFS / value iteration provide the exact optimum for evaluation.

## Key results

Greedy policy from square 1 (mean over seeds), shown as moves / return. Optimum: 4 / 5 / 9 moves for BFS and returns of 118 / 156 / 134.

| Board | DQN | PPO | A2C | Q-Learning | SARSA |
|---|---|---|---|---|---|
| 30 squares | 4 / 118 | 4 / 118 | 4 / 118 | 4 / 118 | 4 / 118 |
| 50 squares | **8 / 156** | 6 / 144 | 7 / 150 | 5 / 138 | 5 / 138 |
| 100 squares | 9.3 / 133.7 | 12 / 124.7 | 9.3 / 133.7 | 9.2 / 133.8 | 10.6 / 132.4 |

- DQN was the most consistent and the only DRL agent to reach the optimal return on every board and seed.
- The reward-optimal policy is not always the shortest path (50-square board: 8 moves / 156 vs BFS 5 moves / 138).
- With the specified rewards, some boards contain positive-reward loops. On such a board DQN learned to farm the loop and never finish the game.

![Boards](figures/fig1_boards.png)
![DRL training curves](figures/fig2_drl_training_curves.png)
![Q-Learning vs SARSA](figures/fig3_qlearning_vs_sarsa.png)

The full write-up (why each algorithm was chosen, results tables, Q-Learning vs SARSA, reward hacking, limitations) is in **[REPORT.md](REPORT.md)**.

## Project layout

| File | Purpose |
|---|---|
| `smart_dice_env.py` | Gymnasium environment, board generator, BFS and value-iteration solvers |
| `rl_algos.py` | SB3 DQN/PPO/A2C and tabular Q-Learning/SARSA training and evaluation |
| `run_all.py` | Runs the full experiment grid, saving results to `results/` |
| `analyze.py` | Builds `results_summary.csv` and the figures in `figures/` |
| `reward_hack_demo.py` | Reward-loop experiment |
| `qlearn_vs_sarsa_extra.py` | Q-Learning vs SARSA with fixed ε |
| `results/` | Saved raw results of every run |

## How to run

```bash
pip install -r requirements.txt

# Rebuild tables and figures from the saved results (seconds)
python analyze.py

# Re-train everything (about 25 min on one CPU; finished runs are skipped)
python run_all.py
python analyze.py

# Optional extra experiments
python reward_hack_demo.py
python qlearn_vs_sarsa_extra.py
```

To start from scratch, delete the `results/` folder first and re-create it (`mkdir results`). Use your own environment directly:

```python
from smart_dice_env import SmartDiceEnv
env = SmartDiceEnv(board_size=50, n_snakes=5, n_ladders=5, board_seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Limitations

One board layout per size, 3 seeds for DRL and 5 for tabular agents, and no per-algorithm hyperparameter tuning. The random-dice, dynamic-board and multi-player extensions were not implemented. See the report for details.

## License

MIT (see `LICENSE`).
