# Smart Dice Board Game – Reinforcement Learning Report

**Environment:** custom Gymnasium env (`smart_dice_env.py`). A search for a maintained Gymnasium implementation of this game found none (Gymnasium's built-ins and packs such as `envpack` cover other games), so the env follows the project spec exactly.
**Agents:** three Stable-Baselines3 deep RL algorithms (DQN, PPO, A2C; 3 seeds each) plus tabular Q-Learning and SARSA (5 seeds each) as the spec's classical baselines. BFS and value iteration are used **only for evaluation**.

## 1. Formulation
- State: current square (Discrete(N)). Action: dice value 1–6 (Discrete(6)). Deterministic transitions: target = pos + dice; ladder/snake applied immediately.
- Rewards (spec): goal +100, ladder +20, normal −1, snake −20, invalid −10.
- **Invalid-move rule:** a move beyond square N is penalised (−10), the agent stays put, and the move counts toward the episode limit. The goal needs an exact landing.
- Episode limit: 3N moves (truncation). Boards: seeded random generation, endpoints all distinct (no chained transitions), reproducible with seed 0. See `figures/fig1_boards.png`.
- Reward scaling: DRL networks see reward × 0.1; all reported numbers are raw.
- **Board validity filter:** the specified reward allows *positive-reward loops* (e.g. +20 ladder, +20 ladder, −20 snake, repeat). The generator rejects boards containing one so that "maximise return" and "reach the goal" agree (see §6).

## 2. Why these three DRL algorithms
| Algorithm | Family | Idea | Why chosen |
|---|---|---|---|
| **DQN** | value-based, off-policy | A neural net approximates Q(s,a); ε-greedy acting; replay buffer + target network stabilise learning. | Deep counterpart of tabular Q-learning (spec Challenge 5); reuses data efficiently. |
| **PPO** | policy gradient, on-policy | Learns the policy directly; the clipped surrogate objective limits each update. | Robust, standard default for policy-gradient methods. |
| **A2C** | actor-critic, on-policy | A critic's value estimate reduces the variance of the policy gradient; no replay, no clipping. | Simple on-policy contrast to PPO and DQN. |

Settings: MlpPolicy, 2×64 hidden units, γ=0.99, one-hot square input, budgets of 15k / 40k / 120k environment steps for the 30 / 50 / 100 boards. Hyperparameters were lightly hand-set, not tuned per algorithm (`rl_algos.py`).

## 3. Results (greedy policy from square 1; mean over seeds)
Reference: BFS minimum moves = 4 / 5 / 9; optimal return (value iteration) = 118 / 156 / 134; random policy = 12.6 / 24.1 / 52.8 moves, return 52 / 28 / −90.

| Board | Agent | Moves | Return | Success from **every** start square | Train last-100 success (goal ≤ 2×BFS moves) | Converged to ≥95% optimal return (seeds, median episodes / env steps) | Reached ≤1.25×BFS moves (seeds, median episodes) |
|---|---|---|---|---|---|---|---|
| 30 | DQN | 4 | 118 | 100% | 100% | 3/3, 130 / 1,500 | 3/3, 137 |
| 30 | PPO | 4 | 118 | 94.3% | 100% | 3/3, 44 / 500 | 3/3, 106 |
| 30 | A2C | 4 | 118 | 100% | 100% | 3/3, 46 / 500 | 3/3, 51 |
| 30 | Q-Learning | 4 | 118 | 100% | 100% | 5/5, 10 / 120 | 5/5, 20 |
| 30 | SARSA | 4 | 118 | 100% | 100% | 5/5, 10 / 138 | 5/5, 40 |
| 50 | DQN | 8 | **156** | 100% | 97% | 3/3, 442 / 9,000 | 0/3 (8 moves > 1.25×5) |
| 50 | PPO | 6 | 144 | 89.1% | 100% | 1/3, 871 / 7,000 | 3/3, 135 |
| 50 | A2C | 7 | 150 | 100% | 100% | 2/3, 1,359 / 11,500 | 2/3, 365 |
| 50 | Q-Learning | 5 | 138 | 100% | 100% | 0/5 | 5/5, 20 |
| 50 | SARSA | 5 | 138 | 100% | 100% | 0/5 | 5/5, 30 |
| 100 | DQN | 9.3 | 133.7 | 100% | 100% | 3/3, 44 / 2,000 | 3/3, 67 |
| 100 | PPO | 12.0 | 124.7 | 98.7% | 90% | 3/3, 105 / 3,000 | 3/3, 322 |
| 100 | A2C | 9.3 | 133.7 | 91.9% | 100% | 3/3, 75 / 3,000 | 3/3, 1,036 |
| 100 | Q-Learning | 9.2 | 133.8 | 100% | 100% | 5/5, 40 / 1,746 | 5/5, 60 |
| 100 | SARSA | 10.6 | 132.4 | 100% | 99.8% | 5/5, 90 / 4,448 | 5/5, 370 |

Convergence criterion: the greedy policy (one exact rollout every 500–1000 steps for DRL, every 10 episodes for tabular) reaches the goal with return ≥ 95% of the value-iteration optimum for 3 consecutive checkpoints. The second criterion uses moves ≤ 1.25 × BFS minimum. Checkpoint spacing differs between tabular and DRL, so compare orders of magnitude, not exact values.
Success rate from square 1 is 100% for every trained agent, and also for the random policy, because the 3N step limit is generous. That is why the plots use "goal within 2×BFS moves" as the success metric.
Figures: `fig2_drl_training_curves.png` (reward / moves / success vs episodes), `fig3_qlearning_vs_sarsa.png`, `fig4_sample_efficiency.png` (greedy return vs env steps), `fig5_drl_bars.png`.

**Key observations**
1. All agents solve all three boards to near-optimal quality. DQN is the most consistent: it is the only DRL agent that reaches the optimum on every board and seed, and its policy is correct from every start square.
2. **Reward-optimal ≠ shortest path.** On the 50 board the best-return policy takes 8 moves (156); BFS takes 5 moves (138). Only DQN found it; tabular agents settle on the 5-move BFS path in every seed. Likely cause: tabular agents lock onto the first high-return path and only ε-exploration visits alternatives (not tested separately).
3. By training *episodes* PPO improves fastest; by *environment steps* and final quality DQN and the tabular methods are better. PPO is the weakest on the 100 board.
4. PPO and A2C often leave squares off their trodden path untrained (89–99% success from arbitrary start squares), whereas DQN and the tabular methods cover all squares.
5. Wall time per run on the 100 board: DQN 75 s, PPO 95 s, A2C 69 s, tabular < 1 s. For this small deterministic problem the tabular methods are clearly the cheapest.

## 4. Q-Learning vs SARSA
- Q-Learning updates toward `r + γ·max_a' Q(s',a')` (off-policy, learns the greedy policy); SARSA updates toward `r + γ·Q(s',a')` with the action actually taken (on-policy, learns the value of the ε-greedy behaviour).
- With decaying ε the two training curves are nearly identical (fig3). On the 100 board Q-Learning converged faster (median 40 vs 90 episodes) and its final path is slightly shorter (9.2 vs 10.6 moves).
- **Test of the classic "SARSA is safer" explanation (100 board, fixed ε, 20 seeds, `qlearn_vs_sarsa_extra.py`):** it was *not* supported. At ε=0.1, online return was 128.1 vs 127.4 and snake hits per episode 0.17 vs 0.18; at ε=0.3 they were 117.2 vs 117.4 and 0.57 vs 0.60. SARSA's greedy paths were again slightly longer (11.3 vs 10.1 moves at ε=0.1). Both methods produced many distinct paths, with only 2–3 shared between them. A plausible reason is that this board has no "cliff" next to the optimal route, but I did not verify that. So Q-Learning and SARSA end up with *different but similar-quality* policies here, rather than systematically riskier vs safer.

## 5. Answers to the spec's questions
- **Why an MDP?** The next square and reward depend only on the current square and chosen dice (Markov property), with defined states, actions, transitions and rewards.
- **State vs action space:** state = where you are (N squares); action = what you do (6 dice values). The state is the situation, the action is the decision.
- **Reward effect:** the reward defines "best". With the spec rewards the best-return route (156) is longer than the shortest (138-return route); agents follow the reward, not move count.
- **Role of ε-greedy:** it forces exploration of untried dice/squares. Too little exploration locks in a suboptimal path (the 50-board tabular result); too much wastes steps.
- **How board layout matters:** more snakes/ladders and larger boards lengthen random-policy games (12.6 → 52.8 moves) and make learning from random play slower, but with chosen dice the agent can avoid snakes and the problem stays easy. Not isolated experimentally beyond the three boards.
- **Fewer episodes?** Yes: tabular agents converge within ~10–90 episodes on the 30 and 100 boards; DRL needs 44–1,400 episodes.
- **Bigger boards:** the number of episodes to converge did not grow monotonically (30: ≤130, 100: ≤105 for return-convergence) because the specific boards differ in difficulty; wall time and training steps do grow. Only three boards, one seed of layout each, so no firm scaling law.
- **Versus the BFS optimum:** matched or within ~1–3 moves on every board for the better agents (e.g. 100 board: 9.2–9.3 vs 9), except where the reward-optimal policy is deliberately longer.
- **Research question (RL vs BFS):** on this deterministic board with a known model, BFS/value iteration is simpler, exact and instant, so it is the right tool. RL earns its place only when the model is unknown, transitions are random, or the board changes. Those cases (random dice, dynamic boards) were **not implemented here** (the spec's optional challenges), so this answer is argued, not measured.

## 6. Reward hacking (spec Challenge 6, on the 50-square loop board)
On a board that contains a positive-reward loop, finishing earns 139, but looping earns up to 823 within the step limit.
- **DQN exploited it** in all 3 seeds: its greedy policy loops for the full 150 moves, earns 722, and never finishes. Its training success fell to about 80%.
- Q-Learning, SARSA and PPO all finished (139).
The reward function, not the algorithm alone, decides what gets learned.

## 7. Limitations
- Only one board layout per size; 3 DRL / 5 tabular seeds; DRL hyperparameters not tuned per algorithm.
- The generous step limit makes success rate nearly uninformative (see the 2×BFS metric).
- Random dice, special actions, dynamic boards, multi-player and reward-shaping experiments were not run.
- Convergence figures use checkpoints of different spacing for DRL vs tabular.

Reproduce: `python run_all.py && python analyze.py` (plus `reward_hack_demo.py`, `qlearn_vs_sarsa_extra.py`).
