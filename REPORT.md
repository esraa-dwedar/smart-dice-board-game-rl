# Smart Dice Board Game – Reinforcement Learning Report

**Environment:** custom Gymnasium env (`smart_dice_env.py`). A search for a maintained Gymnasium implementation of this game found none (Gymnasium's built-ins and packs such as `envpack` cover other games), so the env follows the project spec exactly. It is registered as `SmartDice-v0` and passes Stable-Baselines3's `check_env` (`python test_env.py`, which also checks BFS and value iteration against each other).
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
1. All agents solve all three boards to near-optimal quality. DQN is the most consistent *DRL* agent: it is the only one that reaches the optimum on every board and seed, and its policy is correct from every start square. (Whether it beats the tabular agents is a different question; see observation 2 and §3b.)
2. **Reward-optimal ≠ shortest path.** On the 50 board the best-return policy takes 8 moves (156); BFS takes 5 moves (138). Only DQN found it within the budgets of this first round, and the tabular agents stopped at the 5-move path in every seed. **A follow-up showed this was a training-budget effect, not a limit of the tabular methods** (§3b): with 5-10x more episodes, a smaller learning rate and a higher final ε, Q-Learning finds the 8-move, 156-return policy in most seeds. The table above therefore under-reports tabular methods on the 50 board and should not be read as 'DQN > Q-Learning'.
3. By training *episodes* PPO improves fastest; by *environment steps* and final quality DQN and the tabular methods are better. PPO is the weakest on the 100 board.
4. PPO and A2C often leave squares off their trodden path untrained (89–99% success from arbitrary start squares), whereas DQN and the tabular methods cover all squares.
5. Wall time per run on the 100 board: DQN 75 s, PPO 95 s, A2C 69 s, tabular < 1 s. For this small deterministic problem the tabular methods are clearly the cheapest.

## 3b. Follow-up: longer tabular budget, five board layouts, number of snakes (`tabular_study.py`)
**A. Longer budget, 5 layouts per size, 3 seeds each** (episodes 3k / 10k / 20k, α=0.1, ε decays 1.0 → 0.05). "Optimum" = greedy return equals the value-iteration optimum; "≥95%" = at least 95% of it. Layouts differ from §3's single layout, so the optimum differs.

| Board | Agent | Reaches optimum | ≥95% of optimum | Greedy moves (BFS) | Median episodes to ≥95% |
|---|---|---|---|---|---|
| 30 | Q-Learning | 80% | 100% | 4.07 (4.0) | 30 |
| 30 | SARSA | 80% | 100% | 4.20 (4.0) | 30 |
| 50 | Q-Learning | 87% | 87% | 4.80 (4.4) | 40 |
| 50 | SARSA | 60% | 80% | 4.60 (4.4) | 40 |
| 100 | Q-Learning | 100% | 100% | 9.20 (8.8) | 220 |
| 100 | SARSA | **7%** | 100% | 9.93 (8.8) | 540 |

**C. Why the first round stopped at 138 (50 board, layout 0, optimum 156, 5 seeds each).**

| Setting | Seeds reaching 156 |
|---|---|
| 2,000 episodes, α=0.2, ε_end=0.02 (first round) | 0/5 |
| 2,000 episodes, α=0.2, ε_end=0.10 | 0/5 |
| 5,000 episodes, α=0.1, ε_end=0.05 | 0/5 |
| 10,000 episodes, α=0.1, ε_end=0.05 | 3/5 |

The better route needs rarely-visited sequences to be tried and then trusted. The agent has to see that it works several times before it overtakes the already-good 5-move route, so it needs many more episodes. This is consistent with the data, but I did not test the mechanism directly.

**B. Number of snakes** (50 squares, 5 ladders, Q-Learning, 3,000 episodes, 5 layouts × 3 seeds). With the dice chosen by the agent, more snakes barely change learning difficulty, while they make blind play much worse:

| Snakes | 0 | 2 | 5 | 8 | 12 |
|---|---|---|---|---|---|
| Random-policy moves | 14.9 | 16.3 | 20.1 | 26.8 | 40.4 |
| BFS moves | 4.4 | 4.4 | 4.4 | 4.8 | 4.4 |
| Median episodes to ≥95% optimum | 30 | 30 | 40 | 30 | 30 |

The agent just learns to choose dice that avoid them. Only the number of snakes was varied; their *location* was not isolated (the five layouts per setting vary it, but not systematically).

## 4. Q-Learning vs SARSA
- Q-Learning updates toward `r + γ·max_a' Q(s',a')` (off-policy, learns the greedy policy); SARSA updates toward `r + γ·Q(s',a')` with the action actually taken (on-policy, learns the value of the ε-greedy behaviour).
- With decaying ε the two training curves are nearly identical (fig3). On the 100 board Q-Learning converged faster (median 40 vs 90 episodes) and its final path is slightly shorter (9.2 vs 10.6 moves).
- **Test of the classic "SARSA is safer" explanation (100 board, fixed ε, 20 seeds, `qlearn_vs_sarsa_extra.py`):** it was *not* supported. At ε=0.1, online return was 128.1 vs 127.4 and snake hits per episode 0.17 vs 0.18; at ε=0.3 they were 117.2 vs 117.4 and 0.57 vs 0.60. SARSA's greedy paths were again slightly longer (11.3 vs 10.1 moves at ε=0.1). Both methods produced many distinct paths, with only 2–3 shared between them. A plausible reason is that this board has no "cliff" next to the optimal route, but I did not verify that. So Q-Learning and SARSA end up with *different but similar-quality* policies here, rather than systematically riskier vs safer.
- **A difference that does show up (§3b-A):** with decaying ε that ends at 0.05, on the 100-square boards Q-Learning's greedy policy hit the optimum in 15/15 runs but SARSA's in only 1/15, while SARSA stayed within 95% of the optimum in all 15. The likely reason is that SARSA's values include the cost of its own ε-random moves, so it prefers routes that are more forgiving of a random slip, at a small cost in return. I did not verify this mechanism, for example by driving ε to 0.

## 5. Answers to the spec's questions
- **Why an MDP?** The next square and reward depend only on the current square and chosen dice (Markov property), with defined states, actions, transitions and rewards.
- **State vs action space:** state = where you are (N squares); action = what you do (6 dice values). The state is the situation, the action is the decision.
- **Reward effect:** the reward defines "best". With the spec rewards the best-return route (156) is longer than the shortest (138-return route); agents follow the reward, not move count.
- **Role of ε-greedy:** it forces exploration of untried dice/squares. Too little exploration locks in a suboptimal path (the 50-board tabular result); too much wastes steps.
- **How board layout matters:** the number of snakes was varied directly (§3b-B): 0 → 12 snakes raises random-policy game length from 14.9 to 40.4 moves, but Q-Learning's episodes-to-converge stay at about 30-40, because with chosen dice the agent simply avoids them. Snake *location* was not isolated.
- **Fewer episodes?** Yes, to get near-optimal: tabular agents reach ≥95% of the optimum within tens to a few hundred episodes (§3, §3b-A); DRL needs 44–1,400. Reaching the *exact* optimum can take far more (50 board, §3b-C).
- **Bigger boards:** the number of episodes to converge did not grow monotonically (30: ≤130, 100: ≤105 for return-convergence) because the specific boards differ in difficulty; wall time and training steps do grow. Only three boards, one seed of layout each, so no firm scaling law.
- **Versus the BFS optimum:** matched or within ~1–3 moves on every board for the better agents (e.g. 100 board: 9.2–9.3 vs 9), except where the reward-optimal policy is deliberately longer.
- **Research question (RL vs BFS):** on this deterministic board with a known model, BFS/value iteration is simpler, exact and instant, so it is the right tool. With random dice (§6b) value iteration is still exact and instant while Q-Learning needed ~10^5 episodes for a partial result, so a known model keeps favouring planning. RL earns its place when the model is unknown or changes. The dynamic-board case was **not run**, so that part of the answer is argued, not measured.

## 6. Reward hacking (spec Challenge 6, on the 50-square loop board)
On a board that contains a positive-reward loop, finishing earns 139, but looping earns up to 823 within the step limit.
- **DQN exploited it** in all 3 seeds: its greedy policy loops for the full 150 moves, earns 722, and never finishes. Its training success fell to about 80%.
- Q-Learning, SARSA and PPO all finished (139).
The reward function, not the algorithm alone, decides what gets learned.

## 6b. Random dice + one re-roll (spec Challenge 1 + 2, environment B) - `random_dice_env.py`, `random_dice_experiment.py`
**Revised MDP.** The dice value is now random, so it is part of the environment's transition, not an action. With no decisions left the game is only a Markov reward process, so the agent gets one limited decision: after seeing the roll it may **accept** it or spend its single **re-roll** token (Challenge 2). State = (square, tokens left, rolled value); actions = {accept, re-roll}. Objective: maximum expected return (on these boards without reward loops this also lowers the expected number of rolls). BFS no longer applies; the exact optimum comes from value iteration over the known model, used for evaluation only.

**Exact results (value iteration, 5,000 simulated games agree):**

| Board | E[return], no decisions | E[return], optimal re-roll | Expected rolls (no decisions → optimal) |
|---|---|---|---|
| 30 | 52.0 | 66.0 | 12.5 → 12.4 |
| 50 | 30.6 | 51.1 | 23.7 → 20.6 |
| 100 | -86.7 | -35.3 | 52.6 → 44.8 |

One re-roll, used well, is worth 14 to 51 return points. Win probability within the 3N step limit is 100% in all cases except the 100 board with Q-Learning (99.98%); the exceptions are rare long games.

**Learning it model-free (Q-Learning, ε-greedy decaying to 0.05):**
- First attempt (20k / 60k / 150k episodes, α=0.1): barely better than ignoring the re-roll on the 30 board (52.1 vs 52.0 optimum-without-token) and clearly short of the optimum on 50 (36.7 vs 51.1) and 100 (-43.8 vs -35.3). SARSA was similar or slightly worse (30: 50.6; 50: 33.9; 100: -42 to -49).
- **30 board, 400k episodes, α=0.02: 64.3 vs 66.0 optimum, in all 3 seeds.** The learned decisions were identical across seeds. The optimal policy scores 65.95 on the same evaluation games, so the learned policy reaches about 98% of the optimum.
- 50 board, 400k episodes, 1 seed: 36.9 vs 51.1 optimum, so it had not converged.

**Take-away for the research question (when RL is worth it).** With a known model, value iteration solves even the stochastic game exactly and instantly. Model-free RL needs far more experience here than in the deterministic game: ~10^5 episodes versus ~10^2. The noise in the dice makes it hard to tell a good decision from a lucky roll. RL becomes the sensible tool only when the model is *unknown* or *changes*. The dynamic-board setting was not run.

## 7. Limitations
- The main table uses one board layout per size (3 DRL / 5 tabular seeds); the 5-layout check in §3b covers tabular agents only, not DRL. DRL hyperparameters were not tuned per algorithm.
- Tabular and DRL budgets in §3 are not matched (the tabular budget was too small on the 50 board); §3b fixes this for tabular only.
- The generous step limit makes success rate nearly uninformative (see the 2×BFS metric).
- Random dice + one re-roll was run (§6b; model-free results are partial on the 50 and 100 boards). Dynamic boards, multi-player, DQN on the random-dice game and reward-shaping comparisons were not run.
- Convergence figures use checkpoints of different spacing for DRL vs tabular.

Reproduce: `python run_all.py && python analyze.py` (plus `reward_hack_demo.py`, `qlearn_vs_sarsa_extra.py`, `tabular_study.py`, `random_dice_experiment.py`, `random_dice_long.py <N> <seed>`). Demo: `python demo.py 50`. Tests: `python test_env.py`.
