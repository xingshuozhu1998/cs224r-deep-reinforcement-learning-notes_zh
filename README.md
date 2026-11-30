# Stanford CS224R — Deep Reinforcement Learning, Spring 2025

An independent, transcript-grounded study edition based on Stanford Online recordings. The course and recordings are Stanford's work; the expanded exposition, derivations, examples, exercises, and validation materials in this repository are an independent educational contribution.

[Read the live textbook](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/) · [Source and timestamp map](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/source-map.html) · [Primary references](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/references.html)
[Official course page](https://cs224r.stanford.edu/) · [Source YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL)

The edition contains 19 chapters, approximately 67,000 prose words, 114 exercises with worked solutions, and 19 executable examples. It covers imitation learning, policy gradients, actor–critic methods, Q-learning, offline RL, preferences, reasoning, planning, multitask learning, meta-RL, exploration, hierarchy, and robot learning. Each major source-grounded section links to the relevant moment in its recording.

![Reader preview](assets/preview.png)

## Read the lectures online

| Lecture | Live chapter | Stanford source video |
|---:|---|---|
| 1 | [Learning behavior: states, trajectories, and consequences](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-01-sequential-decisions.html) | [YouTube recording](https://www.youtube.com/watch?v=EvHRQhMX7_w) |
| 2 | [Imitation learning: matching actions without averaging away behavior](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-02-imitation-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=WxRDyObrm_M) |
| 3 | [Policy gradients: improving behavior from sampled consequences](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-03-policy-gradients.html) | [YouTube recording](https://www.youtube.com/watch?v=KCAOXd4IO9o) |
| 4 | [Actor–critic learning: predicting consequences to assign credit](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-04-actor-critic.html) | [YouTube recording](https://www.youtube.com/watch?v=oejFZShW9hU) |
| 5 | [PPO and replay: two ways to learn more from collected experience](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-05-ppo-and-replay.html) | [YouTube recording](https://www.youtube.com/watch?v=cRGKc-nAWho) |
| 6 | [Q-learning: extracting decisions from estimates of future reward](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-06-q-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=-7kv6jf0isQ) |
| 7 | [Offline reinforcement learning: improving within the evidence](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-07-offline-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=lRDaXnPIzks) |
| 8 | [Learning rewards: specify the outcome, then test what optimization finds](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-08-learning-rewards.html) | [YouTube recording](https://www.youtube.com/watch?v=PDIxDhA9Z6Y) |
| 9 | [Direct preference optimization: learning a policy through its implied rewards](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-09-direct-preference-optimization.html) | [YouTube recording](https://www.youtube.com/watch?v=XKLGuwvSKvI) |
| 10 | [Reinforcement learning for reasoning: reward progress, inspect the outcome](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-10-reinforcement-learning-for-reasoning.html) | [YouTube recording](https://www.youtube.com/watch?v=O2VpNnwB4lM) |
| 11 | [Model-based planning: imagine actions, execute one, observe again](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-11-model-based-planning.html) | [YouTube recording](https://www.youtube.com/watch?v=PvqyGnOirgA) |
| 12 | [Multitask and goal-conditioned learning: reuse experience without rewriting reality](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-12-multitask-and-goal-conditioned-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=qNdsI_4AQJw) |
| 13 | [Meta-reinforcement learning: learn how to infer, explore and adapt](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-13-meta-reinforcement-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=wSiyEpvoGkA) |
| 14 | [Exploration: spend actions to learn what matters](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-14-exploration.html) | [YouTube recording](https://www.youtube.com/watch?v=4tlSKdi8teU) |
| 15 | [Hierarchical control: compose skills without losing the task](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-15-hierarchical-control.html) | [YouTube recording](https://www.youtube.com/watch?v=iKWYLSVAtfM) |
| 16 | [Autonomous learning: who resets the world?](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-16-autonomous-learning.html) | [YouTube recording](https://www.youtube.com/watch?v=rbaWQQLrzl0) |
| 17 | [Advancing robot intelligence with adaptation and privileged learning](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-17-advancing-robot-intelligence.html) | [YouTube recording](https://www.youtube.com/watch?v=Hp1WBWghrak) |
| 18 | [Q-learning from Bellman equations to stable function approximation](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-18-q-learning-tutorial.html) | [YouTube recording](https://www.youtube.com/watch?v=07MQNMcxhZU) |
| 19 | [Frontiers in deep RL and how to de-risk research](https://az9713.github.io/cs224r-deep-reinforcement-learning-notes/lecture-19-frontiers-and-research.html) | [YouTube recording](https://www.youtube.com/watch?v=FacJ_1tTSx4) |

## What this edition adds

The recordings determine the topic sequence and timestamp anchors. This edition adds formal derivations, original finite models, executable diagnostics, primary-research extensions, and six worked exercises per chapter. The source map and chapter metadata distinguish lecture material, research extensions, and original teaching constructions.

A timestamp identifies the related lecture discussion. It does not imply that Stanford presented every derivation, example, correction, or research extension in that section. Research findings are attributed to their primary sources.

## Validation

All 19 embedded chapter programs and 43 cumulative numerical test groups pass. Offline desktop/mobile checks cover MathJax, navigation, search, reader controls, local links, timestamps, and interactive laboratory behavior.

- [Completion record](completion.json)
- [Editorial validation](editorial-validation.json)
- [Numerical validation](numerical-validation.json)
- [Reader validation](reader-validation.json)
- [Interactive validation](interactive-validation.json)

These checks support the finite examples, presentation, and source mapping. They do not reproduce large neural-training or hardware benchmarks, formally verify every statement, or certify deployed-system safety.

## Attribution and source boundary

This is an independent educational project, not an official Stanford publication or endorsement. Course names, recordings, and cited research belong to their respective creators. Recordings are linked rather than redistributed.

The complete local machine transcripts were read sequentially and technical claims were checked against available official slides and primary references. Automatic speech recognition can contain errors, and text extraction does not constitute complete visual review of every slide or demonstration. Raw recordings, transcripts, downloaded slides, acquisition logs, and private working files are excluded from this repository.

## Use locally

Download the repository ZIP, extract it, and open `index.html`. The HTML, CSS, JavaScript, and mathematical rendering work offline. Recording and research links require internet access.

Run the numerical checks with the commands documented in the repository's validation files and existing Python helpers. The examples are compact educational implementations with stated assumptions, not production training or control systems.

GitHub Pages serves this repository from the `main` branch root. `.nojekyll` preserves the static bundle. Bundled MathJax is distributed under the license in `assets/mathjax-LICENSE`.

Prepared 26 September 2026.
