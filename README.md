# TD3 on the MuJoCo Ant-v5 Environment

This repository contains my implementation and results for **TD3 (Twin Delayed Deep Deterministic Policy Gradient) on Ant-v5**, my part of a group final project at the New Jersey Institute of Technology. The project explored reinforcement learning for continuous control in the MuJoCo physics simulator. The goal was to teach a four-legged "ant" to walk forward.

## Overview

The full group project compared three experiments: SARSA and Q-learning on HalfCheetah (a replication of an existing paper), TD3 on Ant-v5, and Soft Actor-Critic on Ant-v5. **This repository covers only the TD3 experiment, which I implemented.** My teammates implemented the other two, and their code is in the group repository: [dmosciszko/mujoco-experiments](https://github.com/dmosciszko/mujoco-experiments). More details on overview can be seen on:

- [Abstract](Abstract.md): A summary of the experiment and its key results.
- [Introduction](Introduction.md): Background and context, including the group project and my role in it.

## Approach

I trained TD3 using the Stable-Baselines3 implementation with an MLP policy (two hidden layers of 400 and 300 units). Gaussian noise is added to the actions for exploration. For a detailed breakdown, see [Approach](Approach.md). Below is a summary:

1. **Environment**: `Ant-v5` from Gymnasium (MuJoCo), 8 environments running in parallel, 1,000 steps per episode at most.
2. **Algorithm**: TD3 with twin critics, delayed policy updates and target policy smoothing.
3. **Training**: 500,000 timesteps on a Google Colab L4 GPU, which took about 31 minutes.
4. **Evaluation**: 10 full episodes with the trained policy, measuring reward and forward distance, plus a recorded video.

## Hyperparameters

| Setting | Value |
|---|---|
| Total timesteps | 500,000 |
| Parallel environments | 8 |
| Replay buffer size | 500,000 |
| Learning starts | 10,000 steps |
| Learning rate | 3e-4 |
| Batch size | 1,024 |
| Gradient updates per step | 4 |
| τ (soft target update) | 0.005 |
| Action noise | Gaussian, mean 0, σ = 0.1 |
| Network | MLP, [400, 300] |

All other TD3 settings (discount factor, policy delay, target noise) are the Stable-Baselines3 defaults.

## Key Findings

- The ant learned to walk. Mean training reward rose from about **–40** early in training (12k steps) to about **1,970** at the end (500k steps), and the average episode length rose from 125 to 953 steps (the cap is 1,000).
- In 10 evaluation episodes the trained policy scored a mean reward of **2,331** (range 2,252 to 2,388) and moved about **83 m forward** in each (range 80 to 86 m), staying upright for all 1,000 steps. That is about 1.7 m/s, since 1,000 steps is 50 seconds of simulated time. An ant that only stands upright earns about 1,000 in this environment and goes nowhere.
- The evaluation video, recorded with a camera that follows the ant, shows it moving steadily with its body held off the ground: [td3_ant_walking.mp4](images/td3_ant_walking.mp4).
- Reward was still rising at the end of training, so a longer run would probably improve it.

![TD3 training curves](images/TD3%20500k%20Training%20Curves.png)

These come from a single training run, with no repeated seeds and no baseline comparison. For the full numbers and caveats, see:
- [Experiments](Experiments.md)

## Results

Training metrics over the course of the run are in [Experiments](Experiments.md). For discussion and limitations, see [Conclusion](Conclusion.md).

## Future Work

- Repeat the experiment with several random seeds and report the spread.
- Add a DDPG baseline to measure what TD3's changes contribute.
- Try reward shaping (for example, penalties for falling or excessive torque).

## References

The full list of references can be found in [References](References.md).

## Code

- [TD3_500k_run.ipynb](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3_500k_run.ipynb): the notebook for the main run, saved with its outputs.
- [TD3.py](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3.py): the same code as a script.
- [evaluate.py](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/evaluate.py): loads the trained model in `models/td3_ant_v5.zip` and measures reward and forward distance over 10 episodes.

To run the script:

```bash
pip install -r requirements.txt
python code/TD3.py
python code/evaluate.py    # measures the trained model in models/
```

The run used a Google Colab L4 GPU. On Colab, run the notebook with a GPU runtime (Runtime > Change runtime type). The code renders video offscreen with `MUJOCO_GL=egl`.
