# TD3 on the MuJoCo Ant-v5 Environment

This repository contains my implementation and results for **TD3 (Twin Delayed Deep Deterministic Policy Gradient) on Ant-v5**, my part of a group final project at the New Jersey Institute of Technology. The project explored reinforcement learning for continuous control in the MuJoCo physics simulator. I trained a TD3 agent to make a four-legged "ant" walk forward.

## Overview

The full group project compared three experiments: SARSA and Q-learning on HalfCheetah (a replication of an existing paper), TD3 on Ant-v5, and Soft Actor-Critic on Ant-v5. **This repository covers only the TD3 experiment, which I implemented.** My teammates implemented the other two, and their code is in the group repository: [dmosciszko/mujoco-experiments](https://github.com/dmosciszko/mujoco-experiments). More details on overview can be seen on:

- [Abstract](Abstract.md): A summary of the experiment and its key results.
- [Introduction](Introduction.md): Background and context, including the group project and my role in it.

## Approach

I trained TD3 using the Stable-Baselines3 implementation with an MLP policy (two hidden layers of 400 and 300 units). Gaussian noise is added to the actions for exploration. For a detailed breakdown, see [Approach](Approach.md). Below is a summary:

1. **Environment**: `Ant-v5` from Gymnasium (MuJoCo), one environment, 1,000 steps per episode at most.
2. **Algorithm**: TD3 with twin critics, delayed policy updates and target policy smoothing.
3. **Training**: 120,000 timesteps on a laptop CPU (Apple M2), which took about an hour.

## Hyperparameters

| Setting | Value |
|---|---|
| Learning rate | 1e-4 |
| Replay buffer size | 120,000 |
| Batch size | 256 |
| τ (soft target update) | 0.01 |
| Action noise | Gaussian, mean 0, σ = 0.1 |
| Network | MLP, [400, 300] |
| Training frequency | After each episode |
| Total timesteps | 120,000 |

All other TD3 settings (discount factor, policy delay, target noise) are the Stable-Baselines3 defaults.

## Key Findings

- Mean episode reward improved from **–1,010** early in training (3k steps) to **+863** near the end (119k steps).
- Mean episode length increased from 763 to 978 steps (the cap is 1,000), so the ant stopped falling over early.
- Training was stable without hyperparameter tuning.

These come from a single training run, with no repeated seeds and no baseline comparison. For the full table and caveats, see:
- [Experiments](Experiments.md)

## Results

Training metrics at the start and end of training are in [Experiments](Experiments.md). For discussion and limitations, see [Conclusion](Conclusion.md).

## Future Work

- Repeat the experiment with several random seeds and report the spread.
- Add a DDPG baseline to measure what TD3's changes contribute.
- Try reward shaping (for example, penalties for falling or excessive torque) and longer training with GPU support.

## References

The full list of references can be found in [References](References.md).

## Code

- [TD3.ipynb](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3.ipynb): notebook version. It trains the agent, saves the model as `td3_ant_v5.zip`, plots reward and episode length, and records an evaluation video.
- [TD3.py](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3.py): the same code as a script.

To run the script:

```bash
pip install -r requirements.txt
python code/TD3.py
```

Running the notebook on Google Colab: the first two cells install the packages and the system libraries MuJoCo needs for offscreen rendering, and the imports cell sets `MUJOCO_GL=osmesa`. If you already ran the cells before the fix, restart the runtime and run them again.
