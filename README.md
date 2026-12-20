# TD3 on the MuJoCo Ant-v5 Environment

This repository contains my implementation and results for **TD3 (Twin Delayed Deep Deterministic Policy Gradient) on Ant-v5**, my part of a group final project at the New Jersey Institute of Technology. The project explored reinforcement learning for continuous control in the MuJoCo physics simulator. The goal was to teach a four-legged "ant" to walk forward.

## Status

In my first run (120,000 steps) the agent **learned to stay upright for full episodes but did not learn to walk**. In the evaluation video the ant stands almost still. The training reward looks good (about +860), but in Ant-v5 the ant earns roughly +1 per step just for staying upright, so a full 1,000-step episode scores about 1,000 even without moving. The code now defaults to a longer run (600,000 steps) and also measures how far the ant travels. Results of that longer run are not in this repository yet.

## Overview

The full group project compared three experiments: SARSA and Q-learning on HalfCheetah (a replication of an existing paper), TD3 on Ant-v5, and Soft Actor-Critic on Ant-v5. **This repository covers only the TD3 experiment, which I implemented.** My teammates implemented the other two, and their code is in the group repository: [dmosciszko/mujoco-experiments](https://github.com/dmosciszko/mujoco-experiments). More details on overview can be seen on:

- [Abstract](Abstract.md): A summary of the experiment and its key results.
- [Introduction](Introduction.md): Background and context, including the group project and my role in it.

## Approach

I trained TD3 using the Stable-Baselines3 implementation with an MLP policy (two hidden layers of 400 and 300 units). Gaussian noise is added to the actions for exploration. For a detailed breakdown, see [Approach](Approach.md). Below is a summary:

1. **Environment**: `Ant-v5` from Gymnasium (MuJoCo), one environment, 1,000 steps per episode at most.
2. **Algorithm**: TD3 with twin critics, delayed policy updates and target policy smoothing.
3. **Training**: first run of 120,000 timesteps on a laptop CPU (Apple M2), which took about an hour.
4. **Evaluation**: reward and, in the current script, the forward distance the ant travels.

## Hyperparameters

| Setting | First run (reported below) | Current script default |
|---|---|---|
| Total timesteps | 120,000 | 600,000 |
| Replay buffer size | 120,000 | 600,000 |
| Learning rate | 1e-4 | 3e-4 |
| Batch size | 256 | 256 |
| τ (soft target update) | 0.01 | 0.01 |
| Action noise | Gaussian, mean 0, σ = 0.1 | same |
| Network | MLP, [400, 300] | same |
| Training frequency | After each episode | same |

All other TD3 settings (discount factor, policy delay, target noise) are the Stable-Baselines3 defaults.

## Key Findings (first run, 120,000 steps)

- Mean episode reward improved from **–1,010** early in training (3k steps) to **+863** near the end (119k steps).
- Mean episode length increased from 763 to 978 steps (the cap is 1,000), so the ant stopped falling over early.
- **The ant did not learn to walk.** The evaluation video shows it standing almost still. The reward is close to the survival bonus (about +1 per step), so reward alone overstates the result.
- Training was stable without hyperparameter tuning.

These come from a single training run, with no repeated seeds and no baseline comparison. For the full table and caveats, see:
- [Experiments](Experiments.md)

## Results

Training metrics at the start and end of training are in [Experiments](Experiments.md). For discussion and limitations, see [Conclusion](Conclusion.md).

## Future Work

- Finish the longer (600,000-step) training and check, using distance travelled, whether the ant learns to walk.
- Repeat the experiment with several random seeds and report the spread.
- Add a DDPG baseline to measure what TD3's changes contribute.
- Try reward shaping (for example, penalties for falling or excessive torque).

## References

The full list of references can be found in [References](References.md).

## Code

- [TD3.ipynb](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3.ipynb): notebook with the current settings (600,000 steps, GPU if available, saving to Google Drive, resume, distance-travelled evaluation). Its outputs will be added after the longer run.
- [TD3_first_run_120k.ipynb](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3_first_run_120k.ipynb): the notebook from my first run, with its logs and training curves.
- [TD3.py](https://github.com/KadirOrcunAltunel/AntWalkingTD3/blob/main/code/TD3.py): the same code as the current notebook, as a script.

To run the script:

```bash
pip install -r requirements.txt
python code/TD3.py
```

Running on Google Colab: the first two cells install the packages and the system libraries MuJoCo needs for offscreen rendering, and the script sets `MUJOCO_GL=osmesa`. If you already ran the cells before that setting was in place, restart the runtime and run them again. On a Colab GPU runtime, the script uses the GPU automatically and saves checkpoints, the model, the curves and the video to a Google Drive folder named `AntWalkingTD3`, and if the session disconnects, running it again resumes from the newest checkpoint. The replay buffer is not saved, so it refills after a resume.
