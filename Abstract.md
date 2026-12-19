Reinforcement learning (RL) trains an agent to choose actions by trial and error. Continuous control tasks, where the agent picks real-valued actions, are harder than discrete ones because there are far more possible actions.

This project was part of a group study of RL methods in the MuJoCo physics simulator. My part was to train a TD3 (Twin Delayed Deep Deterministic Policy Gradient) agent on the Ant-v5 environment, where a four-legged robot must learn to walk forward. I used the Stable-Baselines3 implementation and trained for 120,000 timesteps on a laptop CPU.

Over training, the mean episode reward improved from –1,010 to +863, and the mean episode length rose from 763 to 978 steps out of a maximum of 1,000. The agent went from often collapsing or spinning in place to walking forward steadily. These results come from a single run with no hyperparameter tuning and no baseline, so they show that TD3 learns this task under these settings, not how it compares with other methods.
