In this project, I trained a TD3 agent to walk in the MuJoCo Ant-v5 environment. After 120,000 timesteps on a laptop CPU, the mean episode reward improved from –1,010 to +863 and the mean episode length rose from 763 to 978 steps, so the agent learned to stay upright and move forward.

In the group project, TD3 was the most effective of the methods we tried under our hardware limits. Our SAC run was stopped at only 25,000 steps, and our tabular SARSA and Q-learning runs on HalfCheetah mostly ended with negative rewards, so these methods were not compared under equal conditions. This repository shows that TD3 learns the task, not that it is better than the other methods.

Future work could repeat the run with several seeds, add a DDPG baseline to measure the effect of TD3's changes, and try reward shaping and longer training with a GPU.
