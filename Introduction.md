#### Background

In continuous control, an RL agent chooses real-valued actions, such as the torque applied to each joint of a robot. Methods like Q-learning and SARSA work with a small number of discrete actions, so they struggle when actions must be discretized. Actor-critic methods handle continuous actions directly: an *actor* network picks the action and a *critic* network estimates how good it is.

TD3 (Fujimoto et al., 2018) improves on DDPG, an earlier actor-critic method that tends to overestimate action values. TD3 uses three ideas to reduce this problem: two critics (taking the smaller estimate), delayed policy updates, and noise added to the target action.

#### The Group Project

The project was done by three people. Each of us spent most of our time on one experiment:

- **SARSA and Q-learning on HalfCheetah**: a replication of an existing paper, implemented by Bryam Piedra.
- **Soft Actor-Critic (SAC) on Ant-v5**: implemented by David Mosciszko.
- **TD3 on Ant-v5**: implemented by me, Kadir Altunel. This repository covers this part.

The group's code is in [dmosciszko/mujoco-experiments](https://github.com/dmosciszko/mujoco-experiments).

#### Environment

Ant-v5 is a MuJoCo environment in which a four-legged robot has 8 joint actions and must move forward without falling. Episodes last at most 1,000 steps. The reward is higher when the ant moves forward and stays healthy, and lower when it wastes control effort.
