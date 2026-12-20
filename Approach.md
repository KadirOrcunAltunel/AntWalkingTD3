This project follows one approach: TD3 trained with Stable-Baselines3.

#### TD3 (Twin Delayed DDPG)

TD3 is an off-policy actor-critic method for continuous actions. It keeps a replay buffer of past experience and learns from random batches of it. It changes DDPG in three ways:

1. **Twin critics**: two Q-networks are trained, and the smaller of their two estimates is used as the learning target. This reduces the overestimation of action values.
2. **Delayed policy updates**: the actor and the target networks are updated less often than the critics, so the actor learns from a more stable value estimate.
3. **Target policy smoothing**: noise is added to the target action, so the value estimate does not become too sharp around single actions.

#### Setup

I used the Stable-Baselines3 `TD3` class with an `MlpPolicy` and two hidden layers of 400 and 300 units. During training, Gaussian noise (mean 0, σ = 0.1) is added to the agent's actions to encourage exploration.

Training used 8 Ant-v5 environments running in parallel (`SubprocVecEnv`) for 500,000 timesteps in total. The replay buffer held 500,000 transitions, and learning started after 10,000 steps of experience. The learning rate was 3e-4, τ was 0.005, and the batch size was 1,024. After every step across the 8 environments the agent made 4 gradient updates (`train_freq=(1, "step")` with `gradient_steps=4`). The discount factor, the policy delay and the target noise settings were left at the Stable-Baselines3 defaults. The networks were trained on a Google Colab L4 GPU while the simulations ran on the CPU, and training took about 31 minutes.

#### Tracking Progress

A small callback records the reward and length of every training episode, and the notebook plots them at the end. After training, the notebook runs the learned policy for 1,000 steps and saves a video. The video uses MuJoCo's `track` camera (`camera_name="track"`), which follows the ant. The default camera is fixed, so a walking ant would leave the picture. I also looked at the actor loss and critic loss printed by Stable-Baselines3:

- **Mean episode reward** and **mean episode length** show whether the ant is learning to walk and avoid falling.
- **Actor loss** is the negative Q-value of the actor's actions. A falling actor loss means the policy is choosing actions the critic rates higher.
- **Critic loss** is the error of the critic's value estimates. It should stay stable rather than spike.
