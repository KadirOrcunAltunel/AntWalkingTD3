This project follows one approach: TD3 trained with Stable-Baselines3.

#### TD3 (Twin Delayed DDPG)

TD3 is an off-policy actor-critic method for continuous actions. It keeps a replay buffer of past experience and learns from random batches of it. It changes DDPG in three ways:

1. **Twin critics**: two Q-networks are trained, and the smaller of their two estimates is used as the learning target. This reduces the overestimation of action values.
2. **Delayed policy updates**: the actor and the target networks are updated less often than the critics, so the actor learns from a more stable value estimate.
3. **Target policy smoothing**: noise is added to the target action, so the value estimate does not become too sharp around single actions.

#### Setup

I used the Stable-Baselines3 `TD3` class with an `MlpPolicy` and two hidden layers of 400 and 300 units. During training, Gaussian noise (mean 0, σ = 0.1) is added to the agent's actions to encourage exploration.

In my first run the model was trained for 120,000 timesteps with a replay buffer of the same size. The learning rate was 1e-4 and τ was 0.01. (The script now defaults to 600,000 timesteps, a 600,000-step buffer and the default learning rate of 3e-4, because the first run did not learn to walk.) The agent was updated after each episode (`train_freq=(1, "episode")` with `gradient_steps=-1`). The discount factor, the policy delay and the target noise settings were left at the Stable-Baselines3 defaults. Training ran on an Apple M2 CPU with no GPU and took about an hour.

#### Tracking Progress

A small callback in `TD3.py` records the reward and length of every training episode, and plots them at the end. After training, the script evaluates the learned policy over several episodes, reporting both the reward and the forward distance the ant travels (reward alone cannot tell walking from standing), and then saves a video. It also saves a checkpoint every 50,000 steps, can resume from the newest one, and uses a GPU automatically when one is available. I also looked at the actor loss and critic loss printed by Stable-Baselines3:

- **Mean episode reward** and **mean episode length** show whether the ant is learning to walk and avoid falling.
- **Actor loss** is the negative Q-value of the actor's actions. A falling actor loss means the policy is choosing actions the critic rates higher.
- **Critic loss** is the error of the critic's value estimates. It should stay stable rather than spike.
