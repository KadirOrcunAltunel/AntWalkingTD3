**Environment**: `Ant-v5` (Gymnasium, MuJoCo), 8 continuous actions, episodes capped at 1,000 steps.

**Training run**: 500,000 timesteps with the settings in [Approach](Approach.md), on a Google Colab L4 GPU with 8 parallel environments. Training took about 31 minutes (about 264 steps per second at the end) and covered 624 episodes. This was a single run with no repeated seeds, and I did not tune hyperparameters.

#### Results

The table shows the training metrics at several points in the run. Reward and length are the averages Stable-Baselines3 reports over recent training episodes, which include exploration noise.

| Timesteps | Mean episode length | Mean episode reward | Actor loss | Critic loss |
|---|---|---|---|---|
| 12k | 125 | –39.7 | –0.6 | 0.43 |
| 100k | 667 | 415 | –20.9 | 2.3 |
| 250k | 899 | 1,060 | –50.4 | 3.5 |
| 400k | 991 | 1,760 | –81.7 | 6.5 |
| 499k | 953 | 1,970 | –102 | 8.8 |

- **Episode length** rose from 125 to about 950 to 990 steps (the cap is 1,000), so the ant stopped falling over early.
- **Episode reward** kept rising after the episodes had reached nearly full length. Standing upright alone earns about 1,000 per 1,000-step episode in this environment, so the reward above that comes from moving forward.
- **Actor loss** fell steadily, which means the policy increasingly chose actions the critic valued highly.
- **Critic loss** grew as rewards grew, which is expected, since the values it estimates get larger.

#### Evaluation

The trained policy (no exploration noise) was run for 10 full episodes, each starting from a different random seed (0 to 9), and the reward and the distance travelled along the x axis were recorded (`code/evaluate.py`):

| Measure | Mean | Range over 10 episodes |
|---|---|---|
| Total reward | 2,331 | 2,252 to 2,388 |
| Forward distance | 83.3 m | 79.7 to 86.0 m |
| Episode length | 1,000 steps | all episodes ran the full 1,000 steps |

An ant that only stands upright earns about 1,000 per episode and travels no distance, so the policy is walking. 1,000 steps is 50 seconds of simulated time, so the ant moves at about 1.7 m/s. The single-episode check at the end of the notebook scored 2,402, which is within the range above.

The video [td3_ant_walking.mp4](images/td3_ant_walking.mp4) shows one evaluation episode, recorded with a camera that follows the ant. In it, the ant moves steadily with its body held off the ground.

#### Training Curves

The figure shows the reward and length of every training episode. The reward climbs steadily over the whole run and had not leveled off when training stopped. Episodes reach the full 1,000 steps in most cases after about 200 episodes, with occasional falls later.

![TD3 training curves](images/TD3%20500k%20Training%20Curves.png)

#### Limitations

- This is **one run**. Without several seeds, I cannot say how much the result varies.
- There is **no DDPG baseline** here, so these results do not show how much TD3's changes helped.
- I did **not tune hyperparameters**, and the same settings might not work as well on other environments.
- The evaluation covers **10 episodes of one trained model**, so it shows how steady that model is, not how much training runs differ from each other.
- The settings differ from the other experiments in the group project (parallel environments, larger batch, more updates per step), so the results should not be compared with them directly.

#### Lessons Learned

- Stable-Baselines3 on a GPU with parallel environments made the same experiment much faster, about 31 minutes for 500,000 steps.
- Look at behavior as well as reward. In Ant-v5, staying alive earns about +1 per step, so a reward near 1,000 does not by itself show that the ant is walking.
- A fixed camera loses a walking ant, so recording the evaluation video needs a camera that follows it.
- Reward design affects behavior quality. Penalties for falling, spinning or using too much torque could make the walking more natural.
