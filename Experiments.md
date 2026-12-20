**Environment**: `Ant-v5` (Gymnasium, MuJoCo), 8 continuous actions, episodes capped at 1,000 steps.

**Training run**: 120,000 timesteps with the settings in [Approach](Approach.md), on an Apple M2 CPU. Training took about an hour. This was a single run with no repeated seeds, and I did not tune hyperparameters.

#### Results

I compared the training metrics early in training (3,000 steps) with those near the end (119,000 steps):

| Metric | Early training (3k steps) | Final training (119k steps) |
|---|---|---|
| Mean episode length | 763 | 978 |
| Mean episode reward | –1,010 | +863 |
| Actor loss | –14.3 | –64.6 |
| Critic loss | 0.618 | 0.775 |

- **Episode length** rose from 763 to 978 steps (the cap is 1,000), so the ant stopped falling over early.
- **Episode reward** moved from strongly negative to positive. This mostly reflects the ant surviving longer: Ant-v5 pays about +1 per step for staying upright, so a full 1,000-step episode is worth about 1,000 even without moving forward.
- **Actor loss** fell steadily, which means the policy increasingly chose actions the critic valued highly.
- **Critic loss** rose slightly but stayed in a controlled range. This is common late in training, when value estimates grow larger.

In early episodes the ant often collapsed or flailed. By the final episodes it stayed upright for the whole episode. The reward and episode length curves flattened out, with less variation, after about 100,000 steps.

#### What the Evaluation Video Shows

The 1,000-step evaluation video of the saved policy, analyzed frame by frame, shows the following. The ant drops from its starting pose into a standing position within about 3 seconds, and after that it barely moves for the remaining 30 seconds. The floor does not scroll and the pose stays almost identical. So **the ant is standing, not walking**. This matches the reward: the evaluation episode scored 988.10, almost exactly the survival bonus for 1,000 steps, which leaves almost nothing for forward motion. A policy that stands still is a common result at this training length.

#### Training Curves

The figure below comes from a rerun of the notebook on Google Colab (CPU), about 130 episodes. The ant fails in the first 15 or so episodes, then completes full 1,000-step episodes with rewards around 900 to 1,000. The numbers in the table above are from my original run on the laptop, so they differ slightly. At about 3,000 steps this rerun logged a mean reward of about –942, and at about 117,000 steps about 837. An evaluation episode with the saved policy (no exploration noise) ended with a reward of 988.10 after the full 1,000 steps, and the video of that policy shows the ant standing still (see above).

![TD3 training curves](images/TD3%20Training%20Curves.png)

#### Limitations

- This is **one run**. Without several seeds, I cannot say how much the result varies.
- There is **no DDPG baseline** here, so these results do not show how much TD3's changes helped.
- I did **not tune hyperparameters**, and the same settings might not work as well on other environments.
- **The ant did not learn to walk** in this run. Reward alone did not show this; the video did.
- The evaluation was a single episode with the saved policy, plus the video. The updated script measures the forward distance over several episodes.
- Training on a CPU limited how long I could train: a laptop run took about 1 hour for 120,000 steps, and a CPU run on Colab managed about 31 steps per second. The network updates dominate the time, so a GPU runtime should be faster.

#### Lessons Learned

- Reinforcement learning results are possible on a laptop CPU, but the scale of experiments is limited.
- Stable-Baselines3 works on Apple silicon, but it needed care with data types and memory settings.
- **Check behavior, not only reward.** A survival bonus can make standing still look like success. Measuring distance travelled, or watching the video, shows what the policy actually does.
- Reward design affects behavior quality. Penalties for falling, spinning or using too much torque could make the walking more natural.
- Better logging and headless rendering (for example MuJoCo on Colab or a GPU machine) would make it easier to diagnose training.
