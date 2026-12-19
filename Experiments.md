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
- **Episode reward** moved from strongly negative to positive, so the ant went from surviving badly to moving forward.
- **Actor loss** fell steadily, which means the policy increasingly chose actions the critic valued highly.
- **Critic loss** rose slightly but stayed in a controlled range. This is common late in training, when value estimates grow larger.

In early episodes the ant often collapsed, spun in place, or failed to move forward. By the final episodes it walked forward with coordinated leg movement. The reward and episode length curves flattened out, with less variation, after about 100,000 steps.

#### Training Curves

The figure below comes from a rerun of the notebook on Google Colab (CPU), about 130 episodes. The ant fails in the first 15 or so episodes, then completes full 1,000-step episodes with rewards around 900 to 1,000. The numbers in the table above are from my original run on the laptop, so they differ slightly. At about 3,000 steps this rerun logged a mean reward of about –942, and at about 117,000 steps about 837. An evaluation episode with the saved policy (no exploration noise) ended with a reward of 988.10 after the full 1,000 steps.

![TD3 training curves](images/TD3%20Training%20Curves.png)

#### Limitations

- This is **one run**. Without several seeds, I cannot say how much the result varies.
- There is **no DDPG baseline** here, so these results do not show how much TD3's changes helped.
- I did **not tune hyperparameters**, and the same settings might not work as well on other environments.
- Behavior was still not perfectly smooth, and some unstable or inefficient movement remained.
- Training on a CPU limited how long I could train. A longer run (for example 1 million steps) would be slow without a GPU.

#### Lessons Learned

- Reinforcement learning results are possible on a laptop CPU, but the scale of experiments is limited.
- Stable-Baselines3 works on Apple silicon, but it needed care with data types and memory settings.
- Reward design affects behavior quality. Penalties for falling, spinning or using too much torque could make the walking more natural.
- Better logging and headless rendering (for example MuJoCo on Colab or a GPU machine) would make it easier to diagnose training.
