import os
import sys

# Colab and servers have no display, so MuJoCo must render offscreen.
# This has to be set BEFORE gymnasium/mujoco are imported.
if "google.colab" in sys.modules:
    os.environ["MUJOCO_GL"] = "osmesa"

import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

# ---------------------------------------------------------------- Settings
# First run (reported in the write-up): TOTAL_TIMESTEPS = 120_000, BUFFER_SIZE = 120_000, LEARNING_RATE = 1e-4.
# In that run the ant learned to stay upright but did not learn to walk, so these defaults train longer.
ENV_ID = "Ant-v5"
TOTAL_TIMESTEPS = 1_000_000
BUFFER_SIZE = 1_000_000       # needs roughly 1 GB of RAM
LEARNING_RATE = 3e-4
CHECKPOINT_EVERY = 100_000    # saves checkpoints/td3_ant_<steps>_steps.zip
EVAL_EPISODES = 5             # episodes used to measure reward and distance travelled
RECORD_VIDEO = True           # set to False to skip the (slow) video rendering
DEVICE = "cpu"                # a small MLP on MuJoCo runs fine on the CPU; a GPU gives little speed-up


# Custom Callback to Track and Plot
class RewardPlotCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.ep_rewards = []
        self.ep_lengths = []

    def _on_step(self) -> bool:
        if self.locals.get("infos"):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.ep_rewards.append(info["episode"]["r"])
                    self.ep_lengths.append(info["episode"]["l"])
        return True

    def plot(self):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(self.ep_rewards, label="ep_rew_mean")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Episode Reward")
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(self.ep_lengths, label="ep_len_mean", color="orange")
        plt.xlabel("Episode")
        plt.ylabel("Length")
        plt.title("Episode Length")
        plt.grid(True)

        plt.tight_layout()
        plt.show()


print(f"Using device: {DEVICE.upper()}")

# Environment Setup
train_env = make_vec_env(ENV_ID, n_envs=1)

n_actions = train_env.action_space.shape[-1]
action_noise = NormalActionNoise(
    mean=torch.zeros(n_actions),
    sigma=0.1 * torch.ones(n_actions)
)

# Model Setup
model = TD3(
    "MlpPolicy",
    train_env,
    action_noise=action_noise,
    verbose=1,
    device=DEVICE,
    batch_size=256,
    learning_rate=LEARNING_RATE,
    tau=0.01,
    buffer_size=BUFFER_SIZE,
    train_freq=(1, "episode"),
    gradient_steps=-1,
    policy_kwargs=dict(net_arch=[400, 300])
)

# Training
reward_callback = RewardPlotCallback()
checkpoint_callback = CheckpointCallback(
    save_freq=CHECKPOINT_EVERY, save_path="checkpoints", name_prefix="td3_ant"
)
model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=CallbackList([reward_callback, checkpoint_callback]))
model.save("td3_ant_v5")
print("Model trained and saved as 'td3_ant_v5.zip'.")

# Plotting
reward_callback.plot()


# Evaluation: reward AND distance travelled.
# Reward alone can be misleading: Ant gives about +1 per step just for staying upright,
# so a full 1,000-step episode scores about 1,000 even if the ant never moves.
def evaluate(model, n_episodes, env_id=ENV_ID):
    env = gym.make(env_id)
    rewards, distances = [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        start_x = info["x_position"]
        total_reward, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
        distances.append(info["x_position"] - start_x)
    env.close()
    return np.array(rewards), np.array(distances)


rewards, distances = evaluate(model, EVAL_EPISODES)
print(f"Evaluation over {EVAL_EPISODES} episodes (deterministic policy):")
print(f"  reward:               mean {rewards.mean():.1f}  (per episode: {np.round(rewards, 1)})")
print(f"  forward distance (x): mean {distances.mean():.2f} m  (per episode: {np.round(distances, 2)})")
if abs(distances.mean()) < 1.0:
    print("  Note: the ant barely moves forward. A reward near 1,000 then comes mostly from the survival bonus (standing still).")

# Video
if RECORD_VIDEO:
    eval_env = gym.make(ENV_ID, render_mode="rgb_array")
    obs, info = eval_env.reset()
    frames = []
    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        frames.append(eval_env.render())
        if terminated or truncated:
            print(f"Video episode finished at step {step}")
            break
    eval_env.close()

    video_path = "td3_ant_eval.mp4"
    iio.imwrite(video_path, np.array(frames), fps=30)
    print(f"Evaluation video saved as '{video_path}'")
