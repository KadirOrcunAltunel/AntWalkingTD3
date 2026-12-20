import os
os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v3 as iio
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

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

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")
if device == "cuda":
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

env_id = "Ant-v5"
n_envs = 8

train_env = make_vec_env(env_id, n_envs=n_envs, vec_env_cls=SubprocVecEnv)

n_actions = train_env.action_space.shape[-1]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.1 * np.ones(n_actions)
)

model = TD3(
    "MlpPolicy",
    train_env,
    action_noise=action_noise,
    verbose=1,
    device=device,
    batch_size=1024,
    learning_rate=3e-4,
    tau=0.005,
    buffer_size=500_000,
    learning_starts=10_000,
    train_freq=(1, "step"),
    gradient_steps=4,
    policy_kwargs=dict(net_arch=[400, 300])
)

reward_callback = RewardPlotCallback()


model.learn(total_timesteps=500_000, callback=reward_callback)
model.save("td3_ant_v5")
train_env.close()
print("Model trained and saved as 'td3_ant_v5.zip'.")

# Plotting
reward_callback.plot()

eval_env = gym.make(env_id, render_mode="rgb_array", camera_name='track')
obs, info = eval_env.reset()
frames = []
total_reward = 0

for step in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env.step(action)
    total_reward += reward
    frames.append(eval_env.render())

    if terminated or truncated:
        print(f"Episode ended at step {step}, total reward: {total_reward:.2f}")
        obs, info = eval_env.reset()
        total_reward = 0

eval_env.close()

video_path = "td3_ant_eval.mp4"
iio.imwrite(video_path, np.array(frames), fps=30)
print(f"Evaluation video saved as '{video_path}'")
