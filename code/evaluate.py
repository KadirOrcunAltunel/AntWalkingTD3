"""Evaluate the trained TD3 policy: total reward and forward distance over several episodes."""
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import TD3

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "models/td3_ant_v5.zip"
N_EPISODES = 10

model = TD3.load(MODEL_PATH, device="cpu")
env = gym.make("Ant-v5")

rewards, distances, lengths = [], [], []
for episode in range(N_EPISODES):
    obs, info = env.reset(seed=episode)
    start_x = info["x_position"]
    total_reward, steps, done = 0.0, 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        done = terminated or truncated
    rewards.append(total_reward)
    distances.append(info["x_position"] - start_x)
    lengths.append(steps)
env.close()

print(f"Evaluation over {N_EPISODES} episodes (deterministic policy)")
print("reward per episode:   ", np.round(rewards, 0))
print("distance per episode: ", np.round(distances, 1), "m")
print("steps per episode:    ", lengths)
print(f"mean reward {np.mean(rewards):.0f}, mean forward distance {np.mean(distances):.1f} m "
      f"(min {np.min(distances):.1f}, max {np.max(distances):.1f})")
