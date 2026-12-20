import glob
import os
import re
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
TOTAL_TIMESTEPS = 600_000
BUFFER_SIZE = 600_000         # needs roughly 0.6 GB of RAM
LEARNING_RATE = 3e-4
CHECKPOINT_EVERY = 50_000     # saves <SAVE_DIR>/checkpoints/td3_ant_<steps>_steps.zip
EVAL_EPISODES = 5             # episodes used to measure reward and distance travelled
RECORD_VIDEO = True           # set to False to skip the (slow) video rendering
DEVICE = "auto"               # "auto" uses a GPU if there is one, otherwise the CPU (the updates run on it)
USE_DRIVE = True              # Colab only: save everything to Google Drive so a disconnect does not lose it
RESUME = True                 # continue from the newest checkpoint in SAVE_DIR if one exists
SAVE_DIR = "."                # where the model, checkpoints, plot and video go (changed to Drive on Colab)

if DEVICE == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if USE_DRIVE and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/AntWalkingTD3"
os.makedirs(os.path.join(SAVE_DIR, "checkpoints"), exist_ok=True)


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
        plt.savefig(os.path.join(SAVE_DIR, "training_curves.png"), dpi=150)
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

# Resume from the newest checkpoint, if there is one.
# The replay buffer is not saved in checkpoints, so it refills with new experience after a resume.
def latest_checkpoint(folder):
    files = glob.glob(os.path.join(folder, "td3_ant_*_steps.zip"))
    if not files:
        return None
    return max(files, key=lambda f: int(re.search(r"_(\d+)_steps", f).group(1)))


ckpt = latest_checkpoint(os.path.join(SAVE_DIR, "checkpoints")) if RESUME else None
if ckpt:
    model = TD3.load(ckpt, env=train_env, device=DEVICE)
    model.action_noise = action_noise
    print(f"Resuming from {ckpt} (at {model.num_timesteps:,} steps)")

# Training
reward_callback = RewardPlotCallback()
checkpoint_callback = CheckpointCallback(
    save_freq=CHECKPOINT_EVERY, save_path=os.path.join(SAVE_DIR, "checkpoints"), name_prefix="td3_ant"
)
remaining = TOTAL_TIMESTEPS - model.num_timesteps
if remaining > 0:
    model.learn(
        total_timesteps=remaining,
        callback=CallbackList([reward_callback, checkpoint_callback]),
        reset_num_timesteps=False,
    )
model_path = os.path.join(SAVE_DIR, "td3_ant_v5")
model.save(model_path)
print(f"Model trained and saved as '{model_path}.zip'.")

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
    # camera_name="track" makes the camera follow the ant; the default camera is fixed, so a walking ant leaves the picture.
    eval_env = gym.make(ENV_ID, render_mode="rgb_array", camera_name="track")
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

    video_path = os.path.join(SAVE_DIR, "td3_ant_eval.mp4")
    iio.imwrite(video_path, np.array(frames), fps=30)
    print(f"Evaluation video saved as '{video_path}'")
