import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pacman_env import PacmanEnv


# ============================================================
# FAST DOUBLE DQN MODEL (Optimized)
# ============================================================

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# TRAINING LOOP (FAST VERSION)
# ============================================================

def train_dqn(grid, episodes=200):
    """
    Fast Double DQN training for Pacman.
    Saves model as model.pth.
    """

    print("[INFO] Initializing environment...")
    env = PacmanEnv(grid)

    input_dim = env.obs_len
    output_dim = env.action_space.n
    print(f"[INFO] input_dim = {input_dim} | output_dim = {output_dim}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    policy_net = DQN(input_dim, output_dim).to(device)
    target_net = DQN(input_dim, output_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    replay = deque(maxlen=20_000)

    gamma = 0.99
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995      # faster decay
    batch_size = 32
    target_update_freq = 20    # update more often

    for episode in range(episodes):
        state, _ = env.reset()
        state = state.astype(np.float32)

        done = False
        total_reward = 0.0
        step = 0

        while not done:
            # ε-greedy
            if random.random() < epsilon:
                action = random.randint(0, output_dim - 1)
            else:
                with torch.no_grad():
                    s_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
                    qvals = policy_net(s_tensor)
                    action = int(torch.argmax(qvals).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = next_state.astype(np.float32)

            done = terminated or truncated
            replay.append((state, action, reward, next_state, done))
            total_reward += reward
            state = next_state
            step += 1

            # -------------------------------
            # TRAIN ONLY EVERY 4 STEPS
            # -------------------------------
            if len(replay) > batch_size and step % 4 == 0:
                batch = random.sample(replay, batch_size)

                states = np.stack([b[0] for b in batch])
                actions = np.array([b[1] for b in batch], dtype=np.int64)
                rewards = np.array([b[2] for b in batch], dtype=np.float32)
                next_states = np.stack([b[3] for b in batch])
                dones = np.array([b[4] for b in batch], dtype=np.float32)

                s = torch.from_numpy(states).float().to(device)
                a = torch.from_numpy(actions).long().unsqueeze(1).to(device)
                r = torch.from_numpy(rewards).float().unsqueeze(1).to(device)
                ns = torch.from_numpy(next_states).float().to(device)
                d = torch.from_numpy(dones).float().unsqueeze(1).to(device)

                # ------------ Double DQN target ------------
                with torch.no_grad():
                    next_actions = policy_net(ns).argmax(dim=1, keepdim=True)
                    next_q = target_net(ns).gather(1, next_actions)
                    target_q = r + (1 - d) * gamma * next_q

                current_q = policy_net(s).gather(1, a)
                loss = loss_fn(current_q, target_q)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
                optimizer.step()

        # Update target net
        if episode % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if episode % 20 == 0:
            print(f"[EP {episode}] Reward={total_reward:.1f} Epsilon={epsilon:.3f}")

    torch.save(policy_net.state_dict(), "model.pth")
    print("\n[TRAINING COMPLETE] model.pth saved.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    script_dir = os.path.dirname(__file__)
    maze_path = os.path.join(script_dir, "mazes", "maze_small.txt")

    if not os.path.exists(maze_path):
        raise FileNotFoundError(f"Maze file not found: {maze_path}")

    with open(maze_path, "r") as f:
        grid_lines = [line.rstrip("\n") for line in f]

    train_dqn(grid_lines)
