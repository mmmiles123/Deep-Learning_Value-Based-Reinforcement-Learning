import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import gymnasium as gym
import os
import wandb
import argparse
import matplotlib.pyplot as plt
import cv2
from collections import deque, namedtuple
import ale_py

try:
    env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
    print("✅ 成功載入 Pong-v5！")
except Exception as e:
    print("❌ 載入失敗：", e)

# ------------------------------
# CNN 網路結構
# ------------------------------
class DQN(nn.Module):
    def __init__(self, num_actions):
        super(DQN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(7 * 7 * 64, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

    def forward(self, x):
        x = x / 255.0
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ------------------------------
# Atari 預處理（灰階 + 縮放 + 堆疊）
# ------------------------------
class AtariPreprocessor:
    def __init__(self, frame_stack=4):
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)

    def preprocess(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized

    def reset(self, obs):
        frame = self.preprocess(obs)
        self.frames = deque([frame for _ in range(self.frame_stack)], maxlen=self.frame_stack)
        return np.stack(self.frames, axis=0)

    def step(self, obs):
        frame = self.preprocess(obs)
        self.frames.append(frame)
        return np.stack(self.frames, axis=0)

# ------------------------------
# SumTree for Prioritized Replay
# ------------------------------
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0

    def add(self, priority, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity

    def update(self, idx, priority):
        diff = priority - self.tree[idx]
        self.tree[idx] = priority
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += diff

    def get(self, s):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        data = self.data[data_idx]
        # 🚨 防呆檢查：格式需為五元組 tuple
        assert isinstance(data, tuple) and len(data) == 5, f"🚨 取得的資料格式錯誤: {data}"
        return idx, self.tree[idx], data

    def total(self):
        return self.tree[0]

# ------------------------------
# Prioritized Experience Replay
# ------------------------------
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.epsilon = 1e-5
        self.max_priority = 1.0
        self.capacity = capacity

    def add(self, transition):
        # ✅ 儲存前檢查格式
        assert isinstance(transition, tuple) and len(transition) == 5, f"❌ 儲存格式錯誤: {transition}"
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)

    def sample(self, batch_size, beta):
        batch, idxs, priorities = [], [], []
        total = self.tree.total()
        if total == 0:
            total = 1e-6  # ✅ 避免除以 0

        segment = total / batch_size
        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            idx, priority, data = self.tree.get(s)
            batch.append(data)
            idxs.append(idx)
            priorities.append(priority)

        probs = np.array(priorities) / total
        weights = np.power(self.capacity * probs, -beta)
        weights /= weights.max()

        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states), np.array(actions), np.array(rewards),
            np.array(next_states), np.array(dones), idxs, weights.astype(np.float32)
        )

    def update_priorities(self, idxs, priorities):
        for idx, priority in zip(idxs, priorities):
            updated = (np.abs(priority) + self.epsilon) ** self.alpha
            self.tree.update(idx, updated)
            self.max_priority = max(self.max_priority, updated)

    def __len__(self):
        # ✅ 僅統計已寫入的 transition 數
        return min(self.tree.write, self.capacity)


# ------------------------------
# Multi-Step Return Buffer
# ------------------------------
class MultiStepBuffer:
    def __init__(self, n_step, gamma):
        self.n = n_step
        self.gamma = gamma
        self.buffer = deque()

    def push(self, transition):
        assert isinstance(transition, tuple) and len(transition) == 5, f"❌ transition 格式錯誤: {transition}"
        self.buffer.append(transition)

    def is_ready(self):
        return len(self.buffer) >= self.n

    def get(self):
        R, s, a = 0, self.buffer[0][0], self.buffer[0][1]
        for i in range(self.n):
            r, d = self.buffer[i][2], self.buffer[i][4]
            R += r * (self.gamma ** i)
            if d:
                break
        next_s, done = self.buffer[-1][3], self.buffer[-1][4]
        return (s, a, R, next_s, done)  # ✅ 絕對保證為五元組

    def pop(self):
        self.buffer.popleft()

    def reset(self):
        self.buffer.clear()
# ------------------------------
# 主體 DQN Agent
# ------------------------------
class DQNAgent:
    def __init__(self, args):
        self.env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
        self.test_env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
        self.num_actions = self.env.action_space.n
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

        self.q_net = DQN(self.num_actions).to(self.device)
        self.target_net = DQN(self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr)  # 初始學習率設定
        self.preprocessor = AtariPreprocessor()
        self.memory = PrioritizedReplayBuffer(args.memory_size, args.per_alpha)
        self.multi_step_buffer = MultiStepBuffer(args.n_step, args.discount_factor)

        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.n_step = args.n_step
        self.beta = args.per_beta_start
        self.beta_increment = args.per_beta_increment
        self.epsilon = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay  # 可以調整更緩慢的 epsilon 衰減
        self.epsilon_min = args.epsilon_min
        self.target_update_frequency = args.target_update_frequency
        self.train_per_step = args.train_per_step
        self.replay_start_size = args.replay_start_size
        self.max_episode_steps = args.max_episode_steps
        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.env_count = 0
        self.train_count = 0
        self.best_reward = -np.inf
        self.reward_list = []
        self.step_rewards = []

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            return self.q_net(state_tensor).argmax().item()

    def train(self):
        if len(self.memory) < self.replay_start_size:
            return
        self.beta = min(1.0, self.beta + self.beta_increment)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        states, actions, rewards, next_states, dones, idxs, weights = self.memory.sample(self.batch_size, self.beta)
        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)
        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.q_net(next_states).argmax(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards + self.gamma ** self.n_step * next_q_values * (1 - dones)
        loss = (q_values - target).pow(2) * weights
        prios = (q_values - target).detach().cpu().numpy()

        self.optimizer.zero_grad()
        loss.mean().backward()
        self.optimizer.step()
        self.memory.update_priorities(idxs, prios)
        if self.train_count % self.target_update_frequency == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        self.train_count += 1

    def run(self, episodes=10000):
        for ep in range(episodes):
            obs, _ = self.env.reset()
            state = self.preprocessor.reset(obs)
            done = False
            total_reward = 0
            self.multi_step_buffer.reset()
            step_count = 0

            while not done and step_count < self.max_episode_steps:
                action = self.select_action(state)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                self.env_count += 1 
                done = terminated or truncated
                next_state = self.preprocessor.step(next_obs)
                transition = (state, action, reward, next_state, done)

                self.multi_step_buffer.push(transition)
                if self.multi_step_buffer.is_ready():
                    self.memory.add(self.multi_step_buffer.get())
                    self.multi_step_buffer.pop()

                for _ in range(self.train_per_step):
                    self.train()

                state = next_state
                total_reward += reward
                step_count += 1

            # ✅ 記錄每集訓練結果到 wandb
            wandb.log({
                "Episode": ep,
                "Total Reward": total_reward,
                "Env Step Count": self.env_count,
                "Update Count": self.train_count,
                "Epsilon": self.epsilon,
                "Env Step": self.env_count
            })

            self.reward_list.append(total_reward)
            self.step_rewards.append((self.env_count, total_reward))

            # ✅ 每 20 集做一次模型評估
            if ep % 20 == 0:
                eval_reward = self.evaluate(episodes=20)
                wandb.log({"Eval Avg Reward (20 episodes)": eval_reward})
                print(f"Episode {ep}, Eval Average Reward: {eval_reward:.2f}")

                # ✅ 若評估 reward 創新高則存檔
                if eval_reward > self.best_reward:
                    self.best_reward = eval_reward
                    torch.save(self.q_net.state_dict(), os.path.join(self.save_dir, "best_model.pt"))

                # ✅ 若達成訓練目標則提早結束
                if eval_reward >= 19:
                    print("✅ 平均 reward 達標，提早結束訓練！")
                    break


    def evaluate(self, episodes=10):
        rewards = []
        for _ in range(episodes):
            obs, _ = self.test_env.reset()
            state = self.preprocessor.reset(obs)
            done = False
            total = 0
            while not done:
                with torch.no_grad():
                    action = self.q_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)).argmax().item()
                next_obs, reward, terminated, truncated, _ = self.test_env.step(action)
                done = terminated or truncated
                state = self.preprocessor.step(next_obs)
                total += reward
            rewards.append(total)
        return np.mean(rewards)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="./results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--memory-size", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--discount-factor", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.99995)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--target-update-frequency", type=int, default=500)
    parser.add_argument("--replay-start-size", type=int, default=20000)
    parser.add_argument("--train-per-step", type=int, default=6)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--per-alpha", type=float, default=0.6)
    parser.add_argument("--per-beta-start", type=float, default=0.4)
    parser.add_argument("--per-beta-increment", type=float, default=1e-5)
    args = parser.parse_args()

    wandb.init(project="DLP-Lab5-DQN-Pong", name="Enhanced-DQN")
    agent = DQNAgent(args)
    agent.run()


    #https://wandb.ai/qqqq1111w62-tunghai/DLP-Lab5-DQN-Pong/runs/5mduulky?nw=nwuserqqqq1111w62