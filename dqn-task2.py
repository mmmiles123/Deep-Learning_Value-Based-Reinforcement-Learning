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
from collections import deque
import ale_py

try:
    env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
    print("✅ 成功載入 Pong-v5！")
except Exception as e:
    print("❌ 載入失敗：", e)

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


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0

    def add(self, transition):
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*samples)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)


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


class DQNAgent:
    def __init__(self, env_name="ALE/Pong-v5", args=None):
        self.env = gym.make(env_name, render_mode="rgb_array")
        self.test_env = gym.make(env_name, render_mode="rgb_array")
        self.num_actions = self.env.action_space.n
        self.preprocessor = AtariPreprocessor()
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

        self.q_net = DQN(self.num_actions).to(self.device)
        self.target_net = DQN(self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr)
        self.memory = ReplayBuffer(args.memory_size)
        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.epsilon = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay
        self.epsilon_min = args.epsilon_min
        self.target_update_frequency = args.target_update_frequency
        self.replay_start_size = args.replay_start_size
        self.train_per_step = args.train_per_step
        self.max_episode_steps = args.max_episode_steps
        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.env_count = 0
        self.train_count = 0
        self.best_reward = -np.inf
        self.reward_list = []
        self.step_rewards = []
        self.total_env_steps = 0

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return q_values.argmax().item()

    def train(self):
        if len(self.memory) < self.replay_start_size:
            return
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        next_q_values = self.target_net(next_states).max(1)[0]
        target_q = rewards + self.gamma * next_q_values * (1 - dones)
        loss = nn.functional.mse_loss(q_values, target_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.train_count % self.target_update_frequency == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        self.train_count += 1

    def run(self, episodes=10000):
        for ep in range(episodes):
            obs, _ = self.env.reset()
            state = self.preprocessor.reset(obs)
            done = False
            total_reward = 0
            step_count = 0

            while not done and step_count < self.max_episode_steps:
                action = self.select_action(state)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_state = self.preprocessor.step(next_obs)

                self.env_count += 1
                self.total_env_steps += 1
                total_reward += reward
                step_count += 1

                self.memory.add((state, action, reward, next_state, done))
                state = next_state

                for _ in range(self.train_per_step):
                    self.train()

            self.reward_list.append(total_reward)
            self.step_rewards.append((self.total_env_steps, total_reward))

            wandb.log({
                "Episode": ep,
                "Total Reward": total_reward,
                "Env Step Count": self.env_count,
                "Update Count": self.train_count,
                "Epsilon": self.epsilon
            })

            if ep % 20 == 0:
                eval_reward = self.evaluate(episodes=20)
                wandb.log({"Eval Avg Reward (20 episodes)": eval_reward})
                print(f"Episode {ep}, Eval Average Reward: {eval_reward:.2f}")
                if eval_reward > self.best_reward:
                    self.best_reward = eval_reward
                    torch.save(self.q_net.state_dict(), os.path.join(self.save_dir, "best_model2.pt"))
                if eval_reward >= 19:
                    print("✅ 平均 reward 達標，提早結束訓練！")
                    break

        def moving_average(data, window_size=10):
            return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

        avg_total_reward = np.mean(self.reward_list)
        print(f"\n✅ 總體平均 Reward：{avg_total_reward:.2f}")
        wandb.log({"Final Average Reward": avg_total_reward})

        steps, rewards = zip(*self.step_rewards)
        plt.figure(figsize=(10, 6))
        plt.plot(steps, rewards, label="Total Reward")
        if len(rewards) >= 10:
            avg_rewards = moving_average(rewards, window_size=10)
            plt.plot(steps[len(steps) - len(avg_rewards):], avg_rewards, linestyle="--", label="Avg Reward (10 ep)")
        plt.axhline(y=avg_total_reward, color='red', linestyle=':', label=f"Overall Avg: {avg_total_reward:.2f}")
        plt.axhline(y=19, color='green', linestyle=':', label="Target = 19")
        plt.xlabel("Environment Steps")
        plt.ylabel("Total Episodic Reward")
        plt.title("DQN: Total Reward vs Environment Steps")
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "reward_curve.png"))
        plt.close()

    def evaluate(self, episodes=20):
        rewards = []
        for _ in range(episodes):
            obs, _ = self.test_env.reset()
            state = self.preprocessor.reset(obs)
            done = False
            total_reward = 0
            while not done:
                state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
                with torch.no_grad():
                    action = self.q_net(state_tensor).argmax().item()
                next_obs, reward, terminated, truncated, _ = self.test_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = self.preprocessor.step(next_obs)
            rewards.append(total_reward)
        avg_reward = np.mean(rewards)
        print(f"✅ Evaluation Average Reward (over {episodes} episodes): {avg_reward:.2f}")
        return avg_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="./results")
    parser.add_argument("--wandb-run-name", type=str, default="pong-dqn-run")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--memory-size", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--discount-factor", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.99998)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--target-update-frequency", type=int, default=1000)
    parser.add_argument("--replay-start-size", type=int, default=10000)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--train-per-step", type=int, default=2)
    args = parser.parse_args()

    wandb.init(project="DLP-Lab5-DQN-Pong", name=args.wandb_run_name)
    agent = DQNAgent(args=args)
    agent.run()

#https://wandb.ai/qqqq1111w62-tunghai/DLP-Lab5-DQN-Pong/runs/2m14b5wm?nw=nwuserqqqq1111w62