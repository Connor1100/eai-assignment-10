import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from continuous_warehouse import ContinuousWarehouse


class QNetwork(nn.Module):
    """Two-hidden-layer Q-network."""

    def __init__(self, state_dim=4, n_actions=4, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN with experience replay and target network."""

    def __init__(
        self,
        state_dim=4,
        n_actions=4,
        hidden=32,
        lr=1e-3,
        gamma=0.99,
        buffer_size=5000,
        batch_size=32,
        target_update=100,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.step_count = 0
        self.q_net = QNetwork(state_dim, n_actions, hidden)
        self.target_net = QNetwork(state_dim, n_actions, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        # For ablation: toggle replay and target network
        self.use_replay = True
        self.use_target_net = True

    def select_action(self, state, epsilon):
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_vals = self.q_net(state_t)
            return int(q_vals.argmax(dim=1).item())

    @staticmethod
    def _normalize(state):
        """Normalize state to [0,1] ranges."""
        s = state.copy().astype(np.float32)
        s[0] /= 4.0
        s[1] /= 4.0
        s[2] /= 2 * np.pi
        return s

    def update(self, state, action, reward, next_state, done):
        s_norm = self._normalize(state)
        ns_norm = self._normalize(next_state)
        self.buffer.push(s_norm, action, reward, ns_norm, done)
        self.step_count += 1
        min_samples = self.batch_size if self.use_replay else 1
        if len(self.buffer) < min_samples:
            return
        if self.use_replay:
            states, actions, rewards, next_states, dones = self.buffer.sample(
                self.batch_size
            )
        else:
            # No replay: train on most recent transition only
            states = np.array([s_norm])
            actions = np.array([action])
            rewards = np.array([reward], dtype=np.float32)
            next_states = np.array([ns_norm])
            dones = np.array([float(done)])
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)
        # Current Q-values for chosen actions
        q_values = self.q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        # Target Q-values
        with torch.no_grad():
            if self.use_target_net:
                next_q = self.target_net(next_states_t).max(dim=1)[0]
            else:
                next_q = self.q_net(next_states_t).max(dim=1)[0]
            targets = rewards_t + self.gamma * next_q * (1 - dones_t)
        loss = nn.MSELoss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        # Update target network
        if self.use_target_net and self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())


def train_dqn(
    use_replay=True,
    use_target_net=True,
    n_episodes=300,
    epsilon_start=1.0,
    epsilon_decay=0.985,
    epsilon_min=0.01,
    seed=42,
):
    """Train DQN agent. Supports ablation by toggling components."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = ContinuousWarehouse()
    agent = DQNAgent()
    agent.use_replay = use_replay
    agent.use_target_net = use_target_net
    epsilon = epsilon_start
    rewards = []
    # Fill buffer with random experience first
    if use_replay:
        state = env.reset()
        for _ in range(500):
            action = np.random.randint(env.N_ACTIONS)
            next_state, reward, done = env.step(action)
            s_norm = DQNAgent._normalize(state)
            ns_norm = DQNAgent._normalize(next_state)
            agent.buffer.push(s_norm, action, reward, ns_norm, done)
            if done:
                state = env.reset()
            else:
                state = next_state
    for ep in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < 200:
            action = agent.select_action(DQNAgent._normalize(state), epsilon)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
    return agent, rewards


print("Training full DQN (replay + target network)...")
agent_full, rewards_full = train_dqn(use_replay=True, use_target_net=True)


print("Training DQN without replay...")
_, rewards_no_replay = train_dqn(use_replay=False, use_target_net=True)
print("Training DQN without target network...")
_, rewards_no_target = train_dqn(use_replay=True, use_target_net=False)


def rolling_avg(data, window=100):
    return np.convolve(data, np.ones(window) / window, mode="valid")


fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(rolling_avg(rewards_full), label="Full DQN", alpha=0.8)
ax.plot(rolling_avg(rewards_no_replay), label="No Replay", alpha=0.8)
ax.plot(rolling_avg(rewards_no_target), label="No Target Net", alpha=0.8)
ax.set_xlabel("Episode")
ax.set_ylabel("Reward (rolling avg)")
ax.set_title("DQN Ablation Study")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("dqn_ablation.svg", bbox_inches="tight")
plt.show()


total_params = sum(p.numel() for p in agent_full.q_net.parameters())
print(f"DQN parameters: {total_params}")
print(f"  Architecture: 4 -> 32 -> 32 -> 4")
