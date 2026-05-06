import numpy as np
import matplotlib.pyplot as plt
from continuous_warehouse import ContinuousWarehouse


class DiscretizedQAgent:
    """Q-learning agent with discretized state space (10×10 grid on x,y)."""

    def __init__(
        self,
        grid_size: int = 10,
        bounds: tuple = ((0, 4), (0, 4)),
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 0.1,
    ):
        """
        Initialize the discretized Q-learning agent.

        Args:
            grid_size: Number of bins per dimension (10×10 grid)
            bounds: ((x_min, x_max), (y_min, y_max))
            learning_rate: Alpha for Q-learning update
            discount_factor: Gamma for discounted future rewards
            epsilon: Exploration rate for epsilon-greedy policy
        """
        self.grid_size = grid_size
        self.bounds = bounds
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon

        # Compute bin edges
        self.x_edges = np.linspace(bounds[0][0], bounds[0][1], grid_size + 1)
        self.y_edges = np.linspace(bounds[1][0], bounds[1][1], grid_size + 1)

        # Q-table: (grid_size, grid_size, num_actions)
        self.num_actions = 4
        self.Q = np.zeros((grid_size, grid_size, self.num_actions), dtype=np.float32)

    def discretize_state(self, state: np.ndarray) -> tuple:
        """
        Convert continuous state to discrete (ix, iy) coordinates.

        Args:
            state: State array where state[0:2] are (x, y)

        Returns:
            Tuple (ix, iy) of grid indices
        """
        x, y = state[0], state[1]

        # Digitize returns bin indices (1-indexed), so subtract 1
        ix = np.digitize(x, self.x_edges) - 1
        iy = np.digitize(y, self.y_edges) - 1

        # Clip to valid range
        ix = np.clip(ix, 0, self.grid_size - 1)
        iy = np.clip(iy, 0, self.grid_size - 1)

        return int(ix), int(iy)

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            training: If True, use epsilon-greedy; if False, use greedy

        Returns:
            Action index (0-3)
        """
        ix, iy = self.discretize_state(state)

        if training and np.random.rand() < self.epsilon:
            # Exploration: random action
            return np.random.randint(self.num_actions)
        else:
            # Exploitation: greedy action
            return np.argmax(self.Q[ix, iy, :])

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Update Q-table using Q-learning rule.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            done: Whether episode terminated
        """
        ix, iy = self.discretize_state(state)
        next_ix, next_iy = self.discretize_state(next_state)

        # Q-learning update: Q(s,a) += alpha * (r + gamma * max_a Q(s',a) - Q(s,a))
        current_q = self.Q[ix, iy, action]
        max_next_q = np.max(self.Q[next_ix, next_iy, :]) if not done else 0.0

        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        self.Q[ix, iy, action] = new_q

    def save_q_table(self, filepath: str) -> None:
        """Save Q-table to file."""
        np.save(filepath, self.Q)

    def load_q_table(self, filepath: str) -> None:
        """Load Q-table from file."""
        self.Q = np.load(filepath)


def train(
    n_episodes=2000, epsilon_start=1.0, epsilon_decay=0.995, epsilon_min=0.01, seed=42
):
    np.random.seed(seed)
    env = ContinuousWarehouse()
    agent = DiscretizedQAgent()
    epsilon = epsilon_start
    rewards = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < 200:
            action = agent.select_action(state, epsilon)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards.append(total_reward)
    return agent, rewards


agent, rewards = train()


def rolling_avg(data, window=100):
    return np.convolve(data, np.ones(window) / window, mode="valid")


fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(rolling_avg(rewards), alpha=0.8)
ax.set_xlabel("Episode")
ax.set_ylabel("Reward (rolling avg)")
ax.set_title("Tile-Coded Linear Q-Learning")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("tile_coded_curve.svg", bbox_inches="tight")
plt.show()


print(f"Tile-coded parameters: {agent.W.size}")
print(
    f"  {agent.n_tilings} tilings x "
    f"{agent.tiles_per_tiling} tiles/tiling x "
    f"{agent.n_actions} actions"
)
