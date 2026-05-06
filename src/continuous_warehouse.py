import numpy as np


class ContinuousWarehouse:
    """Continuous-state warehouse with center hazard.
    State: (x, y, theta, v)
      - (x, y): position on the floor, [0, 4]^2
      - theta: heading angle, [0, 2*pi)
      - v: velocity, [0, 1]
    Actions: 0=North, 1=South, 2=East, 3=West
    """

    ACTION_DELTAS = np.array(
        [[0, 1], [0, -1], [1, 0], [-1, 0]], dtype=float
    )  # N, S, E, W
    N_ACTIONS = 4
    ACTION_NAMES = ["North", "South", "East", "West"]

    def __init__(
        self,
        goal_center=(3.5, 3.5),
        hazard_center=(2.0, 2.0),
        goal_radius=0.5,
        hazard_radius=0.5,
        step_size=0.5,
        noise_std=0.1,
    ):
        self.goal = np.array(goal_center)
        self.hazard = np.array(hazard_center)
        self.goal_radius = goal_radius
        self.hazard_radius = hazard_radius
        self.step_size = step_size
        self.noise_std = noise_std

    def reset(self):
        """Reset to a random start near the bottom-left."""
        x = np.random.uniform(0.2, 0.8)
        y = np.random.uniform(0.2, 0.8)
        theta = np.random.uniform(0, 2 * np.pi)
        v = 0.0
        self.state = np.array([x, y, theta, v])
        return self.state.copy()

    def step(self, action):
        """Execute action, return (next_state, reward, done)."""
        x, y, theta, v = self.state
        # Movement: step in the cardinal direction + noise
        delta = self.ACTION_DELTAS[action] * self.step_size
        noise = np.random.randn(2) * self.noise_std
        x += delta[0] + noise[0]
        y += delta[1] + noise[1]
        # Update heading toward movement direction
        if np.linalg.norm(delta) > 0.01:
            theta = np.arctan2(delta[1], delta[0])
        v = np.linalg.norm(delta)
        # Wrap theta to [0, 2*pi), clip position and velocity
        theta = theta % (2 * np.pi)
        x = np.clip(x, 0.0, 4.0)
        y = np.clip(y, 0.0, 4.0)
        v = np.clip(v, 0.0, 1.0)
        self.state = np.array([x, y, theta, v])
        pos = np.array([x, y])
        if np.linalg.norm(pos - self.goal) < self.goal_radius:
            return self.state.copy(), 1.0, True
        elif np.linalg.norm(pos - self.hazard) < self.hazard_radius:
            return self.state.copy(), -1.0, True
        else:
            return self.state.copy(), -0.01, False

    def normalize_state(self, state):
        """Normalize state to [0, 1] for neural network input."""
        s = state.copy()
        s[0] /= 4.0
        s[1] /= 4.0
        s[2] /= 2 * np.pi
        # v is already in [0, 1]
        return s
    


