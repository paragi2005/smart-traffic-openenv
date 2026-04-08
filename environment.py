import random
import numpy as np

class SmartTrafficEnv:
    """
    Smart Traffic Signal Control Environment for OpenEnv.
    Optimizes traffic flow at a 4-way intersection.

    Tasks (difficulty levels):
      - easy:   Low traffic (arrival_prob=0.1)
      - medium: Moderate traffic (arrival_prob=0.3)
      - hard:   Heavy traffic (arrival_prob=0.6)

    Reward: Normalized to 0.0–1.0 where
      1.0 = zero congestion (all lanes empty)
      0.0 = maximum congestion (all lanes full)
    """

    TASKS = ["easy", "medium", "hard"]

    def __init__(self, difficulty="easy"):
        self.difficulty = difficulty.lower()
        self.num_lanes = 4

        # Traffic arrival probabilities based on difficulty
        if self.difficulty == "easy":
            self.arrival_prob = 0.1
        elif self.difficulty == "medium":
            self.arrival_prob = 0.3
        elif self.difficulty == "hard":
            self.arrival_prob = 0.6
        else:
            raise ValueError("Difficulty must be 'easy', 'medium', or 'hard'")

        self.max_cars_per_lane = 20
        self.max_total_cars = self.max_cars_per_lane * self.num_lanes  # 80
        self.clear_rate = 2
        self.last_action = None
        self.reset()

    def reset(self):
        """Resets the environment. Returns initial observation."""
        self.lanes = np.random.randint(0, 6, size=self.num_lanes)
        self.total_steps = 0
        self.max_steps = 100
        self.last_action = -1
        return self.state()

    def state(self):
        """Returns current observation: [north, south, east, west, current_green]."""
        return [int(x) for x in self.lanes] + [int(self.last_action)]

    def step(self, action):
        """
        Execute one step.
        Args:
            action (int): Lane index to give green (0-3).
        Returns:
            observation (list), reward (float 0.0-1.0), done (bool), info (dict)
        """
        if not isinstance(action, int):
            action = int(action)
        if action < 0 or action >= self.num_lanes:
            raise ValueError(f"Invalid action: {action}. Must be 0, 1, 2 or 3.")

        # 1. Handle Yellow Phase (Switch Penalty)
        is_yellow_phase = (self.last_action != -1 and action != self.last_action)

        if is_yellow_phase:
            cars_cleared = 0
        else:
            cars_cleared = int(min(self.lanes[action], self.clear_rate))
            self.lanes[action] -= cars_cleared

        self.last_action = action

        # 2. Stochastic arrival of new cars in each lane
        for i in range(self.num_lanes):
            if random.random() < self.arrival_prob:
                self.lanes[i] = min(self.lanes[i] + 1, self.max_cars_per_lane)

        # 3. Reward normalized to 0.0–1.0 (1.0 = empty, 0.0 = all full)
        total_cars = int(np.sum(self.lanes))
        reward = round(1.0 - (total_cars / self.max_total_cars), 4)

        self.total_steps += 1
        done = self.total_steps >= self.max_steps

        info = {
            "cars_cleared": cars_cleared,
            "difficulty": self.difficulty,
            "total_steps": self.total_steps,
            "is_yellow_phase": is_yellow_phase,
            "total_cars": total_cars,
        }

        return self.state(), reward, done, info

    # ---- Grader: evaluates a full episode and returns score 0.0–1.0 ----
    @staticmethod
    def grade(episode_rewards: list) -> float:
        """Returns average reward across the episode (0.0–1.0)."""
        if not episode_rewards:
            return 0.0
        return round(sum(episode_rewards) / len(episode_rewards), 4)


if __name__ == "__main__":
    for task in SmartTrafficEnv.TASKS:
        env = SmartTrafficEnv(difficulty=task)
        obs = env.reset()
        rewards = []
        done = False
        while not done:
            action = int(np.argmax(obs[:4]))
            obs, r, done, info = env.step(action)
            rewards.append(r)
        score = SmartTrafficEnv.grade(rewards)
        print(f"[{task.upper()}] Score: {score:.4f} (reward range 0-1)")
