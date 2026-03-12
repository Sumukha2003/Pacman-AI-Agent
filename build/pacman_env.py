import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PacmanEnv(gym.Env):
    """
    Pacman Reinforcement Learning Environment

    Observation Space:
    ----------------------------------------------------
    [ flattened_pellet_grid ,
      pacman_x, pacman_y,
      ghost1_x, ghost1_y,
      ghost2_x, ghost2_y,
      ghost3_x, ghost3_y,
      ghost4_x, ghost4_y ]

    Action Space:
    ----------------------------------------------------
    0 = UP
    1 = DOWN
    2 = LEFT
    3 = RIGHT
    """

    metadata = {"render_modes": ["none"]}

    def __init__(self, grid_lines):
        super().__init__()

        # ---------------------------------------
        # Normalize grid input
        # ---------------------------------------
        if isinstance(grid_lines[0], str):
            self.grid = [list(row.rstrip()) for row in grid_lines if row.strip()]
        else:
            self.grid = grid_lines

        self.height = len(self.grid)
        self.width = len(self.grid[0])

        # ---------------------------------------
        # Action space (Up, Down, Left, Right)
        # ---------------------------------------
        self.action_space = spaces.Discrete(4)

        # ---------------------------------------
        # Observation space
        # ---------------------------------------
        self.pellet_count = self.height * self.width
        self.obs_len = self.pellet_count + 10

        self.observation_space = spaces.Box(
            low=0,
            high=max(self.width, self.height),
            shape=(self.obs_len,),
            dtype=np.float32
        )

        # ---------------------------------------
        # Initialize environment
        # ---------------------------------------
        self.reset()

    # =========================================================
    # RESET
    # =========================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.done = False
        self.score = 0
        self.steps = 0

        self.pellets = np.zeros((self.height, self.width), dtype=np.float32)
        self.walls = set()

        self.ghosts = []
        self.pacman_pos = None

        for y in range(self.height):
            for x in range(self.width):
                cell = self.grid[y][x]
                if cell == "#":
                    self.walls.add((x, y))
                elif cell == ".":
                    self.pellets[y, x] = 1
                elif cell == "P":
                    self.pacman_pos = [x, y]
                elif cell == "G":
                    self.ghosts.append([x, y])

        # Ensure exactly 4 ghosts
        while len(self.ghosts) < 4:
            self.ghosts.append(self.ghosts[0][:])

        return self._get_obs(), {}

    # =========================================================
    # STEP
    # =========================================================
    def step(self, action):
        if self.done:
            return self._get_obs(), 0.0, True, False, {}

        self.steps += 1
        reward = -0.1  # time penalty

        # ---------------------------------------
        # Move Pacman
        # ---------------------------------------
        dx, dy = self._action_to_dir(action)
        nx = self.pacman_pos[0] + dx
        ny = self.pacman_pos[1] + dy

        if (nx, ny) not in self.walls:
            self.pacman_pos = [nx, ny]

        # ---------------------------------------
        # Eat pellet
        # ---------------------------------------
        if self.pellets[self.pacman_pos[1], self.pacman_pos[0]] == 1:
            self.pellets[self.pacman_pos[1], self.pacman_pos[0]] = 0
            reward += 10
            self.score += 10

        # ---------------------------------------
        # Move ghosts (random)
        # ---------------------------------------
        for ghost in self.ghosts:
            gx, gy = ghost
            moves = [(0, -1), (0, 1), (-1, 0), (1, 0)]
            np.random.shuffle(moves)

            for dx, dy in moves:
                nx, ny = gx + dx, gy + dy
                if (nx, ny) not in self.walls:
                    ghost[0], ghost[1] = nx, ny
                    break

        # ---------------------------------------
        # Collision check
        # ---------------------------------------
        for ghost in self.ghosts:
            if ghost[0] == self.pacman_pos[0] and ghost[1] == self.pacman_pos[1]:
                reward -= 100
                self.done = True

        # ---------------------------------------
        # Win condition
        # ---------------------------------------
        if np.sum(self.pellets) == 0:
            reward += 200
            self.done = True

        truncated = self.steps > 500

        return self._get_obs(), reward, self.done, truncated, {}

    # =========================================================
    # OBSERVATION
    # =========================================================
    def _get_obs(self):
        pellet_flat = self.pellets.flatten()

        obs = np.concatenate([
            pellet_flat,
            np.array(self.pacman_pos, dtype=np.float32),
            np.array(self.ghosts, dtype=np.float32).flatten()
        ])

        return obs

    # =========================================================
    # ACTION MAPPING
    # =========================================================
    def _action_to_dir(self, action):
        if action == 0:
            return (0, -1)   # UP
        if action == 1:
            return (0, 1)    # DOWN
        if action == 2:
            return (-1, 0)   # LEFT
        if action == 3:
            return (1, 0)    # RIGHT
        return (0, 0)
