import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np

class BaseEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 6}

    def __init__(self, max_steps=100, render_mode=None, *, size=7):
        # at least 3x3: leaves room for the start, diamond, lava, and a safe route
        if isinstance(size, bool) or not isinstance(size, int) or size < 3:
            raise ValueError("size must be an integer >= 3")

        # validate max_steps and render_mode
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("unsupported render mode")
        self.render_mode = render_mode
        self.agent_name = "Agent"
        self.max_steps = max_steps

        self.size = size
        self.action_space = spaces.Discrete(4) # up, right, down, left
        self.observation_space = spaces.MultiDiscrete([self.size * self.size] * 4) # agent, diamond, lava1, lava2
        self.window = None
        self.clock = None
        self.done = True

    def _observation(self):
        """ Return a tuple of cell indices: (agent, diamond, lava1, lava2). """
        cells = [(self.row, self.col), self.diamond, *sorted(self.lava)]
        return np.array([row * self.size + col for row, col in cells], dtype=np.int64)

    def _randomize_layout(self):
        """ Generate layout, 1 random diamond, 2 random lava, and safe path from start to diamond(s). """
        start = (1, 1)
        cells = []

        # build base array of cells excluding spawn cell
        for row in range(self.size):
            for col in range(self.size):
                if (row, col) != start:
                    cells.append((row, col))

        # 1 random diamond cell
        self.diamond = cells[int(self.np_random.integers(len(cells)))]

        # find safe path from start to diamond
        row, col = start
        safe_path = {start}
        while (row, col) != self.diamond:
            moves = []
            # get vertical move (closer to diamond)
            if row != self.diamond[0]:
                if row < self.diamond[0]:
                    moves.append((row + 1, col))
                else:
                    moves.append((row - 1, col))
            # get horizontal move (closer to diamond)
            if col != self.diamond[1]:
                if col < self.diamond[1]:
                    moves.append((row, col + 1))
                else:
                    moves.append((row, col - 1))
            # randomly choose vertical/horizontal move to add to safe path
            row, col = moves[int(self.np_random.integers(len(moves)))]
            safe_path.add((row, col))

        # 2 random lava cells, avoiding safe path
        available = [cell for cell in cells if cell not in safe_path]
        indices = self.np_random.choice(len(available), size=2, replace=False)
        self.lava = {available[int(i)] for i in indices}

    def _info(self):
        """ Return a dict of episode info: steps, success, died. """
        position = (self.row, self.col)
        return {"steps": self.steps, "success": position == self.diamond,
                "died": position in self.lava}

    def reset(self, *, seed=None, options=None):
        """ Reset the environment. """
        super().reset(seed=seed)
        self.row, self.col = 1, 1
        self._randomize_layout()
        self.steps = 0
        self.done = False
        if self.render_mode == "human":
            self.render()
        return self._observation(), self._info()

    def step(self, action):
        """ Take action and return (observation, reward, terminated, truncated, info). """
        # confirm episode not done and action is valid
        if self.done:
            raise RuntimeError("Call reset() before starting another episode")
        if not self.action_space.contains(action):
            raise ValueError("action must be 0, 1, 2, or 3")
        
        # update position based on action: 0=up, 1=right, 2=down, 3=left
        dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[action]
        self.row = min(self.size - 1, max(0, self.row + dr))
        self.col = min(self.size - 1, max(0, self.col + dc))

        # update steps, reward, terminated, truncated, done
        self.steps += 1
        info = self._info()
        reward = 10.0 if info["success"] else -10.0 if info["died"] else -0.1
        terminated = info["success"] or info["died"]
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated

        if self.render_mode == "human":
            self.render()

        return self._observation(), reward, terminated, truncated, info

    def render(self):
        """ Render the environment using Pygame (temp). """
        if self.render_mode is None:
            return None

        # setup canvas
        cell = 128
        canvas = pygame.Surface((self.size * cell, self.size * cell))
        canvas.fill((220, 225, 229))

        # draw lava (orange) and diamond (cyan)
        for row, col in self.lava:
            pygame.draw.rect(canvas, (239, 80, 24), (col * cell, row * cell, cell, cell))
        row, col = self.diamond
        pygame.draw.rect(canvas, (28, 205, 218), (col * cell, row * cell, cell, cell))

        # draw grid lines and agent
        for i in range(self.size + 1):
            pygame.draw.line(canvas, (173, 181, 187), (i * cell, 0), (i * cell, self.size * cell))
            pygame.draw.line(canvas, (173, 181, 187), (0, i * cell), (self.size * cell, i * cell))
        agent_rect = pygame.Rect(self.col * cell + 10, self.row * cell + 10, cell - 20, cell - 20)
        pygame.draw.rect(canvas, (26, 195, 78), agent_rect)
        pygame.draw.rect(canvas, (245, 245, 245), agent_rect, 2)

        # rbg mode: return canvas as a numpy array
        if self.render_mode == "rgb_array":
            return pygame.surfarray.array3d(canvas).transpose(1, 0, 2)

        # human mode: display canvas in a window
        if self.window is None:
            pygame.display.init()
            self.window = pygame.display.set_mode(canvas.get_size())
            self.clock = pygame.time.Clock()

        # handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt

        # update caption
        info = self._info()
        if self.done:
            status = "Diamond collected" if info["success"] else "Lava" if info["died"] else "Timeout"
        else:
            status = "Running"
        pygame.display.set_caption(f"Cave MVP | {self.agent_name} | Step {self.steps} | {status}")

        # display canvas
        self.window.blit(canvas, (0, 0))
        pygame.display.flip()

        # limit frame rate
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        """ Close the Pygame window """
        if self.window is not None:
            pygame.display.quit()
            self.window = None
            self.clock = None
