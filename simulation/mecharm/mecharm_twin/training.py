"""Optional Gymnasium interface for synthetic harvesting episodes."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .environment import MechArmTwin


class HarvestEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, station_path=None, render_mode=None, seed=None):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or rgb_array")
        self.render_mode = render_mode
        self.twin = MechArmTwin(station_path, seed=seed)
        self.action_space = spaces.Box(np.r_[self.twin.limits[:, 0], 0].astype(np.float32), np.r_[self.twin.limits[:, 1], 1].astype(np.float32))
        self.observation_space = spaces.Dict({
            "observation.state": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
            "observation.images.standing_cam": spaces.Box(0, 255, shape=(480, 640, 3), dtype=np.uint8)
        })

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        info = self.twin.reset(seed=seed, randomize=(options or {}).get("randomize"),
                               basket_contents=(options or {}).get("basket_contents"),
                               show_tool_tag=(options or {}).get("show_tool_tag", True))
        return self.twin.observation(), info

    def step(self, action):
        return self.twin.step(action)

    def render(self):
        return self.twin.observation()["observation.images.standing_cam"]

    def close(self):
        self.twin.close()
