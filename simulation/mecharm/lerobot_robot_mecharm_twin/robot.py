"""Let LeRobot's checkpoint processors drive MuJoCo through its normal rollout.

This module never imports the physical MechArm adapter or opens serial/cameras.
"""
from lerobot.robots.robot import Robot

from mecharm_twin import MechArmTwin
from mecharm_twin.camera_view import StandingCameraDisplay
from mecharm_twin.model import JOINT_KEYS
from .config import MechArm270TwinConfig


class MechArm270Twin(Robot):
    config_class = MechArm270TwinConfig
    name = "mecharm270_twin"

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.twin = None
        self.viewer = None
        self.camera_display = None

    @property
    def action_features(self):
        # LeRobot rollout selects *.pos; the seventh vector element remains the
        # dataset's pump. Same convention as the existing physical adapter.
        return dict.fromkeys([*JOINT_KEYS, "pump.pos"], float)

    @property
    def observation_features(self):
        return {**self.action_features, "standing_cam": (480, 640, 3)}

    @property
    def is_connected(self):
        return self.twin is not None

    @property
    def is_calibrated(self):
        # Device calibration is inapplicable to this simulated Robot. This does
        # not assert that the scene has been calibrated against the real setup.
        return True

    def calibrate(self):
        pass

    def configure(self):
        self._require_connected()

    def connect(self, calibrate=True):
        if self.is_connected:
            raise RuntimeError("Twin is already connected")
        try:
            self.twin = MechArmTwin(self.config.station_path, seed=self.config.seed)
            self.twin.reset(seed=self.config.seed, randomize=self.config.randomize,
                            basket_contents=self.config.basket_contents, show_tool_tag=True)
            if self.config.show_viewer:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.twin.model, self.twin.data)
                self.camera_display = StandingCameraDisplay(self.viewer, self.twin.camera_id)
        except Exception:
            self.disconnect()
            raise

    def _require_connected(self):
        if not self.is_connected:
            raise RuntimeError("Connect the simulated robot first")

    def get_observation(self):
        self._require_connected()
        observation = self.twin.observation()
        if self.camera_display is not None and self.viewer.is_running():
            rgb = observation["observation.images.standing_cam"]
            self.camera_display.update(rgb if self.camera_display.selected else None)
        return {**dict(zip(self.action_features, map(float, observation["observation.state"]), strict=True)),
                "standing_cam": observation["observation.images.standing_cam"]}

    def send_action(self, action):
        self._require_connected()
        if set(action) != set(self.action_features):
            raise ValueError("Expected joint1.pos…joint6.pos and pump.pos")
        values = [action[key] for key in self.action_features]
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise RuntimeError("Simulator window was closed")
            with self.viewer.lock():
                sent = self.twin.command(values)
                self.twin.advance()
            self.viewer.sync()
        else:
            sent = self.twin.command(values)
            self.twin.advance()
        return dict(zip(self.action_features, map(float, sent), strict=True))

    def disconnect(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
            self.camera_display = None
        if self.twin is not None:
            self.twin.close()
            self.twin = None
