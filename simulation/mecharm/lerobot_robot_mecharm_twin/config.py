from dataclasses import dataclass

from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("mecharm270_twin")
@dataclass(kw_only=True)
class MechArm270TwinConfig(RobotConfig):
    station_path: str | None = None
    show_viewer: bool = False
    seed: int = 0
    randomize: bool = False
    basket_contents: str | None = None
