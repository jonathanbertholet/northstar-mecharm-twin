"""LeRobot plugin registration for simulation only."""
from .config import MechArm270TwinConfig
from .robot import MechArm270Twin

__all__ = ["MechArm270Twin", "MechArm270TwinConfig"]
