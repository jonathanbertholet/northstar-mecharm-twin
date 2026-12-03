"""Deterministic-step simulator and harvesting task. No hardware dependencies.

Observations use the dataset's units/order. The task mechanics, reward and
randomization are a training proxy, not identified real-world physics.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .camera import recorded_webcam_frame
from .photo_station import HOSE_SEGMENTS, hose_curve, scene_fruits
from .model import JOINT_NAMES, OUTPUT, build_scene, camera_axes, load_station


class TrackingLimitError(RuntimeError):
    """The simulated arm exceeded the physical adapter's tracking rule."""


class MechArmTwin:
    def __init__(self, station_path=None, *, output=OUTPUT, seed=None):
        self.config = load_station(station_path)
        self.camera_profile = self.config["camera"].get("image_profile", "raw")
        if self.camera_profile not in ("raw", "recorded_webcam"):
            raise ValueError("camera.image_profile must be raw or recorded_webcam")
        self.model = mujoco.MjModel.from_xml_path(str(build_scene(self.config, output)))
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.rng = np.random.default_rng(seed)
        self.joint_ids = [self._id("joint", name) for name in JOINT_NAMES]
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.vadr = self.model.jnt_dofadr[self.joint_ids]
        self.offsets = np.asarray(self.config["joint_zero_offsets_deg"])
        self.limits = np.asarray(self.config["joint_limits_deg"])
        self.tip_id = self._id("site", "suction_tip")
        self.probe_id = self._id("geom", "suction_probe")
        self.camera_id = self._id("camera", "standing_cam")
        self.tether = self.config.get("tether")
        if self.tether:
            start = len(self.tether["hose_return_m"])
            self.hose_sites = [self._id("site", f"hose_point_{i}") for i in range(start, start + HOSE_SEGMENTS)]
            self.hose_fitting = self._id("site", "hose_fitting")
        self.fruits = []
        for definition in scene_fruits(self.config):
            name = definition["name"]
            body_id = self._id("body", name)
            joint_id = self._id("joint", f"{name}_free")
            self.fruits.append({**definition, "body_id": body_id,
                "qadr": int(self.model.jnt_qposadr[joint_id]),
                "vadr": int(self.model.jnt_dofadr[joint_id]),
                "stem_id": self._id("equality", f"stem_{name}"),
                "grip_id": self._id("equality", f"grip_{name}"),
                "anchor_id": self._id("site", f"{name}_anchor"),
                "grip_site_id": self._id("site", f"{name}_grip"),
                "surface_id": self._id("geom", f"{name}_surface"),
                "geom_ids": np.flatnonzero(self.model.geom_bodyid == body_id)})
        self.basket_ids = {b["name"]: self._id("body", f"basket_{b['name']}") for b in self.config["baskets"]}
        self.target_basket = next(b for b in self.config["baskets"] if b["name"] == self.config["target_basket"])
        mutable_arrays = ("body_pos", "body_mass", "body_inertia", "geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_friction", "geom_rbound", "geom_aabb", "site_pos", "site_quat", "cam_pos", "cam_quat", "cam_fovy", "light_diffuse", "actuator_gainprm", "actuator_biasprm")
        self.defaults = {name: getattr(self.model, name).copy() for name in mutable_arrays}
        self.reset(seed=seed, randomize=False)

    def _id(self, kind, name):
        objtype = getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}")
        result = mujoco.mj_name2id(self.model, objtype, name)
        if result < 0:
            raise ValueError(f"Missing {kind}: {name}")
        return result

    def _update_hose(self):
        if self.tether:
            curve = hose_curve(self.tether["low_point_m"], self.data.site_xpos[self.hose_fitting])[:-1]
            self.model.site_pos[self.hose_sites] = curve
            self.data.site_xpos[self.hose_sites] = curve
            mujoco.mj_tendon(self.model, self.data)

    @property
    def joint_degrees(self):
        return np.degrees(self.data.qpos[self.qadr]) - self.offsets

    def _randomize(self):
        r = self.config["randomization"]
        for fruit in self.fruits:
            scale = self.rng.uniform(*r["fruit_scale_range"])
            mass_scale = self.rng.uniform(*r["mass_scale_range"])
            ids, body = fruit["geom_ids"], fruit["body_id"]
            self.model.geom_size[ids] *= scale
            self.model.geom_pos[ids] *= scale
            self.model.geom_rbound[ids] *= scale
            self.model.geom_aabb[ids] *= scale
            self.model.body_mass[body] *= mass_scale
            self.model.body_inertia[body] *= mass_scale * scale ** 2
            self.model.geom_friction[ids] *= self.rng.uniform(*r["friction_scale_range"])
            self.model.geom_rgba[ids, :3] = np.clip(self.model.geom_rgba[ids, :3] + self.rng.uniform(-r["color_jitter"], r["color_jitter"], 3), 0, 1)
        for basket in self.config["baskets"]:
            self.model.body_pos[self.basket_ids[basket["name"]], :2] += self.rng.uniform(-r["basket_position_jitter_m"], r["basket_position_jitter_m"], 2)
        gain = self.rng.uniform(*r["gain_scale_range"])
        self.model.actuator_gainprm[:, 0] *= gain
        self.model.actuator_biasprm[:, 1] *= gain
        self.model.light_diffuse[:] = np.clip(self.model.light_diffuse * self.rng.uniform(*r["light_scale_range"]), 0, 1)
        self.model.cam_pos[self.camera_id] += self.rng.uniform(-r["camera_position_jitter_m"], r["camera_position_jitter_m"], 3)
        axes = camera_axes(self.model.cam_pos[self.camera_id], self.config["camera"]["look_at_m"], self.config["camera"].get("up_world", [0,0,1]))
        rotation = np.column_stack([axes[:3], axes[3:], np.cross(axes[:3], axes[3:])])
        mujoco.mju_mat2Quat(self.model.cam_quat[self.camera_id], rotation.ravel())
        if self.config["camera"]["intrinsics_fx_fy_cx_cy"] is None:
            self.model.cam_fovy[self.camera_id] += self.rng.uniform(-r["camera_fovy_jitter_deg"], r["camera_fovy_jitter_deg"])

    def reset(self, *, seed=None, randomize=None, basket_contents=None, show_tool_tag=None):
        """Reset an episode without rendering; request observation() when needed."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for name, value in self.defaults.items():
            getattr(self.model, name)[:] = value
        randomize = self.config["randomization"]["enabled"] if randomize is None else randomize
        if basket_contents is None:
            basket_contents = "sample" if randomize else "empty"
        if basket_contents not in ("empty", "photo", "sample"):
            raise ValueError("basket_contents must be empty, photo or sample")
        if randomize:
            self._randomize()
        if self.config.get("tool_tag"):
            visible = randomize if show_tool_tag is None else show_tool_tag
            self.model.geom_rgba[self._id("geom", "tool_fiducial"), 3] = float(visible)
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        # Contact sets the grip site in fruit-local coordinates. MuJoCo otherwise
        # optimizes an initially identity site into the body frame and ignores
        # its runtime position, creating an artificial impulse at attachment.
        for fruit in self.fruits:
            self.model.site_sameframe[fruit["grip_site_id"]] = 0
        self.preloaded = set()
        self.pump = False
        self.held = None
        self.candidate = None
        self.seal_time = 0.0
        self.cooldown_until = 0.0
        self.last_command_time = -float("inf")
        self.steps = 0
        self.collected = set()
        self.rewarded_deposits = set()
        self.picked = set()
        self.settle_times = {f["name"]: 0.0 for f in self.fruits}
        initial = np.asarray(self.config["initial_joints_deg"], float)
        if initial.shape != (6,) or not np.isfinite(initial).all() or np.any(initial < self.limits[:, 0]) or np.any(initial > self.limits[:, 1]):
            raise ValueError("initial_joints_deg must be six values within adapter limits")
        self.targets_deg = initial.copy()
        self.data.qpos[self.qadr] = np.radians(initial + self.offsets)
        self.data.ctrl[:] = np.radians(initial + self.offsets)
        self.last_requested = np.r_[initial, 0.0]
        counts = {}
        settings = self.config.get("basket_contents", {})
        for example in settings.get("examples", []):
            basket_name = example["basket"]
            if basket_contents == "sample" and self.rng.random() < settings["probability_per_basket"]:
                counts[basket_name] = self.rng.integers(1, settings.get("max_per_basket", 1) + 1)
            else:
                counts[basket_name] = int(basket_contents == "photo" and basket_name == "red")
        for fruit in self.fruits:
            pos = np.asarray(fruit["position_m"], float).copy()
            if fruit.get("role") == "preload":
                count = counts[fruit["basket"]]
                if fruit["slot"] < count:
                    basket = next(b for b in self.config["baskets"] if b["name"] == fruit["basket"])
                    pos = self.model.body_pos[self.basket_ids[fruit["basket"]]].copy()
                    height = {"pear": 1.23, "apple": .94, "orange": 1}[fruit["kind"]]
                    pos[2] += basket["wall_m"] + height * fruit["radius_m"]
                    if basket_contents == "photo":
                        pos[:2] += [-.004, .012]
                    elif count == 2:
                        pos[1] += (2 * fruit["slot"] - 1) * basket["inner_half_size_m"][1] / 2
                    else:
                        pos[:2] += self.rng.uniform(-.003, .003, 2)
                    self.preloaded.add(fruit["name"])
                    self.data.eq_active[fruit["stem_id"]] = False
            elif randomize:
                jitter = self.config["randomization"]["fruit_position_jitter_m"]
                pos += self.rng.uniform(-jitter, jitter, 3)
            self.data.qpos[fruit["qadr"]:fruit["qadr"] + 7] = np.r_[pos, 1, 0, 0, 0]
            self.model.site_pos[fruit["anchor_id"]] = pos
            if self.config["tree"].get("style") == "printed_panel":
                continue
            # Move the branch endpoint with the fruit rather than leaving a gap.
            branch_id = self._id("geom", f"branch_{fruit['name']}")
            start = np.asarray(self.config["tree"]["position_m"]) + [0, 0, min(pos[2] + 0.04, self.config["tree"]["height_m"])]
            fruit_top = float(self.model.geom_size[fruit["surface_id"], 0]) * (1.6 if fruit["kind"] == "pear" else 1.0)
            end = pos + [0, 0, fruit_top + self.config["tree"]["branch_radius_m"]]
            vector = end - start
            self.model.geom_pos[branch_id] = (start + end) / 2 - self.config["tree"]["position_m"]
            self.model.geom_size[branch_id, 1] = np.linalg.norm(vector) / 2
            mujoco.mju_quatZ2Vec(self.model.geom_quat[branch_id], vector / np.linalg.norm(vector))
            self.model.geom_rbound[branch_id] = np.linalg.norm(vector) / 2 + self.config["tree"]["branch_radius_m"]
            self.model.geom_aabb[branch_id, 3:] = [self.config["tree"]["branch_radius_m"], self.config["tree"]["branch_radius_m"], self.model.geom_rbound[branch_id]]
        mujoco.mj_forward(self.model, self.data)
        self._update_hose()
        return self.info()

    def observation(self, *, images=True):
        observation = {"observation.state": np.r_[self.joint_degrees, float(self.pump)].astype(np.float32)}
        if images:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data, camera="standing_cam")
            rgb = self.renderer.render()
            observation["observation.images.standing_cam"] = (
                recorded_webcam_frame(rgb) if self.camera_profile == "recorded_webcam" else rgb.copy()
            )
        return observation

    def pose_recorded(self, state):
        """Kinematic replay keeps recorded values, including out-of-limit samples.

        It does not advance physics, claim grasp success or change joint limits.
        """
        state = self._action_array(state)
        violations = np.flatnonzero((state[:6] < self.limits[:, 0]) | (state[:6] > self.limits[:, 1]))
        self.data.qpos[self.qadr] = np.radians(state[:6] + self.offsets)
        self.data.qvel[self.vadr] = 0
        self.data.ctrl[:] = np.clip(self.data.qpos[self.qadr], *self.model.actuator_ctrlrange.T)
        self.targets_deg = state[:6].copy()
        self.pump = bool(state[6] >= 0.5)
        mujoco.mj_forward(self.model, self.data)
        self._update_hose()
        return [f"joint{i + 1}.pos" for i in violations]

    @staticmethod
    def _action_array(action):
        values = np.asarray(action, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Expected seven finite values: six absolute joint angles (degrees), then pump")
        return values

    def command(self, action):
        values = self._action_array(action)
        self.last_requested = values.copy()
        control = self.config["control"]
        measured = self.joint_degrees
        targets = np.clip(values[:6], *self.limits.T)
        if control["mode"] == "adapter":
            if np.max(np.abs(measured - self.targets_deg)) > control["tracking_limit_deg"]:
                raise TrackingLimitError("Simulated tracking error exceeds adapter limit; reset the episode")
            limit = control["max_relative_target_deg"]
            targets = np.clip(measured + np.clip(targets - measured, -limit, limit), *self.limits.T)
            due = self.data.time - self.last_command_time + 1e-9 >= control["command_interval_s"]
            changed = np.max(np.abs(targets - self.targets_deg)) >= control["deadband_deg"]
            if due and changed:
                self.targets_deg = targets
                self.last_command_time = self.data.time
        else:
            self.targets_deg = targets
        self.data.ctrl[:] = np.radians(self.targets_deg + self.offsets)
        if values[6] >= control["pump_on"]:
            self.pump = True
        elif values[6] <= control["pump_off"]:
            self.pump = False
        return np.r_[self.targets_deg, float(self.pump)]

    def _release(self):
        if self.held is not None:
            self.data.eq_active[self.held["grip_id"]] = False
        self.held = None
        self.candidate = None
        self.seal_time = 0.0

    def _suction(self):
        suction = self.config["suction"]
        if not self.pump:
            self._release()
            return
        if self.held is not None:
            rows = np.flatnonzero((self.data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (self.data.efc_id == self.held["grip_id"]))
            if len(rows) >= 3 and np.linalg.norm(self.data.efc_force[rows[:3]]) > suction["break_force_n"]:
                self._release()
                self.cooldown_until = self.data.time + 0.2
            return
        if self.data.time < self.cooldown_until:
            return
        tip = self.data.site_xpos[self.tip_id]
        tool_rotation = self.data.site_xmat[self.tip_id].reshape(3, 3)
        axis = tool_rotation @ np.asarray(suction["axis_in_pump_head"], float)
        axis /= np.linalg.norm(axis)
        candidate = None
        for fruit in self.fruits:
            if fruit.get("role") == "preload" and fruit["name"] not in self.preloaded:
                continue
            if self.model.body_mass[fruit["body_id"]] > suction["max_payload_kg"]:
                continue
            direction = self.data.xpos[fruit["body_id"]] - tip
            distance = np.linalg.norm(direction)
            if distance < 1e-8 or np.dot(axis, direction / distance) < np.cos(np.radians(suction["max_alignment_degrees"])):
                continue
            gap = mujoco.mj_geomDistance(self.model, self.data, self.probe_id, fruit["surface_id"], suction["capture_gap_m"] + 0.001, None)
            if gap <= suction["capture_gap_m"]:
                candidate = fruit
                break
        if candidate is None:
            self.candidate = None
            self.seal_time = 0.0
            return
        if self.candidate != candidate["name"]:
            self.candidate = candidate["name"]
            self.seal_time = 0.0
        self.seal_time += self.model.opt.timestep
        if self.seal_time < suction["seal_delay_s"]:
            return
        body = candidate["body_id"]
        rotation = self.data.xmat[body].reshape(3, 3)
        grip_site = candidate["grip_site_id"]
        self.model.site_pos[grip_site] = rotation.T @ (tip - self.data.xpos[body])
        mujoco.mju_mat2Quat(self.model.site_quat[grip_site], (rotation.T @ tool_rotation).ravel())
        self.data.eq_active[candidate["stem_id"]] = False
        self.data.eq_active[candidate["grip_id"]] = True
        self.held = candidate
        if candidate.get("role") != "preload":
            self.picked.add(candidate["name"])
        mujoco.mj_forward(self.model, self.data)

    def advance(self):
        end_time = (self.steps + 1) / self.config["fps"]
        while self.data.time + 1e-10 < end_time:
            self._suction()
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        mujoco.mj_forward(self.model, self.data)
        self._update_hose()

    def _supported_fruit(self):
        """Find loose toys supported by the target crate floor, including stable stacks."""
        floor = self._id("geom", self.target_basket["name"] + "_floor")
        x, y, _ = self.target_basket["inner_half_size_m"]
        origin = self.data.xpos[self.basket_ids[self.target_basket["name"]]]
        candidates = set()
        for fruit in self.fruits:
            if self.data.eq_active[fruit["grip_id"]] or self.data.eq_active[fruit["stem_id"]]:
                continue
            center = self.data.xpos[fruit["body_id"]] - origin
            if abs(center[0]) < x and abs(center[1]) < y and center[2] > 0:
                candidates.add(fruit["surface_id"])
        edges = []
        for contact in self.data.contact:
            if contact.efc_address < 0 or abs(contact.frame[2]) < .25:
                continue
            low, high = map(int, contact.geom)
            if contact.frame[2] < 0:
                low, high = high, low
            if high in candidates and (low == floor or low in candidates):
                edges.append((low, high))
        supported = {floor}
        while True:
            added = {high for low, high in edges if low in supported} - supported
            if not added:
                return supported
            supported.update(added)

    def _inside_target(self, fruit, supported):
        center = self.data.xpos[fruit["body_id"]] - self.data.xpos[self.basket_ids[self.target_basket["name"]]]
        # For an oriented toy use its actual hull bounds in basket coordinates.
        if self.target_basket.get("style") == "slotted_crate":
            geom = fruit["surface_id"]
            mesh = self.model.geom_dataid[geom]
            start = self.model.mesh_vertadr[mesh]
            vertices = self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]
            points = (vertices @ self.data.geom_xmat[geom].reshape(3, 3).T
                      + self.data.geom_xpos[geom] - self.data.xpos[self.basket_ids[self.target_basket["name"]]])
            x, y, _ = self.target_basket["inner_half_size_m"]
            inside = np.all(np.abs(points[:, :2]) <= [x+.001,y+.001])
            return (inside and geom in supported
                    and np.linalg.norm(self.data.qvel[fruit["vadr"]:fruit["vadr"]+3]) < .08
                    and not self.data.eq_active[fruit["grip_id"]] and not self.data.eq_active[fruit["stem_id"]])
        radius = float(self.model.geom_size[fruit["surface_id"], 0])
        x, y, z = self.target_basket["inner_half_size_m"]
        velocity = np.linalg.norm(self.data.qvel[fruit["vadr"]:fruit["vadr"] + 3])
        return (abs(center[0]) + radius < x and abs(center[1]) + radius < y
                and self.target_basket["wall_m"] - 0.003 <= center[2] - radius
                and center[2] + radius < 2 * z + 0.005 and velocity < 0.08
                and not self.data.eq_active[fruit["grip_id"]] and not self.data.eq_active[fruit["stem_id"]])

    def step(self, action, *, images=True):
        previous_picked = self.picked.copy()
        try:
            self.command(action)
        except TrackingLimitError:
            self.pump = False
            self._release()
            info = {**self.info(), "is_success": False, "failure": "tracking_limit"}
            return self.observation(images=images), -10.0, True, False, info
        self.advance()
        reward = -0.01
        supported = self._supported_fruit() if self.target_basket.get("style") == "slotted_crate" else set()
        for fruit in self.fruits:
            if fruit.get("role") == "preload":
                continue
            name = fruit["name"]
            if name in self.picked - previous_picked:
                reward += 2.0 if fruit["kind"] == "apple" else -10.0
            self.settle_times[name] = self.settle_times[name] + 1 / self.config["fps"] if self._inside_target(fruit, supported) else 0.0
            if self.settle_times[name] >= 0.3 and name not in self.rewarded_deposits:
                self.rewarded_deposits.add(name)
                reward += 10.0 if fruit["kind"] == "apple" else -10.0
        target_names = {f["name"] for f in self.config["fruits"] if f["kind"] == "apple"}
        # Recompute occupancy: removing a previously deposited apple revokes success.
        self.collected = {f["name"] for f in self.fruits if self.settle_times[f["name"]] >= 0.3}
        for contact in self.data.contact:
            bits = self.model.geom_contype[[contact.geom1, contact.geom2]]
            if 1 in bits and 2 in bits:
                reward -= 0.02
        wrong_pick = any(f["kind"] != "apple" and f["name"] in self.picked for f in self.fruits)
        terminated = target_names.issubset(self.collected) or wrong_pick
        truncated = self.steps >= round(self.config["episode_seconds"] * self.config["fps"])
        return self.observation(images=images), reward, terminated, truncated, self.info()

    def info(self):
        success = all(f["name"] in self.collected if f["kind"] == "apple" else f["name"] not in self.picked for f in self.config["fruits"])
        return {"simulation_only": True, "calibration_status": self.config["calibration_status"], "is_success": success,
                "preloaded": sorted(self.preloaded), "time_seconds": float(self.data.time), "held_fruit": self.held["name"] if self.held else None,
                "picked": sorted(self.picked), "collected": sorted(self.collected),
                "joint_targets_deg": self.targets_deg.tolist(),
                "fruit_positions_m": {f["name"]: self.data.xpos[f["body_id"]].tolist() for f in self.fruits if f.get("role") != "preload" or f["name"] in self.preloaded}}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
