"""Suction-tip inverse kinematics shared by the picker and dataset expert."""
import mujoco
import numpy as np


class Miss(Exception):
    """The simulated arm could not complete a planned motion."""


def unit(vector):
    return np.asarray(vector) / np.linalg.norm(vector)


class SuctionIK:
    def __init__(self, twin, rng):
        self.t = twin
        self.rng = rng
        self.kin = mujoco.MjData(twin.model)
        self.kin.qpos[:] = twin.data.qpos
        self.position_jacobian = np.zeros((3, twin.model.nv))
        self.angular_jacobian = self.position_jacobian.copy()
        self.qmin, self.qmax = np.radians(twin.limits).T
        self.axis_local = np.array(twin.config["suction"]["axis_in_pump_head"])

    def ik(self, point, axis, q0, *, restart=False, held_offset=None):
        """Solve for the cup tip and suction axis; rotation about that axis is free."""
        twin, data = self.t, self.kin
        starts = [np.asarray(q0)]
        if restart:
            starts.extend(np.radians([[-40, 20, -90, 0, 50, 0], [0, 50, -80, 10, 60, 0]]))
            starts.extend(self.rng.uniform(self.qmin * .86, self.qmax * .86) for _ in range(10))
        best_error = float("inf")
        best_pose = None
        # During transport the held center is the controlled point. Let the
        # wrist turn while maintaining a weak preference for a clear tool angle.
        axis_weight = .057 if held_offset is None else .003
        damping = np.eye(6) * .000014
        for start in starts:
            q = start.copy()
            for _ in range(115):
                data.qpos[twin.qadr] = q
                mujoco.mj_kinematics(twin.model, data)
                mujoco.mj_comPos(twin.model, data)
                tip_axis = data.site_xmat[twin.tip_id].reshape(3, 3) @ self.axis_local
                center = data.site_xpos[twin.tip_id]
                if held_offset is not None:
                    center = center + data.site_xmat[twin.tip_id].reshape(3, 3) @ held_offset
                delta = point - center
                residual = np.r_[delta, axis_weight * (axis - tip_axis)]
                error = np.linalg.norm(residual)
                if error < best_error:
                    best_error, best_pose = error, q.copy()
                if np.linalg.norm(delta) < .00065 and (held_offset is not None or np.linalg.norm(axis - tip_axis) < .023):
                    return q
                mujoco.mj_jac(twin.model, data, self.position_jacobian, self.angular_jacobian,
                              center, twin.model.site_bodyid[twin.tip_id])
                axis_jacobian = np.cross(self.angular_jacobian[:, twin.vadr].T, tip_axis).T
                jacobian = np.vstack([self.position_jacobian[:, twin.vadr], axis_weight * axis_jacobian])
                free = np.ones(len(q), dtype=bool)
                step = np.zeros_like(q)
                # Re-solve with saturated joints fixed; simply clipping a
                # blocked wrist step can prevent the elbow from making progress.
                for _ in range(len(q)):
                    reduced = jacobian[:, free]
                    step[free] = reduced.T @ np.linalg.solve(reduced @ reduced.T + damping, residual)
                    blocked = free & (((q <= self.qmin + .0031) & (step < 0))
                                      | ((q >= self.qmax - .0031) & (step > 0)))
                    if not np.any(blocked):
                        break
                    free[blocked] = False
                    step[blocked] = 0
                q = np.clip(q + np.clip(step, -.12, .12), self.qmin + .003, self.qmax - .003)
        if best_error < .003:
            return best_pose
        coords = np.round(1000 * np.asarray(point)).astype(int).tolist()
        raise Miss(f"unreachable waypoint at {coords} mm ({best_error*1000:.0f} mm weighted residual)")
