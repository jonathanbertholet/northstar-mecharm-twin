"""Run an ACT checkpoint in the MechArm twin; no serial or physical camera access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import time

import av
import mujoco
import mujoco.viewer
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from mecharm_twin import MechArmTwin
from mecharm_twin.camera_view import StandingCameraDisplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="Local pretrained_model directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--station")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=60, help="Maximum simulated seconds")
    parser.add_argument("--wall-timeout", type=float, default=180)
    parser.add_argument("--device", choices=("mps", "cpu"))
    parser.add_argument("--hold-open", action="store_true", help="Keep the final scene paused until Q or window close")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.duration, args.wall_timeout)):
        parser.error("Durations must be positive and finite")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading ACT checkpoint on {device}: {args.policy}", flush=True)
    config = PreTrainedConfig.from_pretrained(args.policy)
    if not isinstance(config, ACTConfig):
        raise ValueError("This runner supports ACT checkpoints")
    if tuple(config.output_features["action"].shape) != (7,):
        raise ValueError("The MechArm twin requires six joint angles and one pump action")
    if set(config.image_features) != {"observation.images.standing_cam"}:
        raise ValueError("This scene provides only observation.images.standing_cam")
    config.device = device
    # All backbone weights are already in the trained checkpoint.
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(args.policy, config=config).to(device).eval()
    pre, post = make_pre_post_processors(
        config, pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy.reset()
    pre.reset()
    post.reset()
    twin = MechArmTwin(args.station, seed=args.seed)
    twin.reset(seed=args.seed, randomize=False, basket_contents="empty", show_tool_tag=True)
    keys = queue.SimpleQueue()
    paused = False
    status = "running"
    info = twin.info()
    total_reward = 0.0
    frames = 0
    started = time.monotonic()
    report = {"simulation_only": True, "policy": str(Path(args.policy).resolve()),
              "device": device, "seed": args.seed, "requested_sim_seconds": args.duration,
              "initial_joints_deg": twin.joint_degrees.tolist()}
    video = av.open(str(output / "standing_cam.mp4"), "w")
    stream = video.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = 640, 480, "yuv420p"
    stream.options = {"crf": "23", "preset": "veryfast"}
    log = (output / "trajectory.jsonl").open("w")
    try:
        with mujoco.viewer.launch_passive(twin.model, twin.data, key_callback=keys.put) as viewer:
            camera_display = StandingCameraDisplay(viewer, twin.camera_id)
            viewer.cam.lookat[:] = [-.124, -.067, .144]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = .79, 107, -31
            print("POLICY RUNNING — simulation only. P: pause | V: policy camera | Q: stop", flush=True)
            observation = twin.observation()
            while viewer.is_running() and status == "running":
                tick = time.monotonic()
                while not keys.empty():
                    code = keys.get()
                    key = chr(code).upper() if 0 <= code <= 0x10ffff else ""
                    if key in ("P", " "):
                        paused = not paused
                    elif key == "Q":
                        status = "stopped_by_user"
                    elif key == "V":
                        fixed = viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE if fixed else mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = twin.model.camera("standing_cam").id
                if time.monotonic() - started >= args.wall_timeout:
                    status = "wall_time_limit"
                if twin.data.time >= args.duration:
                    status = "simulation_time_limit"
                if status != "running":
                    break
                if not paused:
                    if twin.steps % 3 == 0:
                        rgb = observation["observation.images.standing_cam"]
                        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                        for packet in stream.encode(frame):
                            video.mux(packet)
                        if frames == 0:
                            from PIL import Image
                            Image.fromarray(rgb).save(output / "first_frame.png")
                        frames += 1
                    with torch.inference_mode():
                        batch = prepare_observation_for_inference(
                            observation.copy(), torch.device(device), "apple. pick 1", "mecharm270")
                        action = post(policy.select_action(pre(batch))).squeeze(0).cpu().numpy()
                    with viewer.lock():
                        observation, reward, terminated, truncated, info = twin.step(action)
                    total_reward += reward
                    row = {"step": twin.steps, "sim_seconds": info["time_seconds"],
                           "joint_degrees": twin.joint_degrees.tolist(), "action": action.tolist(),
                           "targets_deg": info["joint_targets_deg"], "pump": twin.pump,
                           "held": info["held_fruit"], "picked": info["picked"], "collected": info["collected"]}
                    log.write(json.dumps(row) + "\n")
                    if twin.steps % 60 == 0 or terminated:
                        log.flush()
                        print(json.dumps({"progress": row["sim_seconds"], "picked": info["picked"],
                                          "collected": info["collected"], "pump": twin.pump}), flush=True)
                    if terminated or truncated:
                        status = info.get("failure") or ("success" if info["is_success"] else "episode_ended")
                camera_display.update(observation["observation.images.standing_cam"] if camera_display.selected else None)
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "ACT POLICY / SIMULATION ONLY\n" + ("PAUSED" if paused else "POLICY RUNNING")
                    + f"  {twin.data.time:.1f}s\nPicked: {len(info['picked'])}  Collected: {len(info['collected'])}  Pump: {twin.pump}",
                    "P: pause   V: policy camera   Q: stop"))
                viewer.sync()
                time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
            if status == "running":
                status = "viewer_closed"
            from PIL import Image
            Image.fromarray(observation["observation.images.standing_cam"]).save(output / "last_frame.png")
            report.update(status=status, wall_seconds=time.monotonic() - started,
                          steps=twin.steps, reward=total_reward, final=info)
            (output / "result.json").write_text(json.dumps(report, indent=2))
            print("RESULT " + json.dumps(report), flush=True)
            for packet in stream.encode():
                video.mux(packet)
            video.close()
            log.close()
            while args.hold_open and viewer.is_running():
                if not keys.empty() and keys.get() in (ord("Q"), ord("q")):
                    break
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    f"ACT POLICY / FINISHED — {status}\nPicked: {len(info['picked'])}  Collected: {len(info['collected'])}",
                    "Final scene paused. Q: close"))
                viewer.sync()
                time.sleep(1 / 30)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}", final=info)
        (output / "result.json").write_text(json.dumps(report, indent=2))
        raise
    finally:
        if not log.closed:
            log.close()
        video.close()
        twin.close()


if __name__ == "__main__":
    main()
