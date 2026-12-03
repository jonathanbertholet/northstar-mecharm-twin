"""Native viewer or kinematic replay of local LeRobot v3 Parquet episodes."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

from mecharm_twin import MechArmTwin
from mecharm_twin.apple_detection import REFERENCE_MOUNTS, annotated_image, detect_apples
from mecharm_twin.camera_view import StandingCameraDisplay
from mecharm_twin.model import OUTPUT


def load_episode(root, episode):
    import pyarrow.dataset as ds
    files = sorted((Path(root) / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise ValueError("Expected a local LeRobot v3 dataset with data/chunk-*/*.parquet")
    table = ds.dataset([str(p) for p in files], format="parquet").to_table(
        columns=["observation.state", "timestamp", "frame_index"],
        filter=ds.field("episode_index") == episode).sort_by("frame_index")
    if not table.num_rows:
        raise ValueError(f"Episode {episode} is absent")
    return np.asarray(table["observation.state"].to_pylist(), dtype=float), np.asarray(table["timestamp"].to_pylist(), dtype=float).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true", help="Vary the reference layout for training practice")
    parser.add_argument("--basket-contents", choices=("empty", "sample", "photo"),
                        help="Default is empty in the reference scene and sampled with --randomize")
    parser.add_argument("--dataset-root")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive")
    twin = MechArmTwin(args.station, seed=args.seed)
    twin.reset(seed=args.seed, randomize=args.randomize, basket_contents=args.basket_contents,
               show_tool_tag=bool(args.dataset_root or args.randomize))
    keys = queue.SimpleQueue()
    paused = True
    replay = None
    index = 0
    if args.dataset_root:
        replay, timestamps = load_episode(args.dataset_root, args.episode)
        bad = ((replay[:, :6] < twin.limits[:, 0]) | (replay[:, :6] > twin.limits[:, 1])).any(axis=0)
        print("Kinematic replay; values outside adapter limits are retained:", [f"J{i + 1}" for i in np.flatnonzero(bad)], flush=True)
        twin.pose_recorded(replay[0])
    mount_centers = REFERENCE_MOUNTS if not args.station and not args.randomize else None
    scan_status = ""
    print("MECHARM270 SIMULATION / PHOTO RECONSTRUCTION\nP/Space: run/pause | R: reset | S: pump | V: standing camera/free view | F: next photo angle | A: scan apples\nNative Control sliders use radians. Replay moves only the robot; fruit motion was not recorded.\nNo physical robot connection.", flush=True)
    try:
        with mujoco.viewer.launch_passive(twin.model, twin.data, key_callback=keys.put) as viewer:
            camera_display = StandingCameraDisplay(viewer, twin.camera_id)
            viewer.cam.lookat[:] = [-.124, -.067, .144]
            viewer.cam.distance = .79
            viewer.cam.azimuth = 107
            viewer.cam.elevation = -31
            photo_views = list(reversed(twin.config.get("inspection_cameras", {})))
            photo_index = 0
            while viewer.is_running():
                started = time.monotonic()
                delay = 1 / 30
                scan_requested = False
                with viewer.lock():
                    while not keys.empty():
                        code = keys.get()
                        key = chr(code).upper() if 0 <= code <= 0x10ffff else ""
                        if key in ("P", " "):
                            paused = not paused
                        elif key == "S" and replay is None:
                            twin.pump = not twin.pump
                        elif key == "A":
                            scan_requested = True
                        elif key == "V":
                            fixed = viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED and viewer.cam.fixedcamid == twin.camera_id
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE if fixed else mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = twin.camera_id
                        elif key == "F" and photo_views:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = twin.model.camera(photo_views[photo_index]).id
                            photo_index = (photo_index + 1) % len(photo_views)
                        elif key == "R":
                            scan_status = ""
                            scan_requested = False
                            twin.reset(seed=args.seed, randomize=args.randomize, basket_contents=args.basket_contents,
                                       show_tool_tag=bool(args.dataset_root or args.randomize))
                            index = 0
                            if replay is not None:
                                twin.pose_recorded(replay[0])
                            paused = True
                    if replay is not None:
                        if not paused and index + 1 < len(replay):
                            delay = max(0.001, float(timestamps[index + 1] - timestamps[index]) / args.speed)
                            index += 1
                        twin.pose_recorded(replay[index])
                        twin.data.time = float(timestamps[index])
                        if index + 1 == len(replay):
                            paused = True
                    elif paused:
                        twin.pose_recorded(np.r_[np.degrees(twin.data.ctrl) - twin.offsets, float(twin.pump)])
                    else:
                        # Native sliders directly control the simulated position
                        # actuators; policy filtering belongs to command()/step().
                        twin.targets_deg = np.degrees(twin.data.ctrl) - twin.offsets
                        twin.advance()
                    show_camera = camera_display.selected
                    if scan_requested or show_camera:
                        rgb = twin.observation()["observation.images.standing_cam"]
                    if scan_requested:
                        scan_time = float(twin.data.time)
                camera_display.update(rgb if show_camera else None)
                if scan_requested:
                    detections = detect_apples(rgb, mount_centers=mount_centers)
                    labels = [f"{item['mount_id'] or '?'} {tuple(item['center_px'])}" for item in detections]
                    scan_status = f"\nScan at {scan_time:.1f}s: " + (", ".join(labels) or "no red apples visible")
                    folder = OUTPUT / "scans"
                    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                    report = {"camera": "standing_cam", "sim_seconds": scan_time, "apples": detections}
                    print(json.dumps(report), flush=True)
                    try:
                        folder.mkdir(parents=True, exist_ok=True)
                        annotated_image(rgb, detections).save(folder / f"{name}.png")
                        (folder / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
                    except OSError as error:
                        print(f"Could not save apple scan: {error}", flush=True)
                viewer.sync()
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "MECHARM270 / APPLE PICKING\n" + ("PAUSED" if paused else "RUNNING") + f"   Pump: {twin.pump}\nHeld: {twin.held['name'] if twin.held else 'none'}" + scan_status,
                    "APPROXIMATE PHYSICS\nP: pause   S: pump   R: reset   V: webcam/free   F: photos   A: scan apples"))
                time.sleep(max(0, delay - (time.monotonic() - started)))
    finally:
        twin.close()


if __name__ == "__main__":
    main()
