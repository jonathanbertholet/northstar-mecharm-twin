# Simulation workflows

Start with the [repository setup](../../README.md). Run the following commands from the repository root.

## Scene and station configuration

The scene starts with two apples, three pears, and three oranges on the tree and empty baskets. Add `--basket-contents photo` to the viewer command for the reference photo layout with an apple in the red basket. `--randomize --seed 12` gives a reproducible training layout. Copy [station.json](mecharm_twin/station.json) to a local file such as `data/station.local.json`, edit it, and pass `--station data/station.local.json` to the viewer to use it. Supply the entire station configuration.

Coordinates are metres in the mat frame. +X points along the baskets toward red, +Y points toward the tree, and +Z points upward. Configuration angles are degrees. Reported joint angle plus `joint_zero_offsets_deg` gives the model angle. The standing-camera observation is RGB at 640×480 in `observation.images.standing_cam`. The control interval is 1/30 simulated second.

The URDF and COLLADA meshes come from the MechArm270 assets in the organizers’ LeLab challenge bundle. Station geometry and the printed face use the team’s photo and video reconstruction. See the [photo fit](reference/photo_fit.json) and the [LeLab license supplied with the bundle](../../licenses/LeLab-LICENSE.txt).

The twin approximates servo response, link inertias, fruit attachment, suction, and camera optics. It estimates several placements from imagery. Robot-to-robot self-collisions are disabled. The scripted controller uses the simulated seal and contact state and nominal mount positions. Judge sim-to-real transfer against hardware measurements.

## Run harvest batches

```sh
uv run --no-sync python simulation/mecharm/harvest_batch.py --episodes 28 --seed 41
```

Each group of 28 covers every possible pair of apple mounts once while shuffling the other fruit. Summaries and scans go to `data/mecharm_twin/batches/`. Pass a prior run’s `summary.json` to `--exclude` to reserve fresh fruit layouts. This command renders standing-camera images and needs the desktop or headless Linux OpenGL setup from the README.

## Use the Gymnasium interface

```sh
uv sync --locked --extra training
```

Import `HarvestEnv` from `mecharm_twin.training` and use the standard Gymnasium reset/step API. The action vector contains six joint targets and a pump command. Reset seeds control scene sampling, and reset options select the initial basket contents. The adapter mode reproduces the local hardware adapter’s command limits and pacing. The direct mode accepts bounded absolute targets each tick. See [training.py](mecharm_twin/training.py) and [station.json](mecharm_twin/station.json).

## Replay a local LeRobot dataset episode

```sh
uv sync --locked --extra replay
uv run --no-sync python simulation/mecharm/view.py --dataset-root "path/to/dataset" --episode 0
```

On macOS use `mjpython` in the viewer command. Supply a local LeRobot v3 dataset clone with episode Parquet files under `data/chunk-*/`. Press **P** to play. The replay sets recorded joint angles kinematically, including out-of-range recorded values. Fruit remain in their starting positions. [Reference dataset](https://huggingface.co/datasets/jonathanb582/set_clean_20261203_131039)

## Run an ACT checkpoint

```sh
uv sync --locked --extra policy
uv run --no-sync python simulation/mecharm/rollout.py --policy "path/to/pretrained_model" --output data/act_sim_run --duration 60 --hold-open
```

On macOS use `mjpython` in the rollout command. The command accepts a local ACT checkpoint with the six-joint-plus-pump action vector and the standing-camera input. It applies the checkpoint’s own pre/post-processors, selects MPS where available and otherwise uses CPU. It writes the standing-camera video, trajectory and result under the chosen output folder. [Reference ACT checkpoint](https://huggingface.co/plukplay/act_set_clean_20261203)

LeRobot’s CLI also recognizes the simulation adapter type `mecharm270_twin` in this environment. With the policy extra installed, run:

```sh
uv run --no-sync lerobot-rollout --strategy.type=base --policy.path="path/to/pretrained_model" --robot.type=mecharm270_twin --robot.id=sim --robot.seed=42 --task="apple. pick 1" --fps=30 --duration=60
```

The LeRobot CLI command starts without a viewer and still renders camera observations. Keep the extras you want installed by supplying them together in the same `uv sync --locked` command, for example `uv sync --locked --extra training --extra replay`.
