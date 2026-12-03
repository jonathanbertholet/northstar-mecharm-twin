# Northstar MechArm270 digital twin

A MuJoCo simulation of Northstar’s apple-picking station for the Benelux Robotics Hackathon. It includes the MechArm270, suction tool, fruit tree, baskets, standing camera, and a scripted demo that picks the apples and drops them in the red basket. The clone contains the URDF, robot meshes, and station textures. The viewer and harvest demo run locally without a physical robot, camera, dataset, or model checkpoint.

## Give this to your coding agent

> Read `AGENTS.md` and the setup section of `README.md`. Install the locked Python 3.12 environment for my operating system. Launch the interactive MechArm270 scene, then tell me how to run the apple-harvest demo. Use the simulator in this repository.

## 1. Install Git and uv

| Platform | Setup |
| --- | --- |
| Windows 10/11, x64 | In PowerShell, run `winget install --id Git.Git -e` and `winget install --id astral-sh.uv -e`. Reopen PowerShell when they finish. |
| macOS, Apple silicon | With Homebrew, run `brew install git uv`. Or use the official uv installer linked below. |
| Linux, x86-64 | On Ubuntu or Debian with a desktop session, run `sudo apt-get update` and `sudo apt-get install -y git libgl1 libglfw3`, then install uv using the instructions below. Other distributions need the equivalent OpenGL and GLFW libraries. |

These are the target platforms for the pinned Python and MuJoCo wheels. The viewer needs a graphical desktop with an OpenGL-capable driver. On Windows, use native PowerShell for the desktop viewer. [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/)

## 2. Clone and install

Accept the GitHub invitation and sign in with the invited account when Git prompts. Run these commands in PowerShell or a terminal.

```sh
git clone https://github.com/jonathanbertholet/northstar-mecharm-twin.git
cd northstar-mecharm-twin
uv sync --locked
```

`uv` can download Python 3.12 and creates an isolated `.venv` in the clone. The lockfile covers MuJoCo, NumPy, Pillow, and the FFmpeg runtime used to record the harvest. Package downloads need internet access during setup.

## 3. Open the twin or run the demo

Run commands from the repository root. The first launch converts the included robot meshes and builds the scene.

| Task | Windows and Linux | macOS |
| --- | --- | --- |
| Open interactive scene | `uv run --no-sync python simulation/mecharm/view.py` | `uv run --no-sync mjpython simulation/mecharm/view.py` |
| Watch the apple harvest | `uv run --no-sync python simulation/mecharm/harvest.py --viewer --seed 41` | `uv run --no-sync mjpython simulation/mecharm/harvest.py --viewer --seed 41` |

The interactive scene opens paused. Use **P** to run or pause physics, **S** to toggle suction, **V** to switch between the free view and standing camera, **A** to scan for apples, **F** to cycle the reference phone angles, and **R** to reset. Drag to orbit and scroll to zoom. Close the window to stop. On macOS, passive viewers use MuJoCo’s `mjpython` launcher. [MuJoCo Python viewer documentation](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)

The harvest starts automatically and leaves the final scene open. Seed 41 reproduces a particular fruit arrangement. Omit `--seed 41` for a new shuffle. Each run saves its camera scans, `harvest.mp4`, and `result.json` in a timestamped folder under `data/mecharm_twin/harvests/`.

## Optional workflows

- **Build the scene without opening a window.** Run `uv run --no-sync python simulation/mecharm/build.py`. Find the scene XML and asset provenance under `data/mecharm_twin/`.
- **Run a harvest without a window.** Run `uv run --no-sync python simulation/mecharm/harvest.py --seed 41`. On headless Ubuntu/Debian, install `libosmesa6` and prefix the command with `MUJOCO_GL=osmesa`. With a configured Linux EGL driver, use `MUJOCO_GL=egl`. [MuJoCo rendering backends](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/rendering.rst)
- **Gymnasium, recorded episode replay, or trained ACT playback.** See [simulation workflows](simulation/mecharm/README.md) for the corresponding extras and commands. The recorded dataset and checkpoint require separate access if their owners restrict them.

If the desktop viewer fails to create an OpenGL context, launch from a local graphical session with current graphics drivers. On a headless Linux machine use the offscreen setup above. For missing packages after updating the repository, run `uv sync --locked` again, with any extras you use.

## Share access

Under **Settings → Collaborators → Add people** in this repository, invite each teammate by GitHub username. Once they accept, send them this README or the agent prompt above. [GitHub collaborator instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)
