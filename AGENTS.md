# Work with the Northstar digital twin

- Read the root README for setup and launch commands. Use the commands for the current machine’s operating system from the repository root.
- Set up dependencies with `uv sync --locked`. This uses Python 3.12 and a clone-local `.venv`. Use the optional extras in the simulation guide for Gymnasium, replay, or LeRobot only when requested.
- For a desktop viewer on macOS, use `uv run --no-sync mjpython`. Use `uv run --no-sync python` on Windows and Linux. For headless Linux, follow the rendering setup under Optional workflows in the README.
- Use `simulation/mecharm/view.py` for manual interaction and `simulation/mecharm/harvest.py` for the scripted harvest. Keep the workflow inside the simulation.
- The robot and station assets are part of the checkout. Use `data/` for generated scenes, scans, videos, local datasets, and checkpoints.
