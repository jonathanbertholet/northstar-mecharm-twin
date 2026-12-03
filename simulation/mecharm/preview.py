"""Render the reconstructed station from inspection and policy viewpoints."""
import mujoco
from PIL import Image
from mecharm_twin import MechArmTwin
from mecharm_twin.model import OUTPUT


if __name__ == "__main__":
    twin = MechArmTwin(seed=0)
    twin.reset(seed=0, randomize=False)
    twin.model.vis.global_.offwidth = 1280
    twin.model.vis.global_.offheight = 960
    camera = mujoco.MjvCamera()
    views = [
        ("overview_reverse", [-.112,-.052,.135], .80, 90, -15),
        ("overview", [-.124,-.067,.144], .79, 107, -31),
        ("station_front", [-.012,-.025,.126], .44, 99, -10),
        ("station_overhead", [-.014,-.040,.085], .48, 90, -80),
    ]
    with mujoco.Renderer(twin.model, height=960, width=1280) as renderer:
        for name, target, distance, azimuth, elevation in views:
            camera.lookat[:] = target
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            renderer.update_scene(twin.data, camera=camera)
            Image.fromarray(renderer.render()).save(OUTPUT / f"{name}.png")
        for name in twin.config.get("inspection_cameras", {}):
            twin.reset(seed=0, randomize=False, basket_contents="photo" if name.startswith("phone_") else "empty")
            renderer.update_scene(twin.data, camera=name)
            Image.fromarray(renderer.render()).save(OUTPUT / f"{name}.png")
    twin.reset(seed=0, randomize=False, basket_contents="empty")
    Image.fromarray(twin.observation()["observation.images.standing_cam"]).save(OUTPUT / "standing_cam.png")
    twin.close()
