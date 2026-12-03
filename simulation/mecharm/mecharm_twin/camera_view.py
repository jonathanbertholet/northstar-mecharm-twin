"""Display the actual policy observation in the native standing-camera view."""

import mujoco
import numpy as np
from PIL import Image, ImageOps


class StandingCameraDisplay:
    def __init__(self, viewer, camera_id):
        self.viewer = viewer
        self.camera_id = camera_id
        self.showing = False

    @property
    def selected(self):
        cam = self.viewer.cam
        return cam.type == mujoco.mjtCamera.mjCAMERA_FIXED and cam.fixedcamid == self.camera_id

    def update(self, rgb):
        if rgb is None:
            if self.showing:
                self.viewer.clear_images()
                self.showing = False
            return
        viewport = self.viewer.viewport
        if viewport is None or min(viewport.width, viewport.height) < 2:
            return
        # Native status text is drawn underneath image overlays at the bottom.
        footer = min(96, viewport.height // 5)
        size = (viewport.width, viewport.height - footer)
        image = ImageOps.pad(Image.fromarray(rgb), size, method=Image.Resampling.BILINEAR)
        rect = mujoco.MjrRect(viewport.left, viewport.bottom + footer, *size)
        self.viewer.set_images((rect, np.asarray(image)))
        self.showing = True
