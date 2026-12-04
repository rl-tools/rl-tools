"""A spinning hinge and a block sliding along it: joint coordinates are interpolated across the
shutter before the kinematics, so the hinge keeps its full revolutions in the motion blur.
Run with python -m hyperlux.examples.articulation; writes articulation.gif.
"""
import imageio.v2 as imageio
import numpy as np

import hyperlux
from hyperlux.camera import CameraSpec, Depth, RGB


def rectangle(half_y, half_z, color):
    vertices = np.array([[0, -half_y, -half_z], [0, half_y, -half_z],
                         [0, half_y, half_z], [0, -half_y, half_z]], dtype=np.float32)
    obj = hyperlux.Object()
    obj.add_mesh(hyperlux.Mesh(vertices, np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32), color=color))
    return obj


def main():
    identity = hyperlux.make_transform()
    mechanism = hyperlux.ObjectAssembly()
    hinge = mechanism.add_part(rectangle(0.8, 0.08, (1, 0.2, 0)), identity)
    block = mechanism.add_part(rectangle(0.15, 0.15, (0, 0.8, 1)), hyperlux.make_transform(position=(0, 0.5, 0)), parent=hinge)
    mechanism.set_joint(hinge, "revolute", axis=(1, 0, 0), coordinate=0)
    mechanism.set_joint(block, "prismatic", axis=(0, 1, 0), coordinate=1)
    pool = hyperlux.AssetPool()
    mechanism_asset = pool.add_assembly(mechanism)
    scene = hyperlux.Scene()
    scene.add_object(rectangle(10, 10, (0.1, 0.1, 0.1)), hyperlux.make_transform(position=(8, 0, 0)))
    renderer = hyperlux.HyperLux(width=128, height=128, fidelity="low", cameras=(CameraSpec("front", (RGB("rgba8"),)),),
                               num_probes=0, num_overlays=1, max_overlay_instances=2,
                               max_overlays_per_camera=1, motion_blur_samples=8,
                               dynamic_motion_blur=True)
    renderer.init(scene, asset_pool=pool)
    renderer.attach(0, 0)
    base = hyperlux.make_transform(position=(3, 0, 0))
    mechanism_handle = renderer.spawn(0, mechanism_asset, hyperlux.Pose(base))
    renderer.set_cameras(renderer.camera(position=(0, 0, 0), look_at=(1, 0, 0))[None])
    frames = []
    for frame in range(90):
        time_open, time_close = frame / 30, (frame + 0.75) / 30
        coordinates_open = [12 * time_open, 0.3 * np.sin(4 * time_open)]
        coordinates_close = [12 * time_close, 0.3 * np.sin(4 * time_close)]
        renderer.set_pose(mechanism_handle, hyperlux.Pose(base), hyperlux.Pose(base), coordinates=coordinates_open, coordinates_close=coordinates_close)
        renderer.update()
        renderer.render()
        frames.append(renderer.outputs[RGB("rgba8")].read()[0, ..., :3])
    imageio.mimsave("articulation.gif", frames, duration=1000 / 30, loop=0)


if __name__ == "__main__":
    main()
