"""Run `ipython -i -m hyperlux.examples.articulation_spy`, then edit the mechanism inside the ProcTHOR house:

renderer.set_pose(mechanism_handle, hyperlux.Pose(base), coordinates=[0.8, 0.3])
second = renderer.spawn(0, mechanism_asset, hyperlux.Pose(hyperlux.make_transform(position=(-2.97, -4.42, 2.3))))

import time, math
for i in range(1000):
    renderer.set_pose(mechanism_handle, hyperlux.Pose(base), coordinates=[math.sin(i/200*math.pi)*0.5, math.sin(i/200*math.pi)*0.5-0.5])
    renderer.update()
    if not spy.update():
        break
    time.sleep(0.01)

renderer.despawn(second)
spy.close()
"""
import hyperlux

# Create Mechanism
rod = hyperlux.primitives.box(size=(0.12, 1.6, 0.12), color=(1, 0.2, 0))
cube = hyperlux.primitives.box(size=(0.3, 0.3, 0.3), color=(0, 0.8, 1))
mechanism = hyperlux.ObjectAssembly()
hinge = mechanism.add_part(rod, hyperlux.make_transform())
block = mechanism.add_part(cube, hyperlux.make_transform(position=(0, 0.5, 0)), parent=hinge)
mechanism.set_joint(hinge, "revolute", axis=(1, 0, 0), coordinate=0)
mechanism.set_joint(block, "prismatic", axis=(0, 1, 0), coordinate=1)

# Create Asset Pool, Scene and Renderer
pool = hyperlux.AssetPool()
mechanism_asset = pool.add_assembly(mechanism)
scene = hyperlux.load_scene(hyperlux.datasets.procthor.Train200()["ProcTHOR-Train-1"].reference, fidelity="veryhigh")
renderer = hyperlux.HyperLux(width=256, height=256, spy_width=1920, spy_height=1080, fidelity="veryhigh", num_probes=0,
                           num_overlays=1, max_overlay_instances=8, max_overlays_per_camera=1)
renderer.init(scene, asset_pool=pool)

# Spawn Mechansim and Attach Camera
base = hyperlux.make_transform(position=(-2.97, -4.42, 1.3))
mechanism_handle = renderer.spawn(0, mechanism_asset, hyperlux.Pose(base)) # first argument is overlay id
renderer.attach(0, 0) # attach first camera to first overlay
renderer.set_cameras([renderer.camera(position=(-0.97, -4.42, 1.3), look_at=(-1.97, -4.42, 1.3))])

spy = renderer.spy(interactive=True)
