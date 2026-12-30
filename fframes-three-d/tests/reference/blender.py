"""Makes the small shot of tests/blender.rs, exports it, and renders its frames with Cycles.

    blender -b --factory-startup --python-exit-code 1 -P tests/reference/blender.py -- DIR

DIR/shot is what `blender/export.py` writes, and DIR/<frame>.txt has the mean light of each block of
8 x 8 pixels. Copy both to tests/reference/blender.
"""

import math
import os
import runpy
import sys

import bpy
import numpy as np
from mathutils import Vector

folder = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
os.makedirs(folder, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene, context = bpy.context.scene, bpy.context
scene.frame_start, scene.frame_end = 1, 9
scene.render.resolution_x, scene.render.resolution_y = 256, 144


def look(name, **values):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    node = material.node_tree.nodes["Principled BSDF"]
    for key, value in values.items():
        node.inputs[key.replace("_", " ")].default_value = value
    return material


def wear(material):
    context.object.data.materials.append(material)
    return context.object


def key(owner, path, *pairs):
    for frame, value in pairs:
        setattr(owner, path, value)
        owner.keyframe_insert(path, frame=frame)


# A floor with an image that is turned and scaled.
image = bpy.data.images.new("tiles", 256, 256)
image.pixels = [c for y in range(256) for x in range(256)
                for c in ((0.8, 0.7, 0.5, 1) if (x // 64 + y // 128) % 2 else (0.15, 0.3, 0.4, 1))]
image.pack()
floor = look("floor", Roughness=0.6)
tree = floor.node_tree
nodes = [tree.nodes.new(f"ShaderNode{n}") for n in ("TexCoord", "Mapping", "TexImage")]
nodes[1].inputs["Scale"].default_value = (4, 3, 1)
nodes[1].inputs["Rotation"].default_value = (0, 0, 0.4)
nodes[1].inputs["Location"].default_value = (0.1, 0.3, 0)
nodes[2].image = image
tree.links.new(nodes[0].outputs["UV"], nodes[1].inputs[0])
tree.links.new(nodes[1].outputs[0], nodes[2].inputs[0])
tree.links.new(nodes[2].outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
bpy.ops.mesh.primitive_plane_add(size=8)
wear(floor)

# An arm that bends with two bones.
bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.15, depth=1.6, location=(-1.6, 0, 0.8))
arm = wear(look("arm", Base_Color=(0.7, 0.3, 0.2, 1), Roughness=0.4))
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.bisect(plane_co=(-1.6, 0, 0.8), plane_no=(0, 0, 1))
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.armature_add(location=(-1.6, 0, 0))
bones = context.object
bpy.ops.object.mode_set(mode="EDIT")
low = bones.data.edit_bones[0]
low.head, low.tail = (0, 0, 0), (0, 0, 0.8)
high = bones.data.edit_bones.new("high")
high.head, high.tail, high.parent = (0, 0, 0.8), (0, 0, 1.6), low
bpy.ops.object.mode_set(mode="OBJECT")
for name, part in (("Bone", lambda z: z <= 1e-3), ("high", lambda z: z >= -1e-3)):
    group = arm.vertex_groups.new(name=name)
    group.add([v.index for v in arm.data.vertices if part(v.co.z)], 1.0, "REPLACE")
arm.modifiers.new("bones", "ARMATURE").object = bones
bone = bones.pose.bones["high"]
bone.rotation_mode = "XYZ"
key(bone, "rotation_euler", (1, (0, 0, 0)), (9, (0, 0, -1.2)))

# A ball that changes its shape, with rounder edges in the final picture.
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.35, location=(-0.7, -0.3, 0.4))
ball = wear(look("wax", Base_Color=(0.8, 0.6, 0.2, 1), Metallic=0.0, Roughness=0.3, Coat_Weight=0.5))
bpy.ops.object.shade_smooth()
ball.shape_key_add(name="rest")
wide = ball.shape_key_add(name="wide")
for point in wide.data:
    point.co.x *= 1.7
    point.co.z *= 0.6
key(wide, "value", (1, 0.0), (9, 1.0))
ball.modifiers.new("round", "SUBSURF").render_levels = 1

# A box that waves without a simulation, and one that is only there at the end.
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.2, 0.5, 0.35))
box = wear(look("steel", Base_Color=(0.7, 0.7, 0.75, 1), Metallic=1, Roughness=0.25, Anisotropic=0.2))
twist = box.modifiers.new("twist", "SIMPLE_DEFORM")
twist.deform_axis = "Z"
key(twist, "angle", (1, 0.0), (9, 1.5))
bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.25, depth=0.6, location=(0.7, -0.9, 0.3))
cone = wear(look("late", Base_Color=(0.1, 0.6, 0.3, 1)))
key(cone, "hide_render", (1, True), (5, False))

# A box of rusty metal and a ball with bands of glass, made of nodes.


def ramp(tree, value, low, high, start, end):
    node = tree.nodes.new("ShaderNodeValToRGB")
    points = node.color_ramp.elements
    points[0].position, points[1].position = start, end
    points[0].color, points[1].color = (*low, 1), (*high, 1)
    tree.links.new(value, node.inputs[0])
    return node.outputs[0]


def waves(tree, kind, scale):
    place, node = tree.nodes.new("ShaderNodeTexCoord"), tree.nodes.new(kind)
    node.inputs["Scale"].default_value = scale
    tree.links.new(place.outputs["Object"], node.inputs["Vector"])
    return node.outputs


rust = look("rust")
tree, node = rust.node_tree, rust.node_tree.nodes["Principled BSDF"]
value = waves(tree, "ShaderNodeTexNoise", 4)[0]
tree.links.new(ramp(tree, value, (0.6, 0.6, 0.62), (0.3, 0.1, 0.03), 0.4, 0.6), node.inputs["Base Color"])
tree.links.new(ramp(tree, value, (1, 1, 1), (0, 0, 0), 0.4, 0.6), node.inputs["Metallic"])
tree.links.new(ramp(tree, value, (0.3,) * 3, (0.9,) * 3, 0.4, 0.6), node.inputs["Roughness"])
bend = tree.nodes.new("ShaderNodeBump")
bend.inputs["Distance"].default_value = 0.03
tree.links.new(waves(tree, "ShaderNodeTexNoise", 6)[0], bend.inputs["Height"])
tree.links.new(bend.outputs[0], node.inputs["Normal"])
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(-0.3, -1.3, 0.25), rotation=(0, 0, 0.6))
wear(rust)
bands = look("bands", Base_Color=(0.9, 0.5, 0.2, 1), Roughness=0.1)
tree, node = bands.node_tree, bands.node_tree.nodes["Principled BSDF"]
value = waves(tree, "ShaderNodeTexWave", 2)[1]
tree.links.new(ramp(tree, value, (0,) * 3, (1,) * 3, 0.4, 0.6), node.inputs["Transmission Weight"])
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.3, location=(0.4, -1.8, 0.3))
wear(bands)
bpy.ops.object.shade_smooth()

# A copied collection, and leaves that nodes scatter.
bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=8, major_radius=0.15, minor_radius=0.06, location=(0, 0, -9))
ring = wear(look("ring", Base_Color=(0.9, 0.2, 0.5, 1)))
shelf = bpy.data.collections.new("rings")
scene.collection.children.link(shelf)
scene.collection.objects.unlink(ring)
shelf.objects.link(ring)
ring.location = (0, 0, 0)
context.view_layer.layer_collection.children["rings"].exclude = True
for i in range(3):
    copy = bpy.data.objects.new(f"copy{i}", None)
    copy.instance_type, copy.instance_collection = "COLLECTION", shelf
    copy.location, copy.rotation_euler = (1.0 + 0.4 * i, -0.4, 0.2), (0.4 * i, 1.0, 0)
    scene.collection.objects.link(copy)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=1.4, location=(1.7, 0.9, 0.05))
bed = wear(floor)
group = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
new = lambda kind: group.nodes.new(kind)
start, finish = new("NodeGroupInput"), new("NodeGroupOutput")
leaf, place, both = new("GeometryNodeMeshCone"), new("GeometryNodeInstanceOnPoints"), new("GeometryNodeJoinGeometry")
paint = new("GeometryNodeSetMaterial")
paint.inputs["Material"].default_value = look("leaf", Base_Color=(0.2, 0.7, 0.1, 1))
leaf.inputs["Vertices"].default_value = 8
leaf.inputs["Radius Bottom"].default_value = 0.06
leaf.inputs["Depth"].default_value = 0.3
wire = group.links.new
wire(start.outputs[0], place.inputs["Points"])
wire(leaf.outputs["Mesh"], paint.inputs["Geometry"])
wire(paint.outputs[0], place.inputs["Instance"])
wire(place.outputs[0], both.inputs[0])
wire(start.outputs[0], both.inputs[0])
wire(both.outputs[0], finish.inputs[0])
bed.modifiers.new("scatter", "NODES").node_group = group

# A brush of hair curves, and particle hair on a ball that turns.


def hair_look(name, kind, **values):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.remove(tree.nodes["Principled BSDF"])
    node = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    node.model, node.parametrization = "CHIANG", kind
    for key, value in {**values, "Roughness": 0.35, "Radial_Roughness": 0.35}.items():
        node.inputs[key.replace("_", " ")].default_value = value
    tree.links.new(node.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return material


rng = np.random.default_rng(3)
brush = bpy.data.hair_curves.new("brush")
brush.add_curves([5] * 500)
roots = np.concatenate([rng.normal(0, 0.09, (500, 2)), np.zeros((500, 1))], axis=1)
part = np.linspace(0, 1, 5)[None, :, None]
points = roots[:, None] * (1 + part) + np.array([0, 0, 0.45]) * part
brush.position_data.foreach_set("vector", points.astype(np.float32).reshape(-1))
brush.points.foreach_set("radius", np.tile(0.006 * (1 - 0.7 * part[0, :, 0]), 500).astype(np.float32))
brush.materials.append(hair_look("straw", "COLOR", Color=(0.6, 0.4, 0.12, 1)))
tuft = bpy.data.objects.new("brush", brush)
tuft.location = (-1.1, -1.2, 0)
scene.collection.objects.link(tuft)
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.2, location=(1.15, -1.3, 0.4))
burr = wear(look("skin", Base_Color=(0.5, 0.3, 0.2, 1)))
burr.data.materials.append(hair_look("brown", "MELANIN", Melanin=0.55, Melanin_Redness=0.8))
bpy.ops.object.shade_smooth()
burr.modifiers.new("fur", "PARTICLE_SYSTEM")
fur = burr.particle_systems[0].settings
fur.type, fur.count, fur.hair_length, fur.material, fur.render_step = "HAIR", 500, 0.12, 2, 2
fur.root_radius, fur.tip_radius, fur.radius_scale, fur.use_close_tip = 1, 0.3, 0.01, False
key(burr, "rotation_euler", (1, (0, 0, 0)), (9, (0.5, 0.8, 0)))
scene.cycles_curves.shape, scene.cycles_curves.subdivisions = "THICK", 3

# A drop with other vertices in each frame, which knows its speed. It is behind the camera.
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -9, 0))
drop = context.object
drop.name = "drop"
group = bpy.data.node_groups.new("drop", "GeometryNodeTree")
group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
clock, more, up = (group.nodes.new(f"ShaderNodeMath" if i else "GeometryNodeInputSceneTime") for i in range(3))
more.operation, more.inputs[1].default_value = "ADD", 6
up.operation, up.inputs[1].default_value = "MULTIPLY", 0.1
ball_node, move, tell = (group.nodes.new(f"GeometryNode{n}") for n in ("MeshUVSphere", "Transform", "StoreNamedAttribute"))
shift = group.nodes.new("ShaderNodeCombineXYZ")
tell.data_type, tell.domain = "FLOAT_VECTOR", "POINT"
tell.inputs["Name"].default_value = "velocity"
next(i for i in tell.inputs if i.name == "Value" and i.enabled).default_value = (0, 0, 0.1 * 24)
wire = group.links.new
ball_node.inputs["Rings"].default_value = 6
wire(clock.outputs["Frame"], more.inputs[0])
wire(clock.outputs["Frame"], up.inputs[0])
wire(more.outputs[0], ball_node.inputs["Segments"])
wire(up.outputs[0], shift.inputs["Z"])
wire(ball_node.outputs["Mesh"], move.inputs["Geometry"])
wire(shift.outputs[0], move.inputs["Translation"])
wire(move.outputs[0], tell.inputs["Geometry"])
wire(tell.outputs[0], group.nodes.new("NodeGroupOutput").inputs[0])
drop.modifiers.new("drop", "NODES").node_group = group
drop.data.materials.append(look("water", Transmission_Weight=1, IOR=1.33))

# A hot cloud from a file.
import openvdb

size = 16
at = (np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), -1) + 0.5) / size * 2 - 1
near = np.clip(1 - np.linalg.norm(at, axis=-1), 0, 1).astype(np.float32)
grids = []
for name, cells in (("density", near * 8), ("temperature", np.clip(near * 2, 0, 1.4))):
    grid = openvdb.FloatGrid()
    grid.copyFromArray(cells.astype(np.float32))
    grid.name = name
    grid.transform = openvdb.createLinearTransform(voxelSize=0.05)
    grids.append(grid)
openvdb.write(os.path.join(folder, "puff.vdb"), grids=grids)
puff = bpy.data.volumes.new("puff")
puff.filepath = os.path.join(folder, "puff.vdb")
thing = bpy.data.objects.new("puff", puff)
thing.location = (0.5, 0.9, 0.5)
scene.collection.objects.link(thing)
hot = bpy.data.materials.new("hot")
hot.use_nodes = True
tree = hot.node_tree
tree.nodes.remove(tree.nodes["Principled BSDF"])
node = tree.nodes.new("ShaderNodeVolumePrincipled")
node.inputs["Density"].default_value = 0.6
node.inputs["Blackbody Intensity"].default_value = 1.0
node.inputs["Temperature"].default_value = 2600
tree.links.new(node.outputs[0], tree.nodes["Material Output"].inputs["Volume"])
puff.materials.append(hot)

# Lamps, a plain world, and a camera on a parent that moves.
for kind, at, turn, power, more in (
    ("SUN", (0, 0, 3), (0.7, 0.2, 0), 1.5, {"angle": 0.1}),
    ("AREA", (-1.5, -2, 2.2), (0.8, 0, -0.5), 40, {"shape": "ELLIPSE", "size": 1.0, "size_y": 0.6}),
    ("SPOT", (1.5, -1.5, 2.5), (0.5, 0.3, 0), 80, {"spot_size": 0.9, "spot_blend": 0.5, "shadow_soft_size": 0.1}),
):
    lamp = bpy.data.lights.new(kind.lower(), kind)
    lamp.energy = power
    for name, value in more.items():
        setattr(lamp, name, value)
    holder = bpy.data.objects.new(kind.lower(), lamp)
    holder.location, holder.rotation_euler = at, turn
    scene.collection.objects.link(holder)
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.2, 0.3, 0.5, 1)
rail = bpy.data.objects.new("rail", None)
scene.collection.objects.link(rail)
key(rail, "location", (1, (0, 0, 0)), (9, (0.6, 0.2, 0.1)))
lens = bpy.data.cameras.new("lens")
eye = bpy.data.objects.new("eye", lens)
eye.parent = rail
eye.location = (0, -5.2, 2.0)
eye.rotation_euler = (Vector((0, 0, 0.4)) - eye.location).to_track_quat("-Z", "Y").to_euler()
lens.shift_y = 0.03
lens.dof.use_dof, lens.dof.focus_object, lens.dof.aperture_fstop = True, ball, 1.0
scene.collection.objects.link(eye)
scene.camera = eye
scene.view_settings.view_transform = "Standard"
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "shot.blend"))

# The pictures of Cycles.
scene.render.engine = "CYCLES"
preferences = context.preferences.addons["cycles"].preferences
for kind in ("METAL", "OPTIX", "CUDA", "HIP"):
    try:
        preferences.compute_device_type = kind
    except TypeError:
        continue
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == kind
    scene.cycles.device = "GPU"
    break
c = scene.cycles
c.samples, c.use_adaptive_sampling, c.use_denoising = 4096, False, False
c.sample_clamp_direct = c.sample_clamp_indirect = c.blur_glossy = 0
c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = c.volume_bounces = 12
c.pixel_filter_type = "BOX"
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
for frame in (1, 9):
    scene.frame_set(frame)
    scene.render.filepath = os.path.join(folder, f"{frame}.exr")
    bpy.ops.render.render(write_still=True)
    picture = bpy.data.images.load(scene.render.filepath)
    picture.colorspace_settings.name = "Non-Color"
    pixels = np.array(picture.pixels[:], np.float32).reshape(144, 256, -1)[::-1, :, :3]
    blocks = pixels.reshape(18, 8, 32, 8, 3).mean(axis=(1, 3))
    with open(os.path.join(folder, f"{frame}.txt"), "w") as f:
        f.write("32 18\n")
        for r, g, b in blocks.reshape(-1, 3):
            f.write(f"{r:.6g} {g:.6g} {b:.6g}\n")

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../blender/export.py")
sys.argv = ["blender", "--", os.path.join(folder, "shot"), "--textures", "128"]
bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "shot.blend"))
runpy.run_path(script, run_name="__main__")
