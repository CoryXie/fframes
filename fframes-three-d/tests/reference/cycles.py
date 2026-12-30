"""Renders the scenes of tests/cycles.rs with Blender Cycles and writes the reference values.

    cargo test -p fframes_three_d --release --test cycles -- --ignored export
    blender -b --factory-startup --python-exit-code 1 -P tests/reference/cycles.py -- DIR [SEED]

DIR is the directory that the first command prints. The result, the mean light of each
8 x 8 pixel block, goes to DIR/<scene>.txt. Copy it to tests/reference.
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1 :]
folder, seed = args[0], int(args[1]) if len(args) > 1 else 0


def shader(material, spec):
    material.use_nodes = True
    node = material.node_tree.nodes["Principled BSDF"]
    node.distribution = "MULTI_GGX"
    node.subsurface_method = "RANDOM_WALK"
    values = {
        "Base Color": (*spec["color"], 1),
        "Metallic": spec["metalness"],
        "Roughness": spec["roughness"],
        "IOR": spec["ior"],
        "Transmission Weight": spec["transmission"],
        "Subsurface Weight": spec["subsurface"],
        "Subsurface Radius": spec["radius"],
        "Subsurface Scale": 1.0,
        "Sheen Weight": spec["sheen"],
        "Sheen Tint": (*spec["sheen_color"], 1),
        "Sheen Roughness": spec["sheen_roughness"],
        "Specular IOR Level": 0.5 * spec["specular"],
        "Coat Weight": spec["clearcoat"],
        "Coat Roughness": spec["clearcoat_roughness"],
        "Coat IOR": 1.5,
        "Anisotropic": spec["anisotropy"],
        "Anisotropic Rotation": spec["turn"],
        "Thin Film Thickness": spec["film"],
        "Thin Film IOR": spec["film_ior"],
        "Transmission Dispersion Scale": 1.0 if spec["dispersion"] else 0.0,
        "Transmission Dispersion Abbe Number": 20 / (spec["dispersion"] or 1),
        "Emission Color": (*spec["emissive"], 1),
        "Emission Strength": 1.0 if any(spec["emissive"]) else 0.0,
    }
    for name, value in values.items():
        node.inputs[name].default_value = value
    if spec["anisotropy"]:
        tangent = material.node_tree.nodes.new("ShaderNodeTangent")
        tangent.direction_type, tangent.uv_map = "UV_MAP", "UVMap"
        material.node_tree.links.new(tangent.outputs[0], node.inputs["Tangent"])
    if any(spec["absorption"]):
        density = max(spec["absorption"])
        volume = material.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
        volume.inputs["Color"].default_value = (*(1 - a / density for a in spec["absorption"]), 1)
        volume.inputs["Density"].default_value = density
        output = material.node_tree.nodes["Material Output"]
        material.node_tree.links.new(volume.outputs["Volume"], output.inputs["Volume"])


def spark(name, color):
    """Light that depends on how near a ray passes to the middle of the ball."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()

    def math_node(operation, *inputs, clamp=False):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation, node.use_clamp = operation, clamp
        for socket, value in zip(node.inputs, inputs):
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                tree.links.new(value, socket)
        return node.outputs[0]

    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    dot = tree.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    tree.links.new(geometry.outputs["Normal"], dot.inputs[0])
    tree.links.new(geometry.outputs["Incoming"], dot.inputs[1])
    cos = dot.outputs["Value"]
    past = math_node("SQRT", math_node("SUBTRACT", 1, math_node("MULTIPLY", cos, cos), clamp=True))
    x = math_node("DIVIDE", math_node("SUBTRACT", past, 0.3), 0.7, clamp=True)
    falloff = math_node("SUBTRACT", 1, x)
    front = math_node("SUBTRACT", 1, geometry.outputs["Backfacing"])
    light = math_node("MULTIPLY", math_node("MULTIPLY", falloff, falloff), front)
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1)
    tree.links.new(light, emission.inputs["Strength"])
    add = tree.nodes.new("ShaderNodeAddShader")
    tree.links.new(emission.outputs[0], add.inputs[0])
    tree.links.new(tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], add.inputs[1])
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(add.outputs[0], output.inputs["Surface"])
    return material


def hair(scene, strands):
    """Round curves. The straight parts are short, so the smooth curves of Cycles fit."""
    curves = bpy.data.hair_curves.new("hair")
    curves.add_curves([len(s["points"]) // 3 for s in strands])
    points = np.concatenate([np.array(s["points"]) for s in strands])
    curves.points.foreach_set("position", points)
    radii = [np.linspace(s["root"], s["tip"], len(s["points"]) // 3) for s in strands]
    curves.points.foreach_set("radius", np.concatenate(radii))
    material = bpy.data.materials.new("hair")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    node = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    node.model = "CHIANG"
    node.parametrization = "COLOR"
    node.inputs["Color"].default_value = (*strands[0]["color"], 1)
    for name, value in {
        "Roughness": strands[0]["roughness"],
        "Radial Roughness": strands[0]["roughness"],
        "Coat": 0.0,
        "IOR": 1.55,
        "Offset": math.radians(2),
        "Random Roughness": 0.0,
    }.items():
        node.inputs[name].default_value = value
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(node.outputs[0], output.inputs["Surface"])
    curves.materials.append(material)
    scene.collection.objects.link(bpy.data.objects.new("hair", curves))
    scene.cycles_curves.shape = "THICK"
    scene.cycles_curves.subdivisions = 3


def air(spec):
    """A box with a volume."""
    low, high = Vector(spec["min"]), Vector(spec["max"])
    bpy.ops.mesh.primitive_cube_add(size=1, location=(low + high) / 2)
    thing = bpy.context.object
    thing.scale = high - low
    material = bpy.data.materials.new("air")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    # The scattering takes `color * density` away, and the absorption the rest.
    scatter = tree.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (*spec["color"], 1)
    scatter.inputs["Density"].default_value = spec["density"]
    scatter.inputs["Anisotropy"].default_value = spec["forward"]
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (*spec["color"], 1)
    absorb.inputs["Density"].default_value = spec["density"]
    add = tree.nodes.new("ShaderNodeAddShader")
    tree.links.new(scatter.outputs[0], add.inputs[0])
    tree.links.new(absorb.outputs[0], add.inputs[1])
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(add.outputs[0], output.inputs["Volume"])
    thing.data.materials.append(material)


def smoke(name, spec):
    """A grid with the density and the heat of each cell."""
    import openvdb

    cells = np.fromfile(os.path.join(folder, name), dtype=np.float32)
    w, h, d = spec["size"]
    cells = cells.reshape(d, h, w, 2).transpose(2, 1, 0, 3)
    low, high = np.array(spec["min"]), np.array(spec["max"])
    step = (high - low) / np.array([w, h, d])
    grids = []
    for i, title in enumerate(("density", "heat")):
        grid = openvdb.FloatGrid()
        grid.copyFromArray(cells[..., i].astype(np.float32).copy())
        grid.name = title
        # The cell 0 has its middle half a step from the corner.
        matrix = np.diag([*step, 1.0])
        matrix[3, :3] = low + step / 2
        grid.transform = openvdb.createLinearTransform(matrix.tolist())
        grids.append(grid)
    path = os.path.join(folder, name + ".vdb")
    openvdb.write(path, grids=grids)
    volume = bpy.data.volumes.new(name)
    volume.filepath = path
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()

    def attribute(title, factor):
        node = tree.nodes.new("ShaderNodeAttribute")
        node.attribute_name = title
        times = tree.nodes.new("ShaderNodeMath")
        times.operation = "MULTIPLY"
        tree.links.new(node.outputs["Fac"], times.inputs[0])
        times.inputs[1].default_value = factor
        return times.outputs[0]

    scatter = tree.nodes.new("ShaderNodeVolumeScatter")
    absorb = tree.nodes.new("ShaderNodeVolumeAbsorption")
    scatter.inputs["Anisotropy"].default_value = spec["forward"]
    for node in (scatter, absorb):
        node.inputs["Color"].default_value = (*spec["color"], 1)
        tree.links.new(attribute("density", spec["density"]), node.inputs["Density"])
    shine = tree.nodes.new("ShaderNodeEmission")
    shine.inputs["Color"].default_value = (*spec["glow"], 1)
    tree.links.new(attribute("heat", 1.0), shine.inputs["Strength"])
    nodes = [scatter, absorb] + ([shine] if any(spec["glow"]) else [])
    last = nodes[0].outputs[0]
    for node in nodes[1:]:
        add = tree.nodes.new("ShaderNodeAddShader")
        tree.links.new(last, add.inputs[0])
        tree.links.new(node.outputs[0], add.inputs[1])
        last = add.outputs[0]
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(last, output.inputs["Volume"])
    volume.materials.append(material)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, volume))


def load(spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for i, item in enumerate(spec["meshes"]):
        mesh = bpy.data.meshes.new(f"mesh{i}")
        points = np.array(item["positions"]).reshape(-1, 3)
        faces = np.array(item["indices"]).reshape(-1, 3)
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        normals = np.array(item["normals"]).reshape(-1, 3)
        mesh.normals_split_custom_set(normals[faces.reshape(-1)].tolist())
        if item["uvs"]:
            uvs = np.array(item["uvs"]).reshape(-1, 2)[faces.reshape(-1)]
            mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uvs.reshape(-1))
        material = bpy.data.materials.new(f"material{i}")
        shader(material, item["material"])
        mesh.materials.append(material)
        thing = bpy.data.objects.new(f"mesh{i}", mesh)
        thing.is_shadow_catcher = item["catcher"]
        scene.collection.objects.link(thing)
        if any(item["motion"]):
            # The shutter is open from half a frame before frame 1 to half a frame after it.
            for frame, part in ((0, -1), (2, 1)):
                thing.location = Vector(item["motion"]) * part
                thing.keyframe_insert("location", frame=frame)
            for bag in thing.animation_data.action.layers[0].strips[0].channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = "LINEAR"
            scene.render.use_motion_blur = True
            scene.render.motion_blur_shutter = 1.0
            scene.render.motion_blur_position = "CENTER"
    if spec["strands"]:
        hair(scene, spec["strands"])
    if spec["air"]:
        air(spec["air"])
    for i, item in enumerate(spec["smoke"]):
        smoke(f"{spec['name']}.{i}.smoke", item)
    for i, item in enumerate(spec["particles"]):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=96, ring_count=48, radius=item["size"], location=item["position"]
        )
        thing = bpy.context.object
        thing.data.polygons.foreach_set("use_smooth", [True] * len(thing.data.polygons))
        thing.data.materials.append(spark(f"spark{i}", item["color"]))
    scene.frame_set(1)

    for i, item in enumerate(spec["lights"]):
        light = bpy.data.lights.new(f"light{i}", item["kind"])
        light.color = item["color"]
        thing = bpy.data.objects.new(f"light{i}", light)
        if item["kind"] == "SUN":
            light.energy, light.angle = item["intensity"], item["angle"]
            thing.rotation_mode = "QUATERNION"
            thing.rotation_quaternion = Vector(item["direction"]).to_track_quat("-Z", "Y")
        else:
            # From candela to watts of a sphere that shines in all directions.
            light.energy = item["intensity"] * 4 * math.pi
            light.shadow_soft_size = item["radius"]
            thing.location = item["position"]
        scene.collection.objects.link(thing)

    camera = bpy.data.cameras.new("camera")
    camera.sensor_fit = "VERTICAL"
    camera.angle = math.radians(spec["camera"]["fov"])
    if spec["camera"]["aperture"] > 0:
        camera.dof.use_dof = True
        camera.dof.focus_distance = spec["camera"]["focus"]
        camera.dof.aperture_fstop = camera.lens * 1e-3 / (2 * spec["camera"]["aperture"])
    thing = bpy.data.objects.new("camera", camera)
    right, up, forward, at = (Vector(spec["camera"][k]) for k in ("right", "up", "forward", "at"))
    thing.matrix_world = Matrix((right, up, -forward)).transposed().to_4x4()
    thing.location = at
    scene.collection.objects.link(thing)
    scene.camera = thing

    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    sky = np.fromfile(os.path.join(folder, spec["name"] + ".sky"), dtype=np.float32)
    height = int(math.sqrt(len(sky) / 6))
    image = bpy.data.images.new("sky", 2 * height, height, float_buffer=True, is_data=True)
    texels = np.ones((2 * height * height, 4), dtype=np.float32)
    texels[:, :3] = sky.reshape(-1, 3)
    image.pixels.foreach_set(texels.reshape(-1))
    node = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    node.image = image
    world.node_tree.links.new(node.outputs["Color"], background.inputs["Color"])
    return scene


def render(scene, spec):
    preferences = bpy.context.preferences.addons["cycles"].preferences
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
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.samples, c.seed = spec["samples"], seed
    c.use_adaptive_sampling = False
    c.use_denoising = spec.get("denoise", False)
    if c.use_denoising:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_use_gpu = True
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.denoising_prefilter = "ACCURATE"
    c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 12
    c.transparent_max_bounces = 128
    c.volume_bounces = 12 if not spec["smoke"] else 76
    c.max_bounces = max(c.max_bounces, c.volume_bounces)
    c.sample_clamp_direct = c.sample_clamp_indirect = 0
    c.blur_glossy = 0
    c.pixel_filter_type = "BOX"
    c.filter_width = 1.0
    r = scene.render
    catches = any(item["catcher"] for item in spec["meshes"])
    r.film_transparent = catches
    r.image_settings.color_mode = "RGBA"
    r.resolution_x, r.resolution_y, r.resolution_percentage = spec["width"], spec["height"], 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.filepath = os.path.join(folder, spec["name"] + ".exr")
    start = time.time()
    bpy.ops.render.render(write_still=True)
    seconds = time.time() - start
    image = bpy.data.images.load(r.filepath)
    pixels = np.array(image.pixels[:], dtype=np.float32).reshape(r.resolution_y, -1, 4)
    light = pixels[::-1, :, :3]
    if catches:
        light = light + (1 - pixels[::-1, :, 3:]) * np.array(spec["backdrop"], dtype=np.float32)
    return light, seconds


for file in sorted(os.listdir(folder)):
    if not file.endswith(".json"):
        continue
    with open(os.path.join(folder, file)) as f:
        spec = json.load(f)
    pixels, seconds = render(load(spec), spec)
    h, w, _ = pixels.shape
    blocks = pixels.reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    with open(os.path.join(folder, spec["name"] + ".txt"), "w") as f:
        f.write(f"{w // 8} {h // 8}\n")
        for r, g, b in blocks.reshape(-1, 3):
            f.write(f"{r:.6g} {g:.6g} {b:.6g}\n")
    print(f"REFERENCE {spec['name']}: mean {pixels.mean():.5f}, {seconds:.1f} s")
