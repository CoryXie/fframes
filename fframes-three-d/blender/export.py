"""Brings a shot from Blender to fframes: models, materials, animation, simulations, smoke, copies,
lights, the camera and the world.

    blender -b shot.blend -P export.py -- FOLDER [--start 1] [--end 48] [--camera NAME]
        [--textures 1024] [--no-bake]

Bake simulations in Blender first. Materials that are made of nodes are baked into images here.
The .blend file does not change. In Rust:

    let shot = BlenderShot::open("FOLDER")?;
    let (scene, camera) = shot.at(frame.index as f32);

The folder gets scene.glb with what glTF can do, scene.json with one entry for each frame, and binary
files for the rest. All places are in the world of fframes, where +Y is up. At the end the script
prints what fframes cannot show like Blender.
"""

import argparse
import json
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

parser = argparse.ArgumentParser(prog="export.py")
parser.add_argument("folder")
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--camera")
parser.add_argument("--textures", type=int, default=1024, help="the side of baked images")
parser.add_argument("--no-bake", action="store_true", help="leave out materials made of nodes")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

scene = bpy.context.scene
folder = os.path.abspath(args.folder)
os.makedirs(folder, exist_ok=True)
start = scene.frame_start if args.start is None else args.start
end = scene.frame_end if args.end is None else args.end
if args.camera:
    scene.camera = bpy.data.objects[args.camera]
notes = []
TURN = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))


def note(text):
    if text not in notes:
        notes.append(text)


def turned(points):
    """Points or directions with +Y up."""
    return np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)


def direction(v):
    return [v[0], v[2], -v[1]]


def file_name(name, end):
    """A plain file name that no other object has."""
    base = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:60]
    used = file_name.used
    found, n = f"{base}.{end}", 1
    while found.lower() in used:
        found, n = f"{base}_{n}.{end}", n + 1
    used.add(found.lower())
    return found


file_name.used = set()


class Once:
    """A file in which the same bytes as in the last frame are not written again."""

    def __init__(self, name):
        self.out, self.last, self.at = open(os.path.join(folder, name), "wb"), None, 0

    def write(self, data):
        """Returns where the bytes are."""
        if data != self.last:
            self.last, self.at = data, self.out.tell()
            self.out.write(data)
        return self.at

    def close(self):
        self.out.close()


# ---- materials: numbers of the Principled BSDF that glTF has not, or changes


def surface_node(material):
    if not material or not material.node_tree:
        return None
    for node in material.node_tree.nodes:
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output:
            links = node.inputs["Surface"].links
            return links[0].from_node if links else None
    return None


def reaches_image(socket, depth=0):
    """Whether glTF can keep what is linked here: an image, maybe behind simple nodes."""
    if depth > 6 or not socket.links:
        return False
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE":
        return True
    simple = ("NORMAL_MAP", "SEPARATE_COLOR", "SEPRGB", "GAMMA", "REROUTE", "MIX", "MIX_RGB", "MATH")
    return node.type in simple and any(reaches_image(i, depth + 1) for i in node.inputs)


def material_values(material):
    node = surface_node(material)
    if node is None or node.type != "BSDF_PRINCIPLED":
        if node is not None and node.type != "BSDF_HAIR_PRINCIPLED":
            note(f"material {material.name}: only the Principled BSDF looks the same, not {node.type}")
        return None
    values = {}
    plain = {
        "metalness": "Metallic",
        "roughness": "Roughness",
        "ior": "IOR",
        "transmission": "Transmission Weight",
        "subsurface": "Subsurface Weight",
        "clearcoat": "Coat Weight",
        "clearcoat_roughness": "Coat Roughness",
        "sheen": "Sheen Weight",
        "sheen_roughness": "Sheen Roughness",
        "anisotropy": "Anisotropic",
        "film": "Thin Film Thickness",
        "film_ior": "Thin Film IOR",
    }
    for name, title in plain.items():
        socket = node.inputs.get(title)
        if socket is not None and not socket.is_linked:
            values[name] = socket.default_value
    level = node.inputs["Specular IOR Level"]
    if not level.is_linked:
        values["specular"] = level.default_value * 2
    scale = node.inputs["Subsurface Scale"].default_value
    values["radius"] = [r * scale for r in node.inputs["Subsurface Radius"].default_value]
    values["sheen_color"] = list(node.inputs["Sheen Tint"].default_value)[:3]
    values["turn"] = node.inputs["Anisotropic Rotation"].default_value * math.tau
    spread = node.inputs.get("Transmission Dispersion Scale")
    abbe = node.inputs.get("Transmission Dispersion Abbe Number")
    if spread and spread.default_value > 0 and abbe.default_value > 0:
        values["dispersion"] = 20 * spread.default_value / abbe.default_value
    thin = node.inputs.get("Thin Wall")
    values["thin"] = bool(thin and thin.default_value)
    for socket in node.inputs:
        if socket.is_linked and not reaches_image(socket):
            note(
                f"material {material.name}: {socket.name} comes from nodes that glTF cannot keep, "
                "see --no-bake"
            )
    return values


# ---- meshes that glTF cannot move


class MeshFile:
    """The triangles of an object in each frame. While their number stays the same, only the
    places and the normals are written again."""

    def __init__(self, name):
        self.name = name
        self.file = file_name(name, "mesh")
        self.out = open(os.path.join(folder, self.file), "wb")
        self.materials = []
        self.frames = []
        self.shape = None
        self.first = None
        self.moves = False

    def add(self, mesh, matrix, slots, speed=None):
        """`matrix` goes from the mesh to the world of fframes. `speed` is how far each vertex of a
        liquid goes in a frame, in the space of the mesh."""
        mesh.calc_loop_triangles()
        count, loops = len(mesh.loop_triangles), len(mesh.loops)
        shape = (len(mesh.vertices), loops, count)
        places = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", places)
        normals = np.empty(loops * 3, np.float32)
        mesh.corner_normals.foreach_get("vector", normals)
        corner_vertex = np.empty(loops, np.int32)
        mesh.loops.foreach_get("vertex_index", corner_vertex)
        corners = np.empty(count * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", corners)
        surfaces = np.zeros(count, np.int32)
        mesh.loop_triangles.foreach_get("material_index", surfaces)
        # glTF moves the object as a whole, so only a change of the mesh itself counts.
        own = places.reshape(-1, 3)
        m = np.array(matrix, dtype=np.float64)
        places = places.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        turn = np.linalg.inv(m[:3, :3])
        normals = normals.reshape(-1, 3) @ turn
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(length, 1e-12)
        if np.linalg.det(m[:3, :3]) < 0:
            corners = corners.reshape(-1, 3)[:, ::-1].reshape(-1)
        same = self.shape is not None and self.shape[0] == shape and np.array_equal(self.shape[1], corners)
        if self.first is None:
            self.first = own
        elif not same or not np.allclose(self.first, own, atol=1e-5):
            self.moves = True
        if not same:
            self.pick(mesh, corner_vertex, corners, surfaces, slots)
            self.flat = self.flat_triangles(mesh)
            self.shape = (shape, corners.copy())
        entry = {"at": self.out.tell(), "new": not same, "speed": speed is not None, "parts": []}
        if speed is not None:
            speed = speed @ m[:3, :3].T
        # Flat faces have the normal of each of their triangles.
        a, b, c = (places[corner_vertex[corners[k::3]]] for k in range(3))
        faces = np.cross(b - a, c - a)
        faces /= np.maximum(np.linalg.norm(faces, axis=1, keepdims=True), 1e-12)
        each = np.where(self.flat[:, None], np.repeat(faces, 3, axis=0), normals[corners])
        for material, chosen, indices, uvs in self.parts:
            entry["parts"].append([material, len(chosen), len(indices)])
            self.out.write(places[corner_vertex[corners[chosen]]].astype("<f4").tobytes())
            self.out.write(each[chosen].astype("<f4").tobytes())
            if not same:
                self.out.write(uvs.astype("<f4").tobytes())
                self.out.write(indices.astype("<u4").tobytes())
            if speed is not None:
                self.out.write(speed[corner_vertex[corners[chosen]]].astype("<f4").tobytes())
        self.frames.append(entry)

    def flat_triangles(self, mesh):
        """Whether each corner of the triangles is of a flat face."""
        smooth = np.ones(len(mesh.polygons), bool)
        mesh.polygons.foreach_get("use_smooth", smooth)
        owner = np.empty(len(mesh.loop_triangles), np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", owner)
        if mesh.has_custom_normals:
            smooth[:] = True
        return np.repeat(~smooth[owner], 3)

    def pick(self, mesh, corner_vertex, corners, surfaces, slots):
        """Splits the corners by material, and joins those that will always be the same."""
        layer = mesh.uv_layers.active
        uvs = np.zeros(len(mesh.loops) * 2, np.float32)
        if layer:
            layer.uv.foreach_get("vector", uvs)
        uvs = uvs.reshape(-1, 2)
        flat = np.zeros(len(mesh.polygons), bool)
        mesh.polygons.foreach_get("use_smooth", flat)
        smooth = bool(flat.all()) and not mesh.has_custom_normals and "sharp_edge" not in mesh.attributes
        self.parts = []
        owner = np.repeat(surfaces, 3)
        for slot in np.unique(surfaces):
            # Places in `corners`.
            own = np.flatnonzero(owner == slot)
            mine = corners[own]
            if smooth:
                key = np.empty(len(mine), dtype=[("v", "i4"), ("a", "f4"), ("b", "f4")])
                key["v"], key["a"], key["b"] = corner_vertex[mine], uvs[mine, 0], uvs[mine, 1]
                _, first, indices = np.unique(key, return_index=True, return_inverse=True)
                chosen = own[first]
            else:
                chosen, indices = own, np.arange(len(own))
            material = slots[slot] if slot < len(slots) else None
            name = material.name if material else ""
            if name not in self.materials:
                self.materials.append(name)
            # The images of glTF start at the top.
            flipped = np.stack([uvs[corners[chosen], 0], 1 - uvs[corners[chosen], 1]], axis=1)
            self.parts.append((self.materials.index(name), chosen, indices.reshape(-1), flipped))

    def close(self, keep):
        self.out.close()
        if not keep:
            os.remove(os.path.join(folder, self.file))

    def entry(self):
        return {"name": self.name, "file": self.file, "materials": self.materials, "frames": self.frames}


def liquid_speed(thing, mesh):
    """How far each vertex of a liquid goes in a frame, for motion blur."""
    named = mesh.attributes.get("velocity")
    if named and named.domain == "POINT" and named.data_type == "FLOAT_VECTOR":
        speed = np.empty(len(mesh.vertices) * 3, np.float32)
        named.data.foreach_get("vector", speed)
        if np.any(speed):
            return speed.reshape(-1, 3) / (scene.render.fps / scene.render.fps_base)
    if not is_liquid(thing):
        return None
    settings = next(m for m in thing.modifiers if m.type == "FLUID").domain_settings
    size = np.array(settings.domain_resolution)
    grid = np.array(settings.velocity_grid, np.float32)
    if grid.size == 0 or grid.size != np.prod(size) * 3:
        return None
    grid = grid.reshape(size[2], size[1], size[0], 3)
    # `bound_box` is that of the liquid now, and the grid fills the whole domain.
    corners = np.array([v.co for v in thing.original.data.vertices])
    low, high = corners.min(axis=0), corners.max(axis=0)
    places = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", places)
    at = np.clip((places.reshape(-1, 3) - low) / (high - low) * size - 0.5, 0, size - 1)
    first = np.minimum(at.astype(int), np.maximum(size - 2, 0))
    part = at - first
    speed = np.zeros((len(at), 3), np.float32)
    for i in range(8):
        step = np.array([i & 1, i >> 1 & 1, i >> 2])
        x, y, z = np.minimum(first + step, size - 1).T
        weight = np.prod(np.where(step, part, 1 - part), axis=1)
        speed += grid[z, y, x] * weight[:, None]
    # The simulation counts in cells and in steps of a tenth of 25 frames per second.
    rate = scene.render.fps / scene.render.fps_base
    return speed * ((high - low) / size) * (0.1 * 25 / rate * settings.time_scale)


def slots_of(thing):
    return [slot.material for slot in thing.material_slots]


SIMPLE = {"ARMATURE"}


def may_change(thing):
    """Whether the shape can move in a way that glTF does not know."""
    if thing.type in {"CURVE", "SURFACE", "META", "FONT"}:
        return True
    if thing.type != "MESH":
        return False
    if thing.data.shape_keys:
        return True  # The exporter of glTF drops them when it applies modifiers.
    active = [m for m in thing.modifiers if m.show_render]
    return any(m.type not in SIMPLE for m in active)


def is_liquid(thing):
    return any(
        m.type == "FLUID"
        and m.fluid_type == "DOMAIN"
        and m.domain_settings.domain_type == "LIQUID"
        for m in thing.modifiers
    )


def is_gas(thing):
    return any(
        m.type == "FLUID"
        and m.fluid_type == "DOMAIN"
        and m.domain_settings.domain_type == "GAS"
        for m in thing.modifiers
    )


# ---- materials made of nodes become images


class Baker:
    """Draws what the nodes of a material make onto images, for each object on its own, because
    nodes may use the place of the object."""

    LAYER = "fframes"
    # What glTF can have as an image, by the name of the input.
    COLORS = ("Base Color", "Emission Color")
    NUMBERS = ("Roughness", "Metallic", "Transmission Weight", "Alpha")

    def __init__(self, size):
        self.size = size
        self.count = 0

    def needs(self, material):
        node = surface_node(material)
        if node is None or node.type != "BSDF_PRINCIPLED":
            return False
        return any(s.is_linked and not reaches_image(s) for s in node.inputs)

    def run(self):
        things = [t for t in bpy.data.objects if t.users and any(map(self.needs, slots_of(t)))]
        if not things:
            return
        settings = scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising
        scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = "CYCLES", 4, False
        scene.frame_set(start)
        for thing in things:
            if thing.type != "MESH" or not thing.data.polygons:
                note(f"object {thing.name}: only meshes can be baked, not {thing.type}")
            elif is_liquid(thing):
                note(f"object {thing.name}: a liquid has no place for images, its nodes are left out")
            elif len(thing.data.uv_layers) >= 8:
                note(f"object {thing.name}: no free UV map to bake to")
            elif any(surface_node(m) is None or surface_node(m).type != "BSDF_PRINCIPLED" for m in slots_of(thing)):
                note(f"object {thing.name}: not baked, one of its materials is no Principled BSDF")
            else:
                print(f"fframes: baking {thing.name}", flush=True)
                self.bake(thing)
                self.count += 1
        scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = settings

    def bake(self, thing):
        if thing.data.users > 1:
            thing.data = thing.data.copy()
        # An object has to be in the picture to be baked.
        layer = bpy.context.view_layer
        guest = thing.name not in layer.objects
        if guest:
            scene.collection.objects.link(thing)
        was = thing.hide_render, thing.hide_viewport, thing.hide_get()
        thing.hide_render = thing.hide_viewport = False
        thing.hide_set(False)
        for other in layer.objects:
            other.select_set(other == thing)
        layer.objects.active = thing
        self.unwrap(thing)
        # Copies, so that other objects keep the nodes.
        for slot in thing.material_slots:
            old = slot.material
            slot.material = old.copy()
            slot.material.name = f"{old.name} {thing.name}"
            if old.node_tree.animation_data and old.node_tree.animation_data.action:
                note(f"material {old.name}: its nodes move, the first frame is baked")
        parts = [(m, surface_node(m)) for m in slots_of(thing)]
        linked = {s.name for _, node in parts for s in node.inputs if s.is_linked}
        images = {}
        for name in (*self.COLORS, *self.NUMBERS):
            if name in linked:
                images[name] = self.emit(thing, parts, name)
        if "Normal" in linked:
            images["Normal"] = self.draw(thing, parts, "Normal", "NORMAL", color=False)
        for name in linked - set(images) - {"Coat Normal", "Tangent"}:
            # glTF or fframes has no image for it.
            for material, node in parts:
                if node.inputs[name].is_linked:
                    note(f"material {material.name}: {name} is the same everywhere, the mean of its nodes")
            image = self.emit(thing, parts, name)
            pixels = self.pixels(image)
            inside = pixels[pixels[:, 3] > 0.5]
            mean = inside.mean(axis=0) if len(inside) else pixels.mean(axis=0)
            for _, node in parts:
                self.cut(node, name)
                try:
                    node.inputs[name].default_value = float(mean[0])
                except TypeError:
                    size = len(node.inputs[name].default_value)
                    node.inputs[name].default_value = [float(x) for x in (*mean[:3], 1.0)][:size]
        for material, node in parts:
            self.connect(material, node, images)
        thing.hide_render, thing.hide_viewport = was[:2]
        thing.hide_set(was[2])
        if guest:
            scene.collection.objects.unlink(thing)

    def unwrap(self, thing):
        data = thing.data
        fresh = data.uv_layers.new(name=self.LAYER, do_init=False)
        data.uv_layers.active = fresh
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.reveal()
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.004)
        bpy.ops.object.mode_set(mode="OBJECT")

    def draw(self, thing, parts, name, kind, color):
        image = bpy.data.images.new(f"{thing.name} {name}", self.size, self.size, alpha=True)
        image.colorspace_settings.name = "sRGB" if color else "Non-Color"
        targets = []
        for material, _ in parts:
            nodes = material.node_tree.nodes
            target = nodes.new("ShaderNodeTexImage")
            target.image = image
            for node in nodes:
                node.select = node == target
            nodes.active = target
            targets.append((nodes, target))
        done = bpy.ops.object.bake(
            type=kind, margin=8, use_clear=True, uv_layer=self.LAYER, normal_space="TANGENT"
        )
        if "FINISHED" not in done:
            sys.exit(f"Blender did not bake {name} of {thing.name}, --no-bake goes on without it")
        for nodes, target in targets:
            nodes.remove(target)
        return image

    def emit(self, thing, parts, name):
        """Lets each material shine with the value of an input, and bakes the light."""
        undo = []
        for material, node in parts:
            tree = material.node_tree
            output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            shine = tree.nodes.new("ShaderNodeEmission")
            source = node.inputs[name]
            if source.is_linked:
                tree.links.new(source.links[0].from_socket, shine.inputs["Color"])
            else:
                value = source.default_value
                value = [value] * 3 if isinstance(value, float) else list(value)[:3]
                shine.inputs["Color"].default_value = (*value, 1)
            tree.links.new(shine.outputs[0], output.inputs["Surface"])
            undo.append((tree, node, shine, output))
        image = self.draw(thing, parts, name, "EMIT", color=name in self.COLORS)
        for tree, node, shine, output in undo:
            tree.links.new(node.outputs[0], output.inputs["Surface"])
            tree.nodes.remove(shine)
        return image

    @staticmethod
    def pixels(image):
        pixels = np.empty(image.size[0] * image.size[1] * 4, np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(-1, 4)

    @staticmethod
    def cut(node, name):
        for link in list(node.inputs[name].links):
            node.id_data.links.remove(link)

    def connect(self, material, node, images):
        """Puts the images where the nodes were, in the way that the exporter of glTF knows."""
        tree = material.node_tree
        place = tree.nodes.new("ShaderNodeUVMap")
        place.uv_map = self.LAYER

        def show(image):
            image.pack()
            shown = tree.nodes.new("ShaderNodeTexImage")
            shown.image = image
            tree.links.new(place.outputs[0], shown.inputs[0])
            return shown

        for name in images:
            self.cut(node, name)
        for name in self.COLORS:
            if name in images:
                tree.links.new(show(images[name]).outputs["Color"], node.inputs[name])
        if "Alpha" in images:
            # glTF has it in the image of the color.
            if "Base Color" in images:
                both = images["Base Color"]
            else:
                both = bpy.data.images.new("color and alpha", self.size, self.size, alpha=True)
                both.generated_color = (*list(node.inputs["Base Color"].default_value)[:3], 1)
            pixels = self.pixels(both)
            pixels[:, 3] = self.pixels(images["Alpha"])[:, 0]
            mixed = bpy.data.images.new(f"{both.name} alpha", self.size, self.size, alpha=True)
            mixed.alpha_mode = "CHANNEL_PACKED"
            mixed.pixels.foreach_set(pixels.reshape(-1))
            shown = show(mixed)
            self.cut(node, "Base Color")
            tree.links.new(shown.outputs["Color"], node.inputs["Base Color"])
            tree.links.new(shown.outputs["Alpha"], node.inputs["Alpha"])
        if "Roughness" in images or "Metallic" in images:
            # Roughness in green and metal in blue.
            pixels = np.ones((self.size * self.size, 4), np.float32)
            for channel, name in ((1, "Roughness"), (2, "Metallic")):
                if name in images:
                    pixels[:, channel] = self.pixels(images[name])[:, 0]
                else:
                    pixels[:, channel] = node.inputs[name].default_value
            packed = bpy.data.images.new(f"{material.name} gloss", self.size, self.size)
            packed.colorspace_settings.name = "Non-Color"
            packed.pixels.foreach_set(pixels.reshape(-1))
            split = tree.nodes.new("ShaderNodeSeparateColor")
            tree.links.new(show(packed).outputs["Color"], split.inputs[0])
            tree.links.new(split.outputs["Green"], node.inputs["Roughness"])
            tree.links.new(split.outputs["Blue"], node.inputs["Metallic"])
        if "Transmission Weight" in images:
            split = tree.nodes.new("ShaderNodeSeparateColor")
            tree.links.new(show(images["Transmission Weight"]).outputs["Color"], split.inputs[0])
            tree.links.new(split.outputs["Red"], node.inputs["Transmission Weight"])
        if "Normal" in images:
            bend = tree.nodes.new("ShaderNodeNormalMap")
            bend.uv_map = self.LAYER
            tree.links.new(show(images["Normal"]).outputs["Color"], bend.inputs["Color"])
            tree.links.new(bend.outputs[0], node.inputs["Normal"])


# ---- hair


class HairFile:
    """The points of all hairs in each frame."""

    def __init__(self, name, material):
        self.name = name
        self.file = file_name(name, "hair")
        self.out = open(os.path.join(folder, self.file), "wb")
        self.look = hair_look(material, name)
        self.shape, self.last, self.frames = None, None, []

    def add(self, points, counts, radii):
        """Places in the world of fframes, the number of points of each hair, and its radius at the
        root and at the tip."""
        points = points.astype("<f4").tobytes()
        shape = counts.astype("<u4").tobytes() + radii.astype("<f4").tobytes()
        if (points, shape) == (self.last, self.shape):
            self.frames.append(dict(self.frames[-1], new=False))
            return
        new = shape != self.shape
        entry = {"at": self.out.tell(), "new": new, "hairs": len(counts), "points": len(points) // 12}
        self.frames.append(entry)
        self.last, self.shape = points, shape
        self.out.write((shape if new else b"") + points)

    def nothing(self):
        self.frames.append(None)

    def close(self):
        self.out.close()

    def entry(self):
        return {"name": self.name, "file": self.file, "frames": self.frames, **self.look}


def hair_look(material, name):
    look = {"color": [0.3, 0.15, 0.08], "roughness": 0.3}
    node = surface_node(material)
    if node is None:
        return look
    if node.type == "BSDF_PRINCIPLED":
        look["color"] = list(node.inputs["Base Color"].default_value)[:3]
        look["roughness"] = node.inputs["Roughness"].default_value
        if node.inputs["Base Color"].is_linked:
            note(f"hair {name}: the nodes at Base Color are left out, use Groom::paint")
        return look
    if node.type != "BSDF_HAIR_PRINCIPLED":
        note(f"hair {name}: only the Principled Hair BSDF looks the same, not {node.type}")
        return look
    if node.model != "CHIANG":
        note(f"hair {name}: the model {node.model} becomes Chiang")
    rough = look["roughness"] = node.inputs["Roughness"].default_value
    if abs(node.inputs["Radial Roughness"].default_value - rough) > 0.05:
        note(f"hair {name}: the radial roughness is that along the hair")
    if node.inputs["Coat"].default_value > 0:
        note(f"hair {name}: Coat is left out")
    if node.parametrization == "COLOR":
        look["color"] = list(node.inputs["Color"].default_value)[:3]
        if node.inputs["Color"].is_linked:
            note(f"hair {name}: the nodes at Color are left out, use Groom::paint")
        return look
    if node.parametrization == "ABSORPTION":
        loss = np.array(node.inputs["Absorption Coefficient"].default_value)[:3]
    else:
        amount = -math.log(max(1 - node.inputs["Melanin"].default_value, 1e-4))
        red = node.inputs["Melanin Redness"].default_value
        dark = amount * (1 - red) * np.array([0.506, 0.841, 1.653])
        loss = dark + amount * red * np.array([0.343, 0.733, 1.924])
        tint = np.maximum(np.array(node.inputs["Tint"].default_value)[:3], 1e-3)
        loss += (np.log(tint) / roundness(rough)) ** 2
        look["vary"] = node.inputs["Random Color"].default_value
    # The color that much of this hair has together (Chiang 2016).
    look["color"] = [float(x) for x in np.exp(-np.sqrt(loss) * roundness(rough))]
    return look


def roundness(r):
    return 5.969 - 0.215 * r + 2.532 * r**2 - 10.73 * r**3 + 5.574 * r**4 + 0.245 * r**5


def curve_hairs(thing):
    data = thing.data
    points = np.empty(len(data.points) * 3, np.float32)
    data.position_data.foreach_get("vector", points)
    firsts = np.empty(len(data.curves) + 1, np.int32)
    data.curve_offset_data.foreach_get("value", firsts)
    widths = np.full(len(data.points), 0.005, np.float32)
    named = data.attributes.get("radius")
    if named:
        named.data.foreach_get("value", widths)
    counts = np.diff(firsts)
    m = np.array(TURN @ thing.matrix_world)
    points = points.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    size = abs(np.linalg.det(m[:3, :3])) ** (1 / 3)
    if not len(counts):
        return points, counts, np.zeros((0, 2), np.float32)
    return points, counts, np.stack([widths[firsts[:-1]], widths[firsts[1:] - 1]], axis=1) * size


def particle_hairs(thing, system):
    settings = system.settings
    count = len(system.particles) + len(system.child_particles)
    # With children, the parents only guide them.
    first = len(system.particles) if len(system.child_particles) and not settings.use_parent_particles else 0
    steps = 2**settings.render_step + 1
    points = np.empty((count - first, steps, 3), np.float32)
    for i in range(first, count):
        for k in range(steps):
            points[i - first, k] = system.co_hair(object=thing, particle_no=i, step=k)
    points = turned(points.reshape(-1, 3))
    width = settings.radius_scale * 0.5
    tip = 0.0 if settings.use_close_tip else settings.tip_radius
    radii = np.tile([settings.root_radius * width, tip * width], (count - first, 1))
    return points, np.full(count - first, steps), radii


def hair_systems(thing):
    return [
        s for s in thing.particle_systems if s.settings.type == "HAIR" and s.settings.render_type == "PATH"
    ]


# ---- smoke


def volume_look(thing):
    """The numbers of the volume shader."""
    look = {"density": 1.0, "color": [1, 1, 1], "forward": 0.0, "heat": 0.0, "kelvin": 1000.0}
    for material in slots_of(thing):
        for node in material.node_tree.nodes if material and material.node_tree else []:
            if node.type == "PRINCIPLED_VOLUME":
                look["density"] = node.inputs["Density"].default_value
                look["color"] = list(node.inputs["Color"].default_value)[:3]
                look["forward"] = node.inputs["Anisotropy"].default_value
                look["heat"] = node.inputs["Blackbody Intensity"].default_value
                look["kelvin"] = node.inputs["Temperature"].default_value
                if node.inputs["Density"].is_linked:
                    note(f"smoke {thing.name}: the nodes at Density are left out")
                if node.inputs["Emission Strength"].default_value > 0:
                    note(f"smoke {thing.name}: only the light of heat is kept, not Emission")
                return look
            if node.type == "VOLUME_SCATTER":
                look["density"] = node.inputs["Density"].default_value
                look["color"] = list(node.inputs["Color"].default_value)[:3]
                look["forward"] = node.inputs["Anisotropy"].default_value
    return look


class SmokeFile:
    def __init__(self, thing):
        self.name = thing.name
        self.look = volume_look(thing)
        self.file = file_name(thing.name, "smoke")
        self.out = Once(self.file)
        self.frames = []

    def add(self, density, heat, matrix):
        """Arrays by X, Y and Z of Blender. `matrix` goes from the cube 0..1 to the world of
        fframes."""
        size = density.shape
        hot = float(heat.max())
        heat = np.maximum(heat, 0) / max(hot, 1e-9)
        cells = np.stack([density, heat], axis=-1).astype("<f2")
        # X first in the file.
        cells = cells.transpose(2, 1, 0, 3)
        self.frames.append(
            {
                "at": self.out.write(cells.tobytes()),
                "size": list(size),
                "hot": hot,
                "place": [matrix[r][c] for c in range(4) for r in range(4)],
            }
        )

    def nothing(self):
        self.frames.append(None)

    def close(self):
        self.out.close()

    def entry(self):
        return {"name": self.name, "file": self.file, "frames": self.frames, **self.look}


def gas_grids(thing):
    """The grids of a gas domain and the matrix of its cube."""
    settings = next(m for m in thing.modifiers if m.type == "FLUID").domain_settings
    size = list(settings.domain_resolution)
    density = np.array(settings.density_grid, np.float32)
    if density.size == 0 or density.size != np.prod(size):
        factor = round((density.size / max(np.prod(size), 1)) ** (1 / 3)) if density.size else 0
        size = [n * factor for n in size]
        if density.size == 0 or density.size != np.prod(size):
            return None
    density = density.reshape(size[2], size[1], size[0]).transpose(2, 1, 0)
    heat = np.array(settings.temperature_grid, np.float32)
    flame = np.array(settings.flame_grid, np.float32)
    if volume_look(thing)["heat"] <= 0 and flame.size == density.size:
        heat = flame
    if heat.size == density.size:
        heat = heat.reshape(size[2], size[1], size[0]).transpose(2, 1, 0)
    else:
        heat = np.zeros_like(density)
    # Adaptive domains are smaller than their box.
    low, high = Vector(thing.bound_box[0]), Vector(thing.bound_box[6])
    box = Matrix.Translation(low) @ Matrix.Diagonal((*(high - low), 1))
    return density, heat, TURN @ thing.matrix_world @ box


def vdb_grids(thing):
    import openvdb

    volume = thing.data
    volume.grids.load()
    path = bpy.path.abspath(volume.grids.frame_filepath)
    if not os.path.isfile(path):
        note(f"smoke {thing.name}: no file {path}")
        return None
    names = [g.name for g in openvdb.readAllGridMetadata(path)]
    if "density" not in names:
        note(f"smoke {thing.name}: the file has no grid with the name density")
        return None
    grid = openvdb.read(path, "density")
    low, high = grid.evalActiveVoxelBoundingBox()
    size = [b - a + 1 for a, b in zip(low, high)]
    if min(size) <= 0 or np.prod(np.array(size, float)) > 1024**3:
        return None
    density = np.zeros(size, np.float32)
    grid.copyToArray(density, ijk=low)
    heat = np.zeros_like(density)
    for name in ("temperature", "heat", "flame", "flames"):
        if name in names:
            openvdb.read(path, name).copyToArray(heat, ijk=low)
            break
    # The middle of the cell i is at i.
    corner = [np.array(grid.transform.indexToWorld([a - 0.5 for a in low]))]
    for axis in range(3):
        at = [a - 0.5 for a in low]
        at[axis] += size[axis]
        corner.append(np.array(grid.transform.indexToWorld(at)))
    box = Matrix.Identity(4)
    for axis in range(3):
        box.col[axis] = (*(corner[axis + 1] - corner[0]), 0)
    box.col[3] = (*corner[0], 1)
    return density, heat, TURN @ thing.matrix_world @ box


# ---- lights, camera, world


def light_frame(thing):
    """Color times strength, the place, and the size of a lamp."""
    lamp = thing.data
    m = thing.matrix_world
    color = Vector(lamp.color)
    if getattr(lamp, "use_temperature", False):
        color = Vector(a * b for a, b in zip(color, lamp.temperature_color))
    power = lamp.energy * 2 ** getattr(lamp, "exposure", 0.0)
    down = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
    frame = {
        "color": list(color),
        "power": power,
        "at": direction(m.translation),
        "down": direction(down),
        "size": 0.0,
    }
    scale = m.to_scale()
    if lamp.type == "SUN":
        frame["size"] = lamp.angle
    elif lamp.type == "AREA":
        across = (m.to_3x3() @ Vector((1, 0, 0))).normalized()
        frame["across"] = direction(across)
        tall = lamp.size_y if lamp.shape in {"RECTANGLE", "ELLIPSE"} else lamp.size
        frame["sides"] = [lamp.size * abs(scale.x), tall * abs(scale.y)]
        frame["round"] = lamp.shape in {"DISK", "ELLIPSE"}
        if lamp.spread < math.pi * 0.99:
            note(f"light {thing.name}: Spread is left out, it shines to all sides")
    else:
        frame["size"] = lamp.shadow_soft_size
        if lamp.type == "SPOT":
            frame["cone"], frame["blend"] = lamp.spot_size / 2, lamp.spot_blend
    return frame


def camera_frame(thing, graph):
    camera = thing.data
    render = scene.render
    m = thing.matrix_world
    turn = m.to_3x3().normalized()
    window = thing.calc_matrix_camera(
        graph,
        x=render.resolution_x,
        y=render.resolution_y,
        scale_x=render.pixel_aspect_x,
        scale_y=render.pixel_aspect_y,
    )
    straight = camera.type == "ORTHO"
    if camera.type == "PANO":
        note("the camera is a panorama, fframes has none")
    frame = {
        "at": direction(m.translation),
        "ahead": direction(turn @ Vector((0, 0, -1))),
        "up": direction(turn @ Vector((0, 1, 0))),
        "height": 2 / window[1][1] if straight else 0.0,
        "fov": 0.0 if straight else math.degrees(2 * math.atan(1 / window[1][1])),
        # How far the picture moves, 1 is half of it.
        "shift": [window[0][3], window[1][3]] if straight else [-window[0][2], -window[1][2]],
        "near": camera.clip_start,
        "far": camera.clip_end,
        "focus": 0.0,
        "blur": 0.0,
    }
    if camera.dof.use_dof and not straight:
        distance = camera.dof.focus_distance
        if camera.dof.focus_object:
            to = camera.dof.focus_object.evaluated_get(graph).matrix_world.translation - m.translation
            distance = to.dot(turn @ Vector((0, 0, -1)))
        radius = camera.lens * 1e-3 / (2 * camera.dof.aperture_fstop)
        half = math.tan(math.radians(frame["fov"]) / 2)
        frame["focus"] = distance
        # As `Focus::blur`: pixels of a picture with 1080 lines.
        frame["blur"] = radius * 540 / (half * max(distance, 1e-3))
    return frame


def world_entry():
    """The light of the world as a panorama."""
    world = scene.world
    if world is None:
        return None
    nodes = world.node_tree.nodes if world.node_tree else []
    background = next((n for n in nodes if n.type == "BACKGROUND"), None)
    linked = background and any(i.is_linked for i in background.inputs)
    many = sum(n.type != "BACKGROUND" and n.type != "OUTPUT_WORLD" for n in nodes) > 0
    if not linked and not many:
        color = list(background.inputs["Color"].default_value)[:3] if background else list(world.color)
        strength = background.inputs["Strength"].default_value if background else 1.0
        return {"color": [c * strength for c in color]}
    # Cycles draws it, so all nodes work.
    room = bpy.data.scenes.new("fframes world")
    room.world = world
    room.render.engine = "CYCLES"
    room.cycles.device = "CPU"
    room.cycles.samples = 16
    room.cycles.use_denoising = False
    room.cycles.pixel_filter_type = "BOX"
    room.view_settings.view_transform = "Raw"
    lens = bpy.data.cameras.new("fframes world")
    lens.type = "PANO"
    lens.panorama_type = "EQUIRECTANGULAR"
    eye = bpy.data.objects.new("fframes world", lens)
    # The middle of the picture looks along +X of both programs.
    eye.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    room.collection.objects.link(eye)
    room.camera = eye
    width, height = 2048, 1024
    room.render.resolution_x, room.render.resolution_y = width, height
    room.render.resolution_percentage = 100
    room.render.image_settings.file_format = "OPEN_EXR"
    room.render.image_settings.color_depth = "32"
    path = os.path.join(folder, "world.exr")
    room.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=room.name)
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = "Non-Color"
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    # From the top row down.
    pixels.reshape(height, width, 4)[::-1, :, :3].astype("<f4").tofile(os.path.join(folder, "world.sky"))
    bpy.data.images.remove(image)
    os.remove(path)
    bpy.data.scenes.remove(room)
    return {"file": "world.sky", "size": [width, height]}


# ---- the frames


# Render settings of modifiers and simplification, as in a final picture.
for thing in scene.objects:
    for modifier in thing.modifiers:
        modifier.show_viewport = modifier.show_render
        if modifier.type == "SUBSURF":
            modifier.levels = modifier.render_levels
    for system in thing.particle_systems:
        if system.settings.type == "HAIR" and system.settings.render_type == "PATH":
            system.settings.display_step = system.settings.render_step
            system.settings.display_percentage = 100
            system.settings.child_percent = system.settings.rendered_child_count

if not args.no_bake:
    Baker(max(args.textures, 16)).run()

frames = range(start, end + 1)
meshes, smokes, lamps, copies, hidden, furs = {}, {}, {}, {}, {}, {}
cameras, exposures = [], []
for index, frame in enumerate(frames):
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    if scene.camera is None:
        sys.exit("the scene has no camera")
    cameras.append(camera_frame(scene.camera.evaluated_get(graph), graph))
    exposures.append(2**scene.view_settings.exposure)
    for thing in scene.objects:
        shown = thing.name in bpy.context.view_layer.objects and not thing.evaluated_get(graph).hide_render
        hidden.setdefault(thing.name, []).append(not shown)
        result = thing.evaluated_get(graph)
        if thing.type == "LIGHT":
            lamp = lamps.setdefault(thing.name, {"name": thing.name, "kind": thing.data.type, "frames": []})
            lamp["frames"].append(light_frame(result) if shown else None)
        elif thing.type == "VOLUME" or is_gas(thing):
            smoke = smokes.get(thing.name) or smokes.setdefault(thing.name, SmokeFile(thing))
            grids = (vdb_grids(result) if thing.type == "VOLUME" else gas_grids(result)) if shown else None
            if grids:
                smoke.add(*grids)
            else:
                smoke.nothing()
        elif may_change(thing):
            store = meshes.get(thing.name) or meshes.setdefault(thing.name, MeshFile(thing.name))
            mesh = result.to_mesh()
            if mesh is not None and shown and result.show_instancer_for_render:
                store.add(mesh, TURN @ result.matrix_world, slots_of(result), liquid_speed(result, mesh))
            else:
                store.frames.append(None)
                store.moves = True
            result.to_mesh_clear()
        if thing.type == "CURVES":
            fur = furs.get(thing.name)
            if fur is None:
                fur = furs[thing.name] = HairFile(thing.name, next(iter(slots_of(thing)), None))
            fur.add(*curve_hairs(result)) if shown else fur.nothing()
        for i, system in enumerate(hair_systems(result)):
            key = f"{thing.name} {system.name}"
            if key not in furs:
                slots = slots_of(thing)
                slot = min(system.settings.material, len(slots)) - 1
                furs[key] = HairFile(key, slots[slot] if slots else None)
            furs[key].add(*particle_hairs(result, system)) if shown else furs[key].nothing()
        if thing.type in {"POINTCLOUD", "GREASEPENCIL"}:
            note(f"object {thing.name}: {thing.type} is left out")
    # Particles, scattered leaves and other copies.
    found = {}
    for copy in graph.object_instances:
        if not copy.is_instance or not copy.show_self:
            continue
        parent = copy.parent.original if copy.parent else None
        if parent is None or parent.instance_type == "COLLECTION" and parent.type == "EMPTY":
            continue  # glTF has them.
        source = copy.object
        if source.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"} or parent.hide_render:
            continue
        if parent.type in {"FONT", "CURVE", "SURFACE", "META"} and copy.instance_object.original == parent:
            continue  # Its own letters.
        place = TURN @ copy.matrix_world
        name = source.data.name if source.data else source.name
        key = (parent.name, copy.instance_object.original.name, name)
        if key not in copies:
            # Geometry nodes have meshes without an object, so take the mesh now.
            store = MeshFile(f"{key[0]}-{key[2]}")
            mesh = source.data if source.type == "MESH" else source.to_mesh()
            slots = slots_of(source)
            slots = slots if any(slots) else list(mesh.materials)
            store.add(mesh, Matrix.Identity(4), slots)
            if source.type != "MESH":
                source.to_mesh_clear()
            store.close(True)
            places = file_name(store.name, "copies")
            copies[key] = {"mesh": store, "file": places, "out": Once(places), "frames": [[0, 0]] * index}
        found.setdefault(key, []).append([place[r][c] for r in range(3) for c in range(4)])
    for key, places in found.items():
        # Rows of four, without the last row.
        at = copies[key]["out"].write(np.array(places, "<f4").tobytes())
        copies[key]["frames"].append([at, len(places)])
    for entry in copies.values():
        if len(entry["frames"]) <= index:
            entry["frames"].append([0, 0])
    print(f"fframes: frame {frame} of {end}", flush=True)

for store in meshes.values():
    store.keep = any(store.frames) and store.moves
    store.close(store.keep)
meshes = {name: store for name, store in meshes.items() if store.keep}
for smoke in [*smokes.values(), *furs.values()]:
    smoke.close()
for entry in copies.values():
    entry["out"].close()

# ---- glTF for everything else

scene.frame_set(start)
used = {m.name: m for t in scene.objects if hasattr(t, "material_slots") for m in slots_of(t) if m}
for store in [*meshes.values(), *(c["mesh"] for c in copies.values())]:
    for name in store.materials:
        if name:
            used[name] = bpy.data.materials[name]
materials = {name: values for name, m in used.items() if (values := material_values(m))}

# One triangle for each material, for the meshes with files of their own.
carrier = bpy.data.meshes.new("fframes materials")
count = max(len(used), 1)
carrier.from_pydata(
    [p for i in range(count) for p in ((i, 0, 0), (i + 0.5, 0, 0), (i, 0.5, 0))],
    [],
    [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(count)],
)
names = {layer.name for t in scene.objects if t.type == "MESH" for layer in t.data.uv_layers} or {"UVMap"}
for name in sorted(names)[:8]:
    carrier.uv_layers.new(name=name)
for i, material in enumerate(used.values()):
    carrier.materials.append(material)
    carrier.polygons[i].material_index = i
holder = bpy.data.objects.new("fframes materials", carrier)
scene.collection.objects.link(holder)

bpy.ops.object.select_all(action="DESELECT")
left_out = set(meshes) | set(smokes) | set(lamps) | {t.name for t in scene.objects if t.type == "CURVES"}
for thing in scene.objects:
    if thing.name in left_out or thing.name not in bpy.context.view_layer.objects:
        continue
    if all(hidden.get(thing.name, [False])) and thing is not holder:
        continue
    instancer = thing.is_instancer and thing.instance_type != "COLLECTION"
    if instancer and not thing.show_instancer_for_render:
        continue
    thing.hide_set(False)
    thing.hide_viewport = False
    thing.select_set(True)
scene.frame_start, scene.frame_end = start, end
bpy.ops.export_scene.gltf(
    filepath=os.path.join(folder, "scene.glb"),
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_cameras=False,
    export_lights=False,
    export_yup=True,
    export_animations=end > start,
    export_animation_mode="SCENE",
    export_anim_scene_split_object=False,
    export_force_sampling=True,
    export_bake_animation=True,
    export_frame_range=True,
    export_anim_slide_to_zero=True,
    export_optimize_animation_size=True,
    export_morph=True,
)

rate = scene.render.fps / scene.render.fps_base
view = scene.view_settings
if view.look not in {"None", ""}:
    note(f"the look {view.look} is left out")
if view.view_transform not in {"AgX", "Standard", "Raw", "Khronos PBR Neutral"}:
    note(f"the view {view.view_transform} becomes AgX")
if not view.gamma == 1 or view.use_curve_mapping:
    note("gamma and curves of the view are left out")
if scene.unit_settings.scale_length != 1:
    note("the scale of the units is left out, one unit is a meter")
percent = scene.render.resolution_percentage / 100
result = {
    "version": 1,
    "rate": rate,
    "count": len(frames),
    "size": [round(scene.render.resolution_x * percent), round(scene.render.resolution_y * percent)],
    "view": view.view_transform,
    "transparent": scene.render.film_transparent,
    "exposure": exposures,
    "world": world_entry(),
    "camera": cameras,
    "lights": list(lamps.values()),
    "materials": materials,
    "meshes": [m.entry() for m in meshes.values()],
    "smoke": [s.entry() for s in smokes.values()],
    "hair": [f.entry() for f in furs.values() if any(f.frames)],
    "copies": [
        {**c["mesh"].entry(), "places": c["file"], "count": c["frames"]}
        for c in copies.values()
    ],
    "hidden": {n: h for n, h in hidden.items() if any(h) and not all(h) and n not in left_out},
    "notes": notes,
}
with open(os.path.join(folder, "scene.json"), "w") as f:
    json.dump(result, f, allow_nan=False)
print(f"fframes: {len(frames)} frames in {folder}")
for text in notes:
    print(f"fframes: note: {text}")
