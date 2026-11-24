import argparse
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np

SEED = 0
LENGTH = 36.0
WIDTH = 24.0
HEIGHT = 8.5
HALF_LENGTH = LENGTH / 2
HALF_WIDTH = WIDTH / 2
BAY = 6.0
WALL_THICKNESS = 0.25
FOUNDATION_DEPTH = 0.2
ROOF_THICKNESS = 0.15
PLINTH_HEIGHT = 1.2
PLINTH_PROTRUSION = 0.06
DAYLIGHT_BAND = (7.0, 7.5)
COLUMN_DEPTH = 0.4
COLUMN_WIDTH = 0.3
RAFTER_BOTTOM = 7.6
PURLIN_BOTTOM = 8.3
PURLIN_SPACING = 3.0
LIGHT_POSITIONS = [(x, y) for y in (-6.0, 6.0) for x in (-13.5, -4.5, 4.5, 13.5)]
LIGHT_LENS_HEIGHT = 7.4
LIGHT_INTENSITY = 60.0
LIGHT_CONE = math.radians(150.0)
LIGHT_CONE_BLEND = 0.3
LIGHT_RADIUS = 0.2
AMBIENT = 0.35
MARKING_HEIGHT = 0.003
MARKING_WIDTH = 0.1
FLIGHT_AREA = ((-16.0, 16.0), (-9.8, 9.8))
DOCK_DOORS = (-9.0, 3.0, 9.0)
DOCK_DOOR_WIDTH = 3.0
DOCK_DOOR_HEIGHT = 3.6
DOCK_ZONE_DEPTH = 1.8
PERSONNEL_DOORS = (("west", 9.0), ("east", -9.0))
DOOR_DEPTH = PLINTH_PROTRUSION
SIGN_HEIGHT = 6.1
RACK_RUNS = (-16.55, 2.51)
RACK_BAYS = 5
RACK_BEAM_LENGTH = 2.7
RACK_UPRIGHT = 0.09
RACK_HEIGHT = 6.0
RACK_BEAM_LEVELS = (1.75, 3.45, 5.15)
RACK_BACK_DEPTH = 0.5
RACK_FRAME_DEPTH = 1.1
RACK_OCCUPANCY = 0.75
PALLET_LENGTH = 1.2
PALLET_WIDTH = 0.8
PALLET_HEIGHT = 0.144

SEGMENTATION_TAXONOMY = "rl-tools-warehouse"
SEGMENTATION_CLASSES = ("unknown", "floor", "wall", "ceiling", "structure", "door", "rack", "pallet", "goods", "container", "barrier", "light", "sign", "equipment")

WALLS = {
    "north": (0, 1, HALF_WIDTH, -1.0),
    "south": (0, 1, -HALF_WIDTH, 1.0),
    "east": (1, 0, HALF_LENGTH, -1.0),
    "west": (1, 0, -HALF_LENGTH, 1.0),
}

GLYPHS = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
}


def srgb_to_linear(color):
    color = np.asarray(color, dtype=float)
    return tuple(np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4))


def periodic_noise(rng, shape, cells):
    grid = rng.random(cells)
    axes = []
    for length, count in zip(shape, cells):
        coordinate = np.arange(length) * count / length
        index = np.floor(coordinate).astype(np.int64)
        fraction = coordinate - index
        fraction = fraction * fraction * (3 - 2 * fraction)
        axes.append((index % count, (index + 1) % count, fraction))
    (row_0, row_1, row_fraction), (column_0, column_1, column_fraction) = axes
    row_fraction = row_fraction[:, None]
    column_fraction = column_fraction[None, :]
    top = grid[np.ix_(row_0, column_0)] * (1 - column_fraction) + grid[np.ix_(row_0, column_1)] * column_fraction
    bottom = grid[np.ix_(row_1, column_0)] * (1 - column_fraction) + grid[np.ix_(row_1, column_1)] * column_fraction
    return top * (1 - row_fraction) + bottom * row_fraction


def fractal_noise(rng, shape, cells, octaves, persistence=0.5):
    total = np.zeros(shape)
    amplitude = 1.0
    weight = 0.0
    for octave in range(octaves):
        octave_cells = tuple(min(count * 2 ** octave, length) for count, length in zip(cells, shape))
        total += amplitude * periodic_noise(rng, shape, octave_cells)
        weight += amplitude
        amplitude *= persistence
    return total / weight


def concrete_texture(rng, size, base, vertical_joints, horizontal_joints):
    mottling = fractal_noise(rng, (size, size), (4, 4), 5) - 0.5
    clouds = fractal_noise(rng, (size, size), (2, 2), 3) - 0.5
    stains = np.clip(fractal_noise(rng, (size, size), (3, 3), 4) - 0.6, 0.0, None)
    value = base + 0.16 * mottling + 0.10 * clouds - 0.45 * stains
    index = np.arange(size)
    edge = np.minimum(index, size - 1 - index)
    joint = np.where(edge == 0, 0.45, np.where(edge == 1, 0.85, 1.0))
    if vertical_joints:
        value = value * joint[None, :]
    if horizontal_joints:
        value = value * joint[:, None]
    return np.clip(value[..., None] * np.array([1.0, 0.985, 0.955]), 0.0, 1.0)


def ribbed_textures(rng, size, ribs, rib_height):
    position = ((np.arange(size) + 0.5) / size * ribs) % 1.0
    top_half_width, slope_width = 0.06, 0.08
    profile = np.clip((top_half_width + slope_width - np.abs(position - 0.5)) / slope_width, 0.0, 1.0)
    slope = np.gradient(profile * rib_height) * size
    value = 0.84 * (1 - 0.10 * np.abs(slope) / np.abs(slope).max())[None, :] + 0.04 * (fractal_noise(rng, (size, size), (2, 4), 4) - 0.5)
    color = np.clip(np.repeat(value[..., None], 3, axis=2), 0.0, 1.0)
    length = np.sqrt(1 + slope ** 2)
    normal = np.stack([np.broadcast_to(-slope / length, (size, size)), np.full((size, size), 0.0), np.broadcast_to(1 / length, (size, size))], axis=2)
    return color, normal * 0.5 + 0.5


def cardboard_texture(rng, width, height):
    color = np.array([0.72, 0.56, 0.38]) * (1 + 0.14 * (fractal_noise(rng, (height, width), (4, 8), 4) - 0.5))[..., None]
    rows = ((np.arange(height) + 0.5) / height)[:, None]
    columns = ((np.arange(width) + 0.5) / width)[None, :]
    side = columns < 0.5
    face_u = np.where(side, columns * 2, columns * 2 - 1)
    tape = (np.abs(face_u - 0.5) < 0.07) & (~side | (rows < 0.12))
    color = np.where(tape[..., None], color * 1.12, color)
    label = side & (face_u > 0.56) & (face_u < 0.9) & (rows > 0.55) & (rows < 0.82)
    color = np.where(label[..., None], 0.92, color)
    print_lines = side & (face_u > 0.59) & (face_u < 0.8) & (((rows > 0.58) & (rows < 0.6)) | ((rows > 0.62) & (rows < 0.635)))
    bars = rng.integers(0, 2, size=width // 3 + 1).repeat(3)[:width][None, :]
    barcode = side & (face_u > 0.6) & (face_u < 0.86) & (rows > 0.67) & (rows < 0.79) & (bars == 1)
    color = np.where((print_lines | barcode)[..., None], 0.12, color)
    return np.clip(color, 0.0, 1.0)


def wood_texture(rng, size):
    grain = periodic_noise(rng, (size, size), (48, 2)) - 0.5
    fine = periodic_noise(rng, (size, size), (96, 4)) - 0.5
    value = 0.9 + 0.16 * grain + 0.08 * fine
    return np.clip(np.array([0.84, 0.70, 0.50]) * value[..., None], 0.0, 1.0)


def bands_texture():
    color = np.zeros((64, 4, 3))
    color[:32] = (0.95, 0.75, 0.05)
    color[32:] = (0.08, 0.08, 0.08)
    return color


def image(name, pixels, directory, color):
    height, width = pixels.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] = pixels
    result = bpy.data.images.new(name, width, height, alpha=False)
    result.colorspace_settings.name = "sRGB" if color else "Non-Color"
    result.pixels.foreach_set(np.flipud(rgba).ravel())
    result.filepath_raw = str(directory / f"{name}.png")
    result.file_format = "PNG"
    result.save()
    return result


@dataclass(frozen=True)
class Surface:
    material: bpy.types.Material
    tile: tuple = (1.0, 1.0)


def material(name, color=(1.0, 1.0, 1.0), roughness=0.8, metallic=0.0, texture=None, normal_map=None, emission=None, emission_strength=0.0, tile=(1.0, 1.0)):
    result = bpy.data.materials.new(name)
    nodes = result.node_tree.nodes
    links = result.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    linear = (*srgb_to_linear(color), 1.0)
    if texture is None:
        shader.inputs["Base Color"].default_value = linear
    else:
        texture_node = nodes.new("ShaderNodeTexImage")
        texture_node.image = texture
        if tuple(color) == (1.0, 1.0, 1.0):
            links.new(texture_node.outputs["Color"], shader.inputs["Base Color"])
        else:
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            links.new(texture_node.outputs["Color"], mix.inputs[6])
            mix.inputs[7].default_value = linear
            links.new(mix.outputs[2], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    if normal_map is not None:
        normal_texture = nodes.new("ShaderNodeTexImage")
        normal_texture.image = normal_map
        normal_node = nodes.new("ShaderNodeNormalMap")
        links.new(normal_texture.outputs["Color"], normal_node.inputs["Color"])
        links.new(normal_node.outputs["Normal"], shader.inputs["Normal"])
    if emission is not None:
        shader.inputs["Emission Color"].default_value = (*srgb_to_linear(emission), 1.0)
        shader.inputs["Emission Strength"].default_value = emission_strength
    return Surface(result, tile)


# HyperLux samples textures bilinearly without mipmaps: textures stay low-frequency at 1-2 cm texels and fine detail (hatching, lettering) is geometry
def surfaces(rng, directory):
    floor_textures = [image(f"concrete_floor_{variant}", concrete_texture(rng, 512, 0.62, True, True), directory, True) for variant in range(2)]
    plinth_texture = image("precast_concrete", concrete_texture(rng, 256, 0.7, True, False), directory, True)
    ribbed_color, ribbed_normal = ribbed_textures(rng, 256, 4, 0.03)
    ribbed_texture = image("ribbed_metal", ribbed_color, directory, True)
    ribbed_normal_map = image("ribbed_metal_normal", ribbed_normal, directory, False)
    cardboard = image("cardboard", cardboard_texture(rng, 512, 256), directory, True)
    wood = image("wood", wood_texture(rng, 256), directory, True)
    bands = image("hazard_bands", bands_texture(), directory, True)
    result = {f"concrete_floor_{variant}": material(f"concrete_floor_{variant}", roughness=0.45, texture=texture, tile=(BAY, BAY)) for variant, texture in enumerate(floor_textures)}
    result.update({
        "plinth": material("precast_concrete", roughness=0.85, texture=plinth_texture, tile=(3.0, 3.0)),
        "cladding": material("wall_cladding", color=(0.93, 0.94, 0.93), roughness=0.5, texture=ribbed_texture, normal_map=ribbed_normal_map, tile=(1.0, 1.0)),
        "roof": material("roof_deck", color=(0.97, 0.97, 0.96), roughness=0.55, texture=ribbed_texture, normal_map=ribbed_normal_map, tile=(1.0, 1.0)),
        "shutter": material("roller_shutter", color=(0.82, 0.86, 0.9), roughness=0.4, metallic=0.3, texture=ribbed_texture, normal_map=ribbed_normal_map, tile=(0.4, 0.4)),
        "daylight": material("daylight_panel", color=(0.95, 0.96, 0.98), roughness=0.3, emission=(0.92, 0.96, 1.0), emission_strength=0.6),
        "steel": material("structural_steel", color=(0.33, 0.38, 0.44), roughness=0.5),
        "galvanized": material("galvanized_steel", color=(0.68, 0.7, 0.72), roughness=0.4, metallic=0.6),
        "dark_steel": material("dark_steel", color=(0.18, 0.19, 0.2), roughness=0.5),
        "rubber": material("rubber", color=(0.06, 0.06, 0.06), roughness=0.9),
        "paint_yellow": material("floor_paint_yellow", color=(0.93, 0.74, 0.08), roughness=0.5),
        "rack_upright": material("rack_upright", color=(0.12, 0.32, 0.62), roughness=0.45),
        "rack_beam": material("rack_beam", color=(0.92, 0.42, 0.08), roughness=0.45),
        "shelving": material("shelving", color=(0.72, 0.74, 0.76), roughness=0.5),
        "wood": material("pallet_wood", texture=wood, roughness=0.85, tile=(1.0, 1.0)),
        "wood_weathered": material("pallet_wood_weathered", color=(0.78, 0.76, 0.72), texture=wood, roughness=0.9, tile=(1.0, 1.0)),
        "stretch_wrap": material("stretch_wrap", color=(0.86, 0.88, 0.9), roughness=0.25),
        "drum": material("drum", color=(0.1, 0.26, 0.62), roughness=0.4),
        "tote": material("tote_tank", color=(0.9, 0.9, 0.86), roughness=0.35),
        "hazard_bands": material("hazard_bands", texture=bands, roughness=0.5, tile=(1.0, 0.3)),
        "guard_rail": material("guard_rail", color=(0.95, 0.75, 0.05), roughness=0.45),
        "door": material("door_leaf", color=(0.36, 0.43, 0.52), roughness=0.45),
        "cabinet": material("cabinet", color=(0.68, 0.7, 0.7), roughness=0.5),
        "safety_red": material("safety_red", color=(0.78, 0.08, 0.06), roughness=0.4),
        "fixture": material("light_housing", color=(0.2, 0.21, 0.22), roughness=0.5),
        "lens": material("light_lens", color=(1.0, 1.0, 1.0), roughness=0.3, emission=(1.0, 0.97, 0.92), emission_strength=8.0),
        "sign_white": material("sign_white", color=(0.95, 0.95, 0.95), roughness=0.6),
        "exit_green": material("exit_green", color=(0.05, 0.55, 0.2), roughness=0.5, emission=(0.1, 0.85, 0.3), emission_strength=1.5),
        "exit_letters": material("exit_letters", color=(1.0, 1.0, 1.0), roughness=0.5, emission=(1.0, 1.0, 1.0), emission_strength=2.0),
        "indicator_green": material("indicator_green", color=(0.1, 0.8, 0.2), roughness=0.4, emission=(0.1, 1.0, 0.25), emission_strength=2.0),
    })
    result.update({f"cardboard_{index}": material(f"cardboard_{index}", color=tint, texture=cardboard, roughness=0.85) for index, tint in enumerate(((1.0, 1.0, 1.0), (0.93, 0.9, 0.86), (1.0, 0.96, 0.88)))})
    result.update({f"sign_{wall}": material(f"sign_{wall}", color=color, roughness=0.6) for wall, color in (("north", (0.1, 0.3, 0.65)), ("east", (0.1, 0.5, 0.25)), ("south", (0.7, 0.12, 0.1)), ("west", (0.85, 0.45, 0.05)))})
    return result


def polygon_normal(points):
    normal = np.zeros(3)
    for current, following in zip(points, points[1:] + points[:1]):
        normal[0] += (current[1] - following[1]) * (current[2] + following[2])
        normal[1] += (current[2] - following[2]) * (current[0] + following[0])
        normal[2] += (current[0] - following[0]) * (current[1] + following[1])
    return tuple(normal / np.linalg.norm(normal))


SQUARE = ((0, 0), (1, 0), (1, 1), (0, 1))


class MeshBuilder:
    def __init__(self):
        self.vertices = []
        self.normals = []
        self.uvs = []
        self.faces = []
        self.face_materials = []
        self.materials = []

    def face(self, points, surface, uvs=None, normals=None):
        points = [tuple(float(component) for component in point) for point in points]
        if normals is None:
            normals = [polygon_normal(points)] * len(points)
        start = len(self.vertices)
        self.vertices.extend(points)
        self.normals.extend(normals)
        self.uvs.extend(uvs if uvs is not None else [(0.0, 0.0)] * len(points))
        self.faces.append(tuple(range(start, start + len(points))))
        if surface.material not in self.materials:
            self.materials.append(surface.material)
        self.face_materials.append(self.materials.index(surface.material))

    def box(self, low, high, surface, mapping="world", swap=False):
        low, high = np.minimum(low, high), np.maximum(low, high)
        corners = (low, high)
        for axis in range(3):
            first, second = (axis + 1) % 3, (axis + 2) % 3
            for side, sign in ((1, 1.0), (0, -1.0)):
                points = []
                for first_index, second_index in (SQUARE if sign > 0 else SQUARE[::-1]):
                    point = np.empty(3)
                    point[axis] = corners[side][axis]
                    point[first] = corners[first_index][first]
                    point[second] = corners[second_index][second]
                    points.append(point)
                normal = [0.0, 0.0, 0.0]
                normal[axis] = sign
                self.face(points, surface, self.box_uvs(points, axis, surface, mapping, swap, low, high), [tuple(normal)] * 4)

    @staticmethod
    def box_uvs(points, axis, surface, mapping, swap, low, high):
        if mapping == "none":
            return None
        horizontal = 1 if axis == 0 else 0
        vertical = 1 if axis == 2 else 2
        uvs = []
        for point in points:
            if mapping == "atlas":
                u = (point[horizontal] - low[horizontal]) / (high[horizontal] - low[horizontal])
                v = (point[vertical] - low[vertical]) / (high[vertical] - low[vertical])
                uvs.append((0.5 + 0.5 * u, v) if axis == 2 else (0.5 * u, v))
            elif swap:
                uvs.append((point[vertical] / surface.tile[0], point[horizontal] / surface.tile[1]))
            else:
                uvs.append((point[horizontal] / surface.tile[0], point[vertical] / surface.tile[1]))
        return uvs

    def hexahedron(self, corner, surface):
        for axis in range(3):
            first, second = (axis + 1) % 3, (axis + 2) % 3
            for side in (1, 0):
                points = []
                for first_index, second_index in (SQUARE if side else SQUARE[::-1]):
                    index = [0, 0, 0]
                    index[axis] = side
                    index[first] = first_index
                    index[second] = second_index
                    points.append(corner(*index))
                self.face(points, surface)

    def strut(self, start, end, side_axis, width, thickness, surface):
        start = np.asarray(start, dtype=float)
        direction = np.asarray(end, dtype=float) - start
        length = np.linalg.norm(direction)
        direction /= length
        side = np.asarray(side_axis, dtype=float)
        side = side - direction * side.dot(direction)
        side /= np.linalg.norm(side)
        up = np.cross(direction, side)
        self.hexahedron(lambda along, across, above: start + direction * length * along + side * thickness * (across - 0.5) + up * width * (above - 0.5), surface)

    def cylinder(self, center, bottom, top, radius, surface, segments=16, caps=True):
        x, y = center
        angles = [2 * math.pi * index / segments for index in range(segments + 1)]
        for index in range(segments):
            normal_0 = (math.cos(angles[index]), math.sin(angles[index]), 0.0)
            normal_1 = (math.cos(angles[index + 1]), math.sin(angles[index + 1]), 0.0)
            points = [(x + radius * normal_0[0], y + radius * normal_0[1], bottom), (x + radius * normal_1[0], y + radius * normal_1[1], bottom), (x + radius * normal_1[0], y + radius * normal_1[1], top), (x + radius * normal_0[0], y + radius * normal_0[1], top)]
            u_0, u_1 = index / segments, (index + 1) / segments
            v_0, v_1 = bottom / surface.tile[1], top / surface.tile[1]
            self.face(points, surface, [(u_0, v_0), (u_1, v_0), (u_1, v_1), (u_0, v_1)], [normal_0, normal_1, normal_1, normal_0])
        if caps:
            ring = [(x + radius * math.cos(angle), y + radius * math.sin(angle)) for angle in angles[:-1]]
            self.face([(ring_x, ring_y, top) for ring_x, ring_y in ring], surface, normals=[(0.0, 0.0, 1.0)] * segments)
            self.face([(ring_x, ring_y, bottom) for ring_x, ring_y in reversed(ring)], surface, normals=[(0.0, 0.0, -1.0)] * segments)

    def i_section(self, low, high, depth_axis, width_axis, surface, flange=0.02, web=0.012):
        low = np.asarray(low, dtype=float)
        high = np.asarray(high, dtype=float)
        for side in (0, 1):
            flange_low, flange_high = low.copy(), high.copy()
            if side == 0:
                flange_high[depth_axis] = low[depth_axis] + flange
            else:
                flange_low[depth_axis] = high[depth_axis] - flange
            self.box(flange_low, flange_high, surface, mapping="none")
        web_low, web_high = low.copy(), high.copy()
        web_low[depth_axis] += flange
        web_high[depth_axis] -= flange
        middle = (low[width_axis] + high[width_axis]) / 2
        web_low[width_axis] = middle - web / 2
        web_high[width_axis] = middle + web / 2
        self.box(web_low, web_high, surface, mapping="none")

    def build(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        for surface_material in self.materials:
            mesh.materials.append(surface_material)
        mesh.polygons.foreach_set("material_index", self.face_materials)
        mesh.polygons.foreach_set("use_smooth", [True] * len(self.faces))
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", [component for uv in self.uvs for component in uv])
        mesh.normals_split_custom_set(self.normals)
        mesh.update()
        return mesh


def add_object(name, data, segmentation_class, location=(0.0, 0.0, 0.0), rotation=0.0):
    result = bpy.data.objects.new(name, data.build(name) if isinstance(data, MeshBuilder) else data)
    result.location = location
    result.rotation_euler = (0.0, 0.0, rotation)
    bpy.context.scene.collection.objects.link(result)
    result["rl_tools"] = {"segmentation_class": SEGMENTATION_CLASSES.index(segmentation_class)}
    return result


def wall_point(wall, along, depth, height):
    along_axis, normal_axis, interior, inward = WALLS[wall]
    point = [0.0, 0.0, height]
    point[along_axis] = along
    point[normal_axis] = interior + inward * depth
    return point


def wall_box(builder, wall, along, depth, height, surface, mapping="world", swap=False):
    first = wall_point(wall, along[0], depth[0], height[0])
    second = wall_point(wall, along[1], depth[1], height[1])
    builder.box(np.minimum(first, second), np.maximum(first, second), surface, mapping, swap)


def wall_frame(wall):
    _, normal_axis, _, inward = WALLS[wall]
    normal = np.zeros(3)
    normal[normal_axis] = inward
    right = np.cross(-normal, (0.0, 0.0, 1.0))
    return right, normal


def clip_polygon(points, direction, offset):
    result = []
    for index, current in enumerate(points):
        previous = points[index - 1]
        current_inside = np.dot(direction, current) <= offset
        previous_inside = np.dot(direction, previous) <= offset
        if current_inside != previous_inside:
            fraction = (offset - np.dot(direction, previous)) / (np.dot(direction, current) - np.dot(direction, previous))
            result.append(previous + (current - previous) * fraction)
        if current_inside:
            result.append(current)
    return result


def floor_rectangle(builder, x, y, surface):
    builder.face([(x[0], y[0], MARKING_HEIGHT), (x[1], y[0], MARKING_HEIGHT), (x[1], y[1], MARKING_HEIGHT), (x[0], y[1], MARKING_HEIGHT)], surface)


def outline(builder, x, y, surface):
    floor_rectangle(builder, x, (y[0], y[0] + MARKING_WIDTH), surface)
    floor_rectangle(builder, x, (y[1] - MARKING_WIDTH, y[1]), surface)
    floor_rectangle(builder, (x[0], x[0] + MARKING_WIDTH), (y[0] + MARKING_WIDTH, y[1] - MARKING_WIDTH), surface)
    floor_rectangle(builder, (x[1] - MARKING_WIDTH, x[1]), (y[0] + MARKING_WIDTH, y[1] - MARKING_WIDTH), surface)


def hatch(builder, x, y, surface, period=0.5, stripe=0.25):
    outline(builder, x, y, surface)
    inner = [np.array(point) for point in ((x[0] + MARKING_WIDTH, y[0] + MARKING_WIDTH), (x[1] - MARKING_WIDTH, y[0] + MARKING_WIDTH), (x[1] - MARKING_WIDTH, y[1] - MARKING_WIDTH), (x[0] + MARKING_WIDTH, y[1] - MARKING_WIDTH))]
    diagonal = np.array([1.0, 1.0])
    start = math.floor((x[0] + y[0]) / period) * period
    offset = start
    while offset < x[1] + y[1]:
        band = clip_polygon(clip_polygon(inner, diagonal, offset + stripe), -diagonal, -offset)
        area = 0.5 * abs(sum(first[0] * second[1] - second[0] * first[1] for first, second in zip(band, band[1:] + band[:1])))
        if area > 1e-6:
            builder.face([(point[0], point[1], MARKING_HEIGHT) for point in band], surface)
        offset += period


def build_floor(rng, surface_table):
    builder = MeshBuilder()
    for column in range(int(LENGTH / BAY)):
        for row in range(int(WIDTH / BAY)):
            x, y = -HALF_LENGTH + column * BAY, -HALF_WIDTH + row * BAY
            uvs = [np.array(uv, dtype=float) for uv in SQUARE]
            for _ in range(rng.integers(4)):
                uvs = [np.array((1.0 - uv[1], uv[0])) for uv in uvs]
            if rng.integers(2):
                uvs = [np.array((1.0 - uv[0], uv[1])) for uv in uvs]
            surface = surface_table[f"concrete_floor_{rng.integers(2)}"]
            builder.face([(x, y, 0.0), (x + BAY, y, 0.0), (x + BAY, y + BAY, 0.0), (x, y + BAY, 0.0)], surface, [tuple(uv) for uv in uvs], [(0.0, 0.0, 1.0)] * 4)
    paint = surface_table["paint_yellow"]
    outline(builder, FLIGHT_AREA[0], FLIGHT_AREA[1], paint)
    for center in DOCK_DOORS:
        hatch(builder, (center - DOCK_DOOR_WIDTH / 2, center + DOCK_DOOR_WIDTH / 2), (-HALF_WIDTH + 0.05, -HALF_WIDTH + DOCK_ZONE_DEPTH), paint)
    add_object("floor", builder, "floor")


def build_walls(surface_table):
    for wall, (along_axis, _, _, _) in WALLS.items():
        builder = MeshBuilder()
        extent = HALF_LENGTH + WALL_THICKNESS if along_axis == 0 else HALF_WIDTH
        wall_box(builder, wall, (-extent, extent), (-WALL_THICKNESS, PLINTH_PROTRUSION), (-FOUNDATION_DEPTH, PLINTH_HEIGHT), surface_table["plinth"])
        wall_box(builder, wall, (-extent, extent), (-WALL_THICKNESS, 0.0), (PLINTH_HEIGHT, HEIGHT + ROOF_THICKNESS), surface_table["cladding"])
        if along_axis == 0:
            wall_box(builder, wall, (-HALF_LENGTH, HALF_LENGTH), (0.0, 0.02), DAYLIGHT_BAND, surface_table["daylight"], mapping="none")
        add_object(f"wall_{wall}", builder, "wall")
    builder = MeshBuilder()
    builder.box((-HALF_LENGTH - WALL_THICKNESS, -HALF_WIDTH - WALL_THICKNESS, HEIGHT), (HALF_LENGTH + WALL_THICKNESS, HALF_WIDTH + WALL_THICKNESS, HEIGHT + ROOF_THICKNESS), surface_table["roof"])
    add_object("roof", builder, "ceiling")


def column_span(center, limit):
    low = min(max(center - COLUMN_WIDTH / 2, -limit), limit - COLUMN_WIDTH)
    return low, low + COLUMN_WIDTH


def build_structure(surface_table):
    builder = MeshBuilder()
    steel = surface_table["steel"]
    frames = [-HALF_LENGTH + index * BAY for index in range(int(LENGTH / BAY) + 1)]
    for wall in ("north", "south"):
        _, normal_axis, _, _ = WALLS[wall]
        for x in frames:
            low, high = column_span(x, HALF_LENGTH)
            first, second = wall_point(wall, low, 0.0, 0.0), wall_point(wall, high, COLUMN_DEPTH, RAFTER_BOTTOM)
            builder.i_section(np.minimum(first, second), np.maximum(first, second), normal_axis, 0, steel)
        for bay_start in (frames[0], frames[-2]):
            for low_height, high_height in ((0.5, RAFTER_BOTTOM - 0.2), (RAFTER_BOTTOM - 0.2, 0.5)):
                builder.strut(wall_point(wall, bay_start + COLUMN_WIDTH, 0.2, low_height), wall_point(wall, bay_start + BAY - COLUMN_WIDTH, 0.2, high_height), (0.0, 1.0, 0.0), 0.03, 0.03, steel)
    for wall in ("east", "west"):
        _, normal_axis, _, _ = WALLS[wall]
        for y in (-BAY, 0.0, BAY):
            low, high = column_span(y, HALF_WIDTH)
            first, second = wall_point(wall, low, 0.0, 0.0), wall_point(wall, high, COLUMN_DEPTH * 0.75, RAFTER_BOTTOM)
            builder.i_section(np.minimum(first, second), np.maximum(first, second), normal_axis, 1, steel)
    for x in frames:
        x_low, x_high = column_span(x, HALF_LENGTH)
        middle = (x_low + x_high) / 2
        builder.i_section((middle - 0.12, -HALF_WIDTH, RAFTER_BOTTOM), (middle + 0.12, HALF_WIDTH, PURLIN_BOTTOM), 2, 0, steel)
    for index in range(int(WIDTH / PURLIN_SPACING)):
        y = -HALF_WIDTH + PURLIN_SPACING * (index + 0.5)
        builder.box((-HALF_LENGTH, y - 0.035, PURLIN_BOTTOM), (HALF_LENGTH, y + 0.035, HEIGHT), surface_table["galvanized"], mapping="none")
    add_object("steel_frame", builder, "structure")


def build_lights(surface_table):
    builder = MeshBuilder()
    builder.cylinder((0.0, 0.0), 0.0, 0.02, LIGHT_RADIUS, surface_table["lens"], segments=24)
    builder.cylinder((0.0, 0.0), 0.02, 0.17, LIGHT_RADIUS + 0.03, surface_table["fixture"], segments=24)
    builder.cylinder((0.0, 0.0), 0.17, 0.27, 0.08, surface_table["fixture"], segments=12)
    builder.cylinder((0.0, 0.0), 0.27, HEIGHT - LIGHT_LENS_HEIGHT, 0.012, surface_table["galvanized"], segments=8, caps=False)
    mesh = builder.build("high_bay_light")
    light = bpy.data.lights.new("high_bay_light", type="SPOT")
    light.energy = LIGHT_INTENSITY
    light.spot_size = LIGHT_CONE
    light.spot_blend = LIGHT_CONE_BLEND
    for index, (x, y) in enumerate(LIGHT_POSITIONS):
        fixture = add_object(f"light_{index + 1:02d}", mesh, "light", (x, y, LIGHT_LENS_HEIGHT))
        emitter = bpy.data.objects.new(f"light_{index + 1:02d}_emitter", light)
        emitter.parent = fixture
        # below the lens: an emitter inside the housing would be occluded for every shadow ray
        emitter.location = (0.0, 0.0, -0.05)
        bpy.context.scene.collection.objects.link(emitter)


def glyph_boxes(builder, text, origin, right, up, pixel, depth, surface):
    column_offset = 0
    for character in text:
        for row_index, row in enumerate(GLYPHS[character]):
            column = 0
            while column < len(row):
                if row[column] == "1":
                    end = column
                    while end < len(row) and row[end] == "1":
                        end += 1
                    left, bottom = (column_offset + column) * pixel, (6 - row_index) * pixel
                    builder.hexahedron(lambda horizontal, vertical, outward: origin + right * (left + horizontal * (end - column) * pixel) + up * (bottom + vertical * pixel) + depth * outward, surface)
                    column = end
                else:
                    column += 1
        column_offset += 6


def build_sign(name, wall, along, bottom, text, pixel, margin, panel_surface, letter_surface):
    builder = MeshBuilder()
    right, normal = wall_frame(wall)
    width = (len(text) * 6 - 1) * pixel + 2 * margin
    height = 7 * pixel + 2 * margin
    center = np.array(wall_point(wall, along, 0.0, bottom))
    first = center - right * width / 2
    second = center + right * width / 2 + normal * 0.02 + np.array((0.0, 0.0, height))
    builder.box(np.minimum(first, second), np.maximum(first, second), panel_surface, mapping="none")
    origin = center - right * (width / 2 - margin) + np.array((0.0, 0.0, margin)) + normal * 0.02
    glyph_boxes(builder, text, origin, right, np.array((0.0, 0.0, 1.0)), pixel, normal * 0.01, letter_surface)
    add_object(name, builder, "sign")


def build_signs(surface_table):
    for wall, letter in (("north", "A"), ("east", "B"), ("south", "C"), ("west", "D")):
        along_axis = WALLS[wall][0]
        half = HALF_LENGTH if along_axis == 0 else HALF_WIDTH
        centers = [-half + BAY * (index + 0.5) for index in range(int(2 * half / BAY))]
        for index, center in enumerate(centers):
            build_sign(f"sign_{letter}{index + 1}", wall, center, SIGN_HEIGHT, f"{letter}{index + 1}", 0.08, 0.12, surface_table[f"sign_{wall}"], surface_table["sign_white"])


def build_dock_doors(surface_table):
    for index, center in enumerate(DOCK_DOORS):
        builder = MeshBuilder()
        half = DOCK_DOOR_WIDTH / 2
        wall_box(builder, "south", (center - half, center + half), (0.0, DOOR_DEPTH + 0.03), (0.0, DOCK_DOOR_HEIGHT), surface_table["shutter"], swap=True)
        for side in (-1.0, 1.0):
            wall_box(builder, "south", (center + side * half, center + side * (half + 0.1)), (0.0, DOOR_DEPTH + 0.12), (0.0, DOCK_DOOR_HEIGHT + 0.15), surface_table["galvanized"], mapping="none")
        wall_box(builder, "south", (center - half - 0.15, center + half + 0.15), (0.0, 0.45), (DOCK_DOOR_HEIGHT + 0.15, DOCK_DOOR_HEIGHT + 0.7), surface_table["galvanized"], mapping="none")
        wall_box(builder, "south", (center - half, center + half), (DOOR_DEPTH + 0.03, DOOR_DEPTH + 0.06), (0.0, 0.06), surface_table["rubber"], mapping="none")
        wall_box(builder, "south", (center + half + 0.25, center + half + 0.45), (0.0, 0.1), (1.2, 1.5), surface_table["cabinet"], mapping="none")
        wall_box(builder, "south", (center + half + 0.32, center + half + 0.38), (0.1, 0.12), (1.38, 1.44), surface_table["indicator_green"], mapping="none")
        add_object(f"dock_door_{index + 1}", builder, "door")
        bollards = MeshBuilder()
        for side in (-1.0, 1.0):
            position = wall_point("south", center + side * (half + 0.35), 0.45, 0.0)
            bollards.cylinder((position[0], position[1]), 0.0, 1.1, 0.1, surface_table["hazard_bands"], segments=16)
        add_object(f"dock_bollards_{index + 1}", bollards, "barrier")


def build_personnel_doors(surface_table):
    for index, (wall, center) in enumerate(PERSONNEL_DOORS):
        builder = MeshBuilder()
        right, _ = wall_frame(wall)
        handedness = 1.0 if right[WALLS[wall][0]] > 0 else -1.0
        wall_box(builder, wall, (center - 0.5, center + 0.5), (0.0, DOOR_DEPTH + 0.04), (0.0, 2.2), surface_table["door"], mapping="none")
        for side in (-1.0, 1.0):
            wall_box(builder, wall, (center + side * 0.5, center + side * 0.58), (0.0, DOOR_DEPTH + 0.06), (0.0, 2.28), surface_table["dark_steel"], mapping="none")
        wall_box(builder, wall, (center - 0.58, center + 0.58), (0.0, DOOR_DEPTH + 0.06), (2.2, 2.28), surface_table["dark_steel"], mapping="none")
        wall_box(builder, wall, (center + handedness * 0.3, center + handedness * 0.42), (DOOR_DEPTH + 0.04, DOOR_DEPTH + 0.1), (1.0, 1.05), surface_table["galvanized"], mapping="none")
        wall_box(builder, wall, (center - 0.42, center + 0.42), (DOOR_DEPTH + 0.04, DOOR_DEPTH + 0.09), (0.95, 1.0), surface_table["galvanized"], mapping="none")
        add_object(f"personnel_door_{index + 1}", builder, "door")
        build_sign(f"exit_sign_{index + 1}", wall, center, 2.45, "EXIT", 0.025, 0.05, surface_table["exit_green"], surface_table["exit_letters"])


def pallet_mesh(name, surface):
    builder = MeshBuilder()
    half_width, half_length = PALLET_WIDTH / 2, PALLET_LENGTH / 2
    for x in (-0.34, 0.0, 0.34):
        builder.box((x - 0.06, -half_length, 0.0), (x + 0.06, half_length, 0.022), surface, swap=True)
        for y in (-0.54, 0.0, 0.54):
            builder.box((x - 0.06, y - 0.06, 0.022), (x + 0.06, y + 0.06, 0.1), surface)
    for y in (-0.54, 0.0, 0.54):
        builder.box((-half_width, y - 0.06, 0.1), (half_width, y + 0.06, 0.122), surface)
    for x, board_width in ((-0.3275, 0.145), (-0.16, 0.1), (0.0, 0.145), (0.16, 0.1), (0.3275, 0.145)):
        builder.box((x - board_width / 2, -half_length, 0.122), (x + board_width / 2, half_length, PALLET_HEIGHT), surface, swap=True)
    return builder.build(name)


def load_mesh(name, rng, surface_table, maximum_height):
    builder = MeshBuilder()
    height = rng.uniform(0.6 * maximum_height, maximum_height)
    if rng.random() < 0.2:
        builder.box((-PALLET_WIDTH / 2 + 0.01, -PALLET_LENGTH / 2 + 0.01, PALLET_HEIGHT), (PALLET_WIDTH / 2 - 0.01, PALLET_LENGTH / 2 - 0.01, PALLET_HEIGHT + height), surface_table["stretch_wrap"], mapping="none")
        return builder.build(name)
    size = ((0.4, 0.3, 0.25), (0.4, 0.4, 0.3), (0.4, 0.6, 0.35), (0.2, 0.3, 0.2), (0.4, 0.3, 0.3))[rng.integers(5)]
    counts = (int(PALLET_WIDTH // size[0]), int(PALLET_LENGTH // size[1]), max(1, int(height // size[2])))
    gap = 0.006
    for layer in range(counts[2]):
        for column in range(counts[0]):
            for row in range(counts[1]):
                if layer == counts[2] - 1 and counts[2] > 1 and rng.random() < 0.3:
                    continue
                x = -counts[0] * size[0] / 2 + column * size[0] + rng.uniform(-0.004, 0.004)
                y = -counts[1] * size[1] / 2 + row * size[1] + rng.uniform(-0.004, 0.004)
                z = PALLET_HEIGHT + layer * size[2]
                builder.box((x + gap, y + gap, z), (x + size[0] - gap, y + size[1] - gap, z + size[2] - gap), surface_table[f"cardboard_{rng.integers(3)}"], mapping="atlas")
    return builder.build(name)


class Inventory:
    def __init__(self, rng, surface_table):
        self.rng = rng
        self.pallets = [pallet_mesh("pallet", surface_table["wood"]), pallet_mesh("pallet_weathered", surface_table["wood_weathered"])]
        self.tall_loads = [load_mesh(f"load_tall_{index}", rng, surface_table, 1.35) for index in range(8)]
        self.short_loads = [load_mesh(f"load_short_{index}", rng, surface_table, 0.8) for index in range(4)]
        self.count = 0

    def pallet(self, location, rotation, load=None):
        self.count += 1
        add_object(f"pallet_{self.count:03d}", self.pallets[self.rng.integers(len(self.pallets))], "pallet", location, rotation)
        if load is not None:
            variants = self.tall_loads if load == "tall" else self.short_loads
            add_object(f"goods_{self.count:03d}", variants[self.rng.integers(len(variants))], "goods", location, rotation + math.pi * self.rng.integers(2))

    def stack(self, location, rotation, count):
        for level in range(count):
            self.pallet((location[0], location[1], level * PALLET_HEIGHT), rotation)


def build_racks(surface_table, inventory):
    back = HALF_WIDTH - RACK_BACK_DEPTH
    front = back - RACK_FRAME_DEPTH
    pitch = RACK_BEAM_LENGTH + RACK_UPRIGHT
    for run_index, start in enumerate(RACK_RUNS):
        builder = MeshBuilder()
        uprights = [start + index * pitch for index in range(RACK_BAYS + 1)]
        for x in uprights:
            for y in (front, back - RACK_UPRIGHT):
                builder.box((x, y, 0.0), (x + RACK_UPRIGHT, y + RACK_UPRIGHT, RACK_HEIGHT), surface_table["rack_upright"], mapping="none")
                builder.box((x - 0.02, y - 0.02, 0.0), (x + RACK_UPRIGHT + 0.02, y + RACK_UPRIGHT + 0.02, 0.01), surface_table["rack_upright"], mapping="none")
            center = x + RACK_UPRIGHT / 2
            levels = np.linspace(0.15, RACK_HEIGHT - 0.1, 7)
            for level_index, height in enumerate(levels):
                builder.strut((center, front + RACK_UPRIGHT, height), (center, back - RACK_UPRIGHT, height), (1.0, 0.0, 0.0), 0.03, 0.025, surface_table["rack_upright"])
                if level_index + 1 < len(levels):
                    low_y, high_y = (front + RACK_UPRIGHT, back - RACK_UPRIGHT) if level_index % 2 == 0 else (back - RACK_UPRIGHT, front + RACK_UPRIGHT)
                    builder.strut((center, low_y, height), (center, high_y, levels[level_index + 1]), (1.0, 0.0, 0.0), 0.03, 0.025, surface_table["rack_upright"])
        for x in uprights[:-1]:
            for top in RACK_BEAM_LEVELS:
                for y in (front, back - 0.05):
                    builder.box((x + RACK_UPRIGHT, y, top - 0.11), (x + pitch, y + 0.05, top), surface_table["rack_beam"], mapping="none")
        add_object(f"rack_{run_index + 1}", builder, "rack")
        center_y = (front + back) / 2
        for x in uprights[:-1]:
            for level, base in enumerate((0.0, *RACK_BEAM_LEVELS)):
                for slot in range(3):
                    if inventory.rng.random() < RACK_OCCUPANCY:
                        slot_x = x + RACK_UPRIGHT + RACK_BEAM_LENGTH * (slot + 0.5) / 3
                        inventory.pallet((slot_x, center_y, base), 0.0, "short" if level == len(RACK_BEAM_LEVELS) else "tall")


def build_drums(builder, positions, base, surface_table):
    for x, y in positions:
        builder.cylinder((x, y), base, base + 0.88, 0.29, surface_table["drum"], segments=20)
        for height in (0.29, 0.59):
            builder.cylinder((x, y), base + height, base + height + 0.025, 0.3, surface_table["drum"], segments=20, caps=False)


def build_tote(builder, x, y, surface_table):
    builder.box((x - 0.6, y - 0.5, 0.0), (x + 0.6, y + 0.5, 0.15), surface_table["dark_steel"], mapping="none")
    builder.box((x - 0.56, y - 0.46, 0.15), (x + 0.56, y + 0.46, 1.1), surface_table["tote"], mapping="none")
    builder.cylinder((x, y), 1.1, 1.16, 0.15, surface_table["dark_steel"], segments=16)
    bar = 0.012
    for index in range(6):
        fraction = index / 5
        for side in (-1.0, 1.0):
            bar_x = x - 0.58 + 1.16 * fraction
            builder.box((bar_x - bar, y + side * 0.48 - bar, 0.15), (bar_x + bar, y + side * 0.48 + bar, 1.15), surface_table["galvanized"], mapping="none")
            bar_y = y - 0.48 + 0.96 * fraction
            builder.box((x + side * 0.58 - bar, bar_y - bar, 0.15), (x + side * 0.58 + bar, bar_y + bar, 1.15), surface_table["galvanized"], mapping="none")
    for height in (0.45, 0.8, 1.15):
        for side in (-1.0, 1.0):
            builder.box((x - 0.58, y + side * 0.48 - bar, height - bar), (x + 0.58, y + side * 0.48 + bar, height + bar), surface_table["galvanized"], mapping="none")
            builder.box((x + side * 0.58 - bar, y - 0.48, height - bar), (x + side * 0.58 + bar, y + 0.48, height + bar), surface_table["galvanized"], mapping="none")


def build_south_clutter(surface_table, inventory):
    depth = -HALF_WIDTH + COLUMN_DEPTH + 0.05 + PALLET_WIDTH / 2
    for x, count in ((-16.9, 7), (-15.5, 10), (-14.1, 4)):
        inventory.stack((x, depth), math.pi / 2, count)
    for x in (-12.85, -6.0, -4.6, 0.2):
        inventory.pallet((x, depth, 0.0), math.pi / 2, "tall")
    inventory.stack((-1.2, depth), math.pi / 2, 5)
    totes = MeshBuilder()
    for x in (12.2, 13.6):
        build_tote(totes, x, -HALF_WIDTH + COLUMN_DEPTH + 0.05 + 0.5, surface_table)
    add_object("ibc_totes", totes, "container")
    inventory.pallet((15.3, depth, 0.0), math.pi / 2)
    drums = MeshBuilder()
    build_drums(drums, [(15.0, depth), (15.6, depth)], PALLET_HEIGHT, surface_table)
    build_drums(drums, [(16.8, depth - 0.05), (17.45, depth + 0.1)], 0.0, surface_table)
    add_object("drums", drums, "container")


def build_west_clutter(surface_table):
    cabinet = MeshBuilder()
    wall_box(cabinet, "west", (-4.6, -3.4), (0.0, 0.4), (0.0, 2.0), surface_table["cabinet"], mapping="none")
    wall_box(cabinet, "west", (-4.01, -3.99), (0.4, 0.405), (0.1, 1.9), surface_table["dark_steel"], mapping="none")
    wall_box(cabinet, "west", (-3.9, -3.8), (0.4, 0.43), (0.95, 1.15), surface_table["dark_steel"], mapping="none")
    wall_box(cabinet, "west", (-4.45, -4.25), (0.4, 0.42), (1.6, 1.7), surface_table["indicator_green"], mapping="none")
    wall_box(cabinet, "west", (-4.3, -3.7), (0.0, 0.08), (2.0, HEIGHT - 0.2), surface_table["galvanized"], mapping="none")
    add_object("electrical_cabinet", cabinet, "equipment")
    extinguisher = MeshBuilder()
    position = wall_point("west", 1.0, PLINTH_PROTRUSION + 0.1, 0.0)
    wall_box(extinguisher, "west", (0.9, 1.1), (0.0, PLINTH_PROTRUSION + 0.03), (0.85, 0.95), surface_table["dark_steel"], mapping="none")
    extinguisher.cylinder((position[0], position[1]), 0.6, 1.1, 0.08, surface_table["safety_red"], segments=16)
    extinguisher.cylinder((position[0], position[1]), 1.1, 1.18, 0.025, surface_table["dark_steel"], segments=8)
    wall_box(extinguisher, "west", (0.85, 1.15), (0.0, 0.01), (1.4, 1.7), surface_table["safety_red"], mapping="none")
    add_object("fire_extinguisher", extinguisher, "equipment")
    rail = MeshBuilder()
    posts = np.arange(-10.0, 8.0, 1.5)
    for y in posts:
        wall_box(rail, "west", (y - 0.04, y + 0.04), (1.46, 1.54), (0.0, 1.1), surface_table["guard_rail"], mapping="none")
        wall_box(rail, "west", (y - 0.1, y + 0.1), (1.4, 1.6), (0.0, 0.01), surface_table["guard_rail"], mapping="none")
    for height in (0.5, 1.05):
        wall_box(rail, "west", (posts[0] - 0.04, posts[-1] + 0.04), (1.47, 1.53), (height, height + 0.06), surface_table["guard_rail"], mapping="none")
    add_object("guard_rail", rail, "barrier")


def build_east_clutter(rng, surface_table):
    for index, start in enumerate(np.arange(1.0, 8.7, 1.9)):
        shelving = MeshBuilder()
        goods = MeshBuilder()
        end = start + 1.8
        for along in (start, end - 0.04):
            for depth in (0.35, 0.91):
                wall_box(shelving, "east", (along, along + 0.04), (depth, depth + 0.04), (0.0, 2.2), surface_table["shelving"], mapping="none")
        for shelf in (0.1, 0.8, 1.5, 2.15):
            wall_box(shelving, "east", (start, end), (0.35, 0.95), (shelf, shelf + 0.03), surface_table["shelving"], mapping="none")
            if shelf < 2.0:
                along = start + 0.05
                while along < end - 0.35:
                    width = rng.uniform(0.25, 0.5)
                    if rng.random() < 0.7 and along + width < end - 0.05:
                        box_depth = rng.uniform(0.3, 0.55)
                        box_height = rng.uniform(0.2, 0.55)
                        wall_box(goods, "east", (along, along + width), (0.37, 0.37 + box_depth), (shelf + 0.03, shelf + 0.03 + box_height), surface_table[f"cardboard_{rng.integers(3)}"], mapping="atlas")
                    along += width + 0.03
        add_object(f"shelving_{index + 1}", shelving, "rack")
        add_object(f"shelf_goods_{index + 1}", goods, "goods")
    reel = MeshBuilder()
    wall_box(reel, "east", (-2.85, -2.15), (0.0, 0.25), (1.0, 1.7), surface_table["safety_red"], mapping="none")
    wall_box(reel, "east", (-2.75, -2.25), (0.25, 0.26), (1.1, 1.6), surface_table["sign_white"], mapping="none")
    add_object("hose_reel", reel, "equipment")


def build_scene(rng, surface_table):
    build_floor(rng, surface_table)
    build_walls(surface_table)
    build_structure(surface_table)
    build_dock_doors(surface_table)
    build_personnel_doors(surface_table)
    build_signs(surface_table)
    build_lights(surface_table)
    inventory = Inventory(rng, surface_table)
    build_racks(surface_table, inventory)
    build_south_clutter(surface_table, inventory)
    build_west_clutter(surface_table)
    build_east_clutter(rng, surface_table)
    bpy.context.scene["rl_tools"] = {
        "environment": {"mode": "solid", "ambient": [AMBIENT] * 3, "background": [0.0, 0.0, 0.0]},
        "segmentation": {"taxonomy": SEGMENTATION_TAXONOMY, "classes": {name: index for index, name in enumerate(SEGMENTATION_CLASSES)}},
    }


def main():
    parser = argparse.ArgumentParser(prog="blender -b --factory-startup -P warehouse.py --")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as directory:
        build_scene(rng, surfaces(rng, Path(directory)))
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(arguments.output), export_format="GLB", export_yup=True, export_extras=True, export_lights=True, export_import_convert_lighting_mode="RAW", export_image_format="AUTO")


main()
