import argparse
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SEED = 0
HALF_SIZE = 36.0
CORE_HALF_SIZE = 25.0
SUPERELLIPSE_EXPONENT = 6.0
RIM_HEIGHT = 5.5
GROUND_SPACING = 0.5
GROUND_TEXTURE_SIZE = 4096
GROUND_NORMAL_SIZE = 2048
JPEG_QUALITY = 90
FIELD_SIZE = 512
AO_GRID_SIZE = 512
AO_GROUND_RAYS = 24
AO_PART_RAYS = 12
VISIBILITY_REFERENCE = 0.1
VISIBILITY_GAMMA = 0.55
LIGHT_FACTOR_MIN = 0.3
LIGHT_FACTOR_MAX = 2.4
TRUNK_FACTOR_MAX = 1.7
BANDS = 24
BAND_HEIGHT = 32
BAND_PADDING = 3
ATLAS_WIDTH = 128
TRUNK_TINTS = 10
BARK_HEIGHT_SPAN = 32.0
LOG_TEXTURE_LENGTH = 4.0
SKY = (0.78, 0.85, 0.94)
BOUNCE = (0.1, 0.13, 0.08)
SKY_TINT = (0.84, 0.92, 1.0)
SKY_BRIGHTNESS = 1.45
SKY_AMBIENT = 0.35
SKY_RINGS = ((90.0, 1), (40.0, 6))
SUN_ELEVATION = math.radians(38.0)
SUN_AZIMUTH = math.radians(-140.0)
SUN_DISTANCE = 3000.0
SUN_IRRADIANCE = 13.0
SUN_COLOR = (1.0, 0.9, 0.76)
SUN_SPREAD = math.radians(0.6)
MATURE_DENSITY = 0.05
YOUNG_DENSITY = 0.14
MIDSTOREY_COUNT = 90
SNAG_COUNT = 7
LOG_COUNT = 14
BOULDER_FIELD_ROCKS = 14
SCATTERED_ROCKS = 22
STUMP_COUNT = 14
SPRUCE_SAPLINGS = 70
BIRCH_SAPLINGS = 12
GROUND_COVER = (("fern", 420, 20000), ("shrub", 1400, 40000), ("branch", 220, 4000), ("grass", 1300, 60000), ("cushion", 320, 30000))
BACKDROP_DISTANCE = 2.0
BACKDROP_TOP = 26.0
BACKDROP_SPAN = (-4.0, 34.0)
BACKDROP_TILE = 24.0
SPAWN_HALF_SIZE = 24.0
SPAWN_CELL = 4.0
SPAWN_CLEARANCE = 1.0
SPAWN_HEIGHT = 7.0
TRAIL_POINTS = ((-40.0, -10.0), (-35.0, -7.0), (-29.0, -12.0), (-21.0, -9.0), (-13.0, -11.0), (-5.0, -6.0), (3.0, -3.5), (10.0, -3.0), (16.0, 1.0), (22.0, 6.0), (29.0, 4.0), (34.0, 9.0), (40.0, 7.0))
TRAIL_HALF_WIDTH = 0.6
CLEARING_CENTER = (6.0, 5.0)
CLEARING_RADIUS = 6.5
WINDTHROW_BASE = (0.5, 6.5)
WINDTHROW_AZIMUTH = math.radians(10.0)
WINDTHROW_LENGTH = 18.0
BOULDER_FIELD = (-15.0, 13.0)
CELL_SIZE = 12.0
BOUGH_START = 0.05
SEGMENTATION_TAXONOMY = "rl-tools-forest"
SEGMENTATION_CLASSES = ("unknown", "ground", "tree", "snag", "sapling", "understory", "log", "stump", "rock", "litter", "backdrop")
TINTED = ("bark_spruce", "bark_birch", "bark_snag", "log_bark")
UP = np.array([0.0, 0.0, 1.0])
BAND_FACTORS = LIGHT_FACTOR_MIN * (LIGHT_FACTOR_MAX / LIGHT_FACTOR_MIN) ** (np.arange(BANDS) / (BANDS - 1))
TINT_FACTORS = LIGHT_FACTOR_MIN * (TRUNK_FACTOR_MAX / LIGHT_FACTOR_MIN) ** (np.arange(TRUNK_TINTS) / (TRUNK_TINTS - 1))


def smoothstep(edge_0, edge_1, x):
    t = np.clip((np.asarray(x, float) - edge_0) / (edge_1 - edge_0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def linear_to_srgb(color):
    color = np.clip(color, 0.0, 1.0)
    return np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)


def normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def direction(azimuth):
    return np.array([math.cos(azimuth), math.sin(azimuth), 0.0])


def ramp(s, stops):
    positions = np.array([stop[0] for stop in stops])
    colors = np.array([stop[1] for stop in stops], float)
    return np.stack([np.interp(s, positions, colors[:, channel]) for channel in range(3)], -1)


def lerp(a, b, weight):
    weight = np.asarray(weight, float)
    return a + (np.asarray(b, float) - a) * (weight[..., None] if weight.ndim else weight)


def superellipse(x, y):
    return (np.abs(x) ** SUPERELLIPSE_EXPONENT + np.abs(y) ** SUPERELLIPSE_EXPONENT) ** (1 / SUPERELLIPSE_EXPONENT)


def clearing_depth(x, y):
    dx, dy = np.asarray(x, float) - CLEARING_CENTER[0], np.asarray(y, float) - CLEARING_CENTER[1]
    angle = np.arctan2(dy, dx)
    return CLEARING_RADIUS * (1 + 0.16 * np.sin(3 * angle + 0.7) + 0.08 * np.sin(5 * angle + 2.1)) - np.hypot(dx, dy)


def gap_proximity(x, y, trail_distance):
    return np.maximum(np.exp(-np.maximum(trail_distance - 1.5, 0.0) / 4), np.exp(-np.maximum(-clearing_depth(x, y), 0.0) / 4))


def atlas_u(s):
    return (0.5 + np.clip(s, 0.0, 1.0) * (ATLAS_WIDTH - 1)) / ATLAS_WIDTH


def light_factor(visibility, maximum=LIGHT_FACTOR_MAX):
    return np.clip((visibility / VISIBILITY_REFERENCE) ** VISIBILITY_GAMMA, LIGHT_FACTOR_MIN, maximum)


def nearest_factor(factor, factors):
    return np.argmin(np.abs(np.log(factor)[:, None] - np.log(factors)[None, :]), axis=1)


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


def coordinates(size):
    centers = (np.arange(size) + 0.5) * 2 * HALF_SIZE / size
    return np.meshgrid(centers - HALF_SIZE, HALF_SIZE - centers)


def upsample(field, size):
    count = field.shape[0]
    coordinate = np.clip((np.arange(size) + 0.5) * count / size - 0.5, 0, count - 1)
    index = np.minimum(np.floor(coordinate).astype(np.int64), count - 2)
    fraction = coordinate - index
    rows = field[index] * (1 - fraction)[:, None] + field[index + 1] * fraction[:, None]
    return rows[:, index] * (1 - fraction)[None, :] + rows[:, index + 1] * fraction[None, :]


def image(name, pixels, directory, color, quality=None):
    height, width = pixels.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] = pixels
    result = bpy.data.images.new(name, width, height, alpha=False)
    result.colorspace_settings.name = "sRGB" if color else "Non-Color"
    result.pixels.foreach_set(np.flipud(rgba).ravel())
    result.filepath_raw = str(directory / f"{name}.{'png' if quality is None else 'jpg'}")
    result.file_format = "PNG" if quality is None else "JPEG"
    result.save(quality=quality or 90)
    return result


class ValueNoise:
    def __init__(self, rng, cell):
        self.cell = cell
        self.count = int(math.ceil(2 * (HALF_SIZE + 2) / cell)) + 2
        self.grid = rng.random((self.count, self.count))

    def __call__(self, x, y):
        gx = (np.asarray(x, float) + HALF_SIZE + 2) / self.cell
        gy = (np.asarray(y, float) + HALF_SIZE + 2) / self.cell
        ix = np.clip(np.floor(gx).astype(np.int64), 0, self.count - 2)
        iy = np.clip(np.floor(gy).astype(np.int64), 0, self.count - 2)
        fx = smoothstep(0.0, 1.0, gx - ix)
        fy = smoothstep(0.0, 1.0, gy - iy)
        grid = self.grid
        return (grid[ix, iy] * (1 - fx) + grid[ix + 1, iy] * fx) * (1 - fy) + (grid[ix, iy + 1] * (1 - fx) + grid[ix + 1, iy + 1] * fx) * fy


class Trail:
    def __init__(self):
        points = np.array(TRAIL_POINTS)
        padded = np.vstack([points[:1], points, points[-1:]])
        t = np.linspace(0.0, 1.0, 24, endpoint=False)[:, None]
        pieces = [0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3) for p0, p1, p2, p3 in zip(padded[:-3], padded[1:-2], padded[2:-1], padded[3:])]
        polyline = np.vstack(pieces + [points[-1:]])
        self.start = polyline[:-1]
        self.direction = polyline[1:] - polyline[:-1]
        self.length_squared = (self.direction ** 2).sum(1)

    def distance(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        points = np.stack([x.ravel(), y.ravel()], 1)
        result = np.empty(len(points))
        for first in range(0, len(points), 2048):
            offset = points[first:first + 2048, None, :] - self.start[None]
            t = np.clip((offset * self.direction).sum(-1) / self.length_squared, 0.0, 1.0)
            result[first:first + 2048] = np.sqrt(((offset - t[..., None] * self.direction) ** 2).sum(-1).min(1))
        return result.reshape(x.shape)


class Terrain:
    def __init__(self, rng, trail):
        self.trail = trail
        self.detail = ValueNoise(rng, 5.0)
        self.micro = ValueNoise(rng, 1.6)
        self.phase = rng.uniform(0.0, 2 * math.pi, 3)
        self.pit = np.array(WINDTHROW_BASE) - 0.9 * direction(WINDTHROW_AZIMUTH)[:2]

    def height(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        broad = 0.8 * np.sin(0.055 * x + self.phase[0]) * np.cos(0.045 * y + self.phase[1]) + 0.35 * np.sin(0.12 * x - 0.09 * y + self.phase[2])
        local = 0.7 * (self.detail(x, y) - 0.5) + 0.16 * (self.micro(x, y) - 0.5)
        rim = RIM_HEIGHT * smoothstep(CORE_HALF_SIZE, HALF_SIZE, superellipse(x, y)) ** 1.5
        trail = -0.08 * np.exp(-(self.trail.distance(x, y) / 0.7) ** 2)
        pit = -0.45 * np.exp(-((x - self.pit[0]) ** 2 + (y - self.pit[1]) ** 2) / 1.3 ** 2)
        return broad + local + rim + trail + pit

    def normal(self, x, y, step=0.25):
        dx = (self.height(x + step, y) - self.height(x - step, y)) / (2 * step)
        dy = (self.height(x, y + step) - self.height(x, y - step)) / (2 * step)
        return normalize(np.stack([-dx, -dy, np.ones_like(dx)], -1))

    def point(self, x, y, lift=0.0):
        return np.array([x, y, float(self.height(x, y)) + lift])


class Occupancy:
    def __init__(self):
        self.data = np.zeros((32768, 4))
        self.count = 0

    def fits(self, x, y, hard, spacing=0.0, margin=0.0):
        data = self.data[:self.count]
        distance = np.hypot(data[:, 0] - x, data[:, 1] - y)
        required = hard + data[:, 2] + margin
        if spacing > 0:
            required = np.where(data[:, 3] > 0, spacing + data[:, 3], required)
        return bool(np.all(distance >= required))

    def add(self, x, y, hard, spacing=0.0):
        self.data[self.count] = (x, y, hard, spacing)
        self.count += 1


class Part:
    def __init__(self):
        self.chunks = []
        self.count = 0
        self.bands = []
        self.tint_points = []

    def add(self, positions, normals, uvs, triangles, material):
        positions = np.asarray(positions, float).reshape(-1, 3)
        normals = np.asarray(normals, float)
        normals = normals.reshape(-1, 3) if normals.size == positions.size else np.broadcast_to(normals, positions.shape)
        self.chunks.append((positions, normals, np.asarray(uvs, float).reshape(-1, 2), np.asarray(triangles, np.int64).reshape(-1, 3) + self.count, material))
        start = self.count
        self.count += len(positions)
        return start

    def banded(self, start, point):
        self.bands.append((start, self.count, np.asarray(point, float)))

    def finish(self):
        self.positions, self.normals, self.uvs, self.triangles = (np.concatenate([chunk[index] for chunk in self.chunks]) for index in range(4))
        self.material_names = [chunk[4] for chunk in self.chunks]
        self.material_counts = [len(chunk[3]) for chunk in self.chunks]


def grid_triangles(rows, columns, wrap=False):
    row = np.arange(rows - 1)[:, None]
    column = np.arange(columns if wrap else columns - 1)[None, :]
    a = row * columns + column
    b = row * columns + (column + 1) % columns
    return np.stack([a, b, b + columns, a, b + columns, a + columns], -1).reshape(-1, 3)


def atlas_uvs(s, count, q=0.5):
    return np.column_stack([np.broadcast_to(atlas_u(s), (count,)), np.broadcast_to(np.asarray(q, float), (count,))])


def band_v(band, q):
    return 1 - (band * BAND_HEIGHT + BAND_PADDING + q * (BAND_HEIGHT - 2 * BAND_PADDING)) / (BANDS * BAND_HEIGHT)


def tube(part, path, radii, sides, material, s):
    tangents = normalize(np.gradient(path, axis=0))
    helper = np.where(np.abs(tangents[:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0]))
    first = normalize(np.cross(tangents, helper))
    second = np.cross(tangents, first)
    angles = np.arange(sides) * 2 * math.pi / sides
    ring = np.cos(angles)[None, :, None] * first[:, None, :] + np.sin(angles)[None, :, None] * second[:, None, :]
    positions = path[:, None, :] + np.asarray(radii)[:, None, None] * ring
    uvs = atlas_uvs(np.repeat(np.asarray(s, float), sides), len(path) * sides, 0.5 + 0.5 * ring[..., 2].ravel())
    return part.add(positions, ring, uvs, grid_triangles(len(path), sides, wrap=True), material)


def cap(part, ring, center, material, s):
    count = len(ring)
    index = np.arange(count)
    triangles = np.stack([np.zeros(count, np.int64), 1 + index, 1 + (index + 1) % count], 1)
    return part.add(np.vstack([center, ring]), UP, atlas_uvs(s, count + 1), triangles, material)


def rosette(part, rng, center, normal, radius, points, s, material, inner=0.55):
    helper = UP if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    first = normalize(np.cross(normal, helper))
    second = np.cross(normal, first)
    angles = rng.uniform(0.0, 2 * math.pi) + np.arange(points) * 2 * math.pi / points
    radii = radius * np.where(np.arange(points) % 2 == 0, 1.0, inner) * rng.uniform(0.75, 1.2, points)
    outline = center + radii[:, None] * (np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second) + np.outer(rng.uniform(-0.25, 0.1, points) * radius, normal)
    index = np.arange(points)
    triangles = np.stack([np.zeros(points, np.int64), 1 + index, 1 + (index + 1) % points], 1)
    return part.add(np.vstack([center, outline]), normal, atlas_uvs(s, points + 1, np.append(0.0, np.ones(points))), triangles, material)


def feather(part, rachis, side, profile, curtain, normal, s, material, notch_depth=0.1, reach=0.55):
    count = len(rachis) - 1
    step = rachis[1:] - rachis[:-1]
    middle = 0.5 * (profile[:-1] + profile[1:])
    positions, normals, shades, depths = [rachis], [np.broadcast_to(normal, rachis.shape)], [s], [np.zeros(count + 1)]
    for sign in (1.0, -1.0):
        notch = 0.7 * rachis[:-1] + 0.3 * rachis[1:] + np.outer(sign * notch_depth * middle, side) - np.outer(0.3 * curtain * middle, UP)
        edge = rachis[1:] + reach * step + np.outer(sign * profile[1:], side) - np.outer(0.45 * curtain * profile[1:], UP)
        positions += [notch, edge]
        normals += [np.broadcast_to(normalize(normal + sign * 0.6 * side - 0.2 * UP), notch.shape), normalize(normal + sign * 0.3 * side + 0.25 * normalize(step))]
        shades += [s[:-1] + 0.03, s[1:] + 0.08]
        depths += [np.full(count, 0.35), np.ones(count)]
    index = np.arange(count)
    triangles = []
    for side_index in range(2):
        notch_index = count + 1 + 2 * side_index * count + index
        edge_index = notch_index + count
        triangles += [np.stack([index, notch_index, edge_index], 1), np.stack([index, edge_index, index + 1], 1)]
    shade = np.concatenate(shades)
    return part.add(np.concatenate(positions), np.concatenate(normals), atlas_uvs(shade, len(shade), np.concatenate(depths)), np.concatenate(triangles), material)


def bough(part, origin, azimuth, length, elevation, droop, width, intervals, curtain, tip):
    horizontal = direction(azimuth)
    side = np.array([-horizontal[1], horizontal[0], 0.0])
    t = np.linspace(BOUGH_START, 1.0, intervals + 1)
    along = length * t
    rachis = origin + np.outer(along, horizontal) + np.outer(along * math.tan(elevation) - droop * along ** 2 / length, UP)
    s = (t - BOUGH_START) / (1 - BOUGH_START)
    profile = width * np.sin(np.pi * (0.04 + 0.9 * s)) ** 0.9 * (1.0 if intervals < 6 else 0.75)
    if intervals < 6:
        start = feather(part, rachis, side, profile, curtain, normalize(0.55 * horizontal + 0.8 * UP), s * tip, "needles")
    else:
        start = feather(part, rachis, side, profile, curtain - 0.8, normalize(0.55 * horizontal + 0.8 * UP), s * tip, "needles")
        feather(part, rachis - 0.03 * UP, side, 0.7 * profile, curtain + 1.2, normalize(0.85 * horizontal + 0.2 * UP), s * tip, "needles")
    part.banded(start, rachis[int(0.6 * intervals)] + 0.08 * UP)


def ring_heights(height, spacing):
    low = np.array([-0.4, 0.0, 0.1, 0.25, 0.45, 0.75, 1.15, 1.6])
    low = low[low < height - 0.05]
    count = max(int(math.ceil((height - low[-1]) / spacing)), 1)
    return np.concatenate([low, np.linspace(low[-1], height, count + 1)[1:]])


class Stem:
    def __init__(self, rng, base, height, radius, flare, sway, full_height=None):
        self.base = np.asarray(base, float)
        self.height = height
        self.full_height = full_height or height
        self.radius_value = radius
        self.flare = flare
        self.lean = rng.uniform(0.0, 0.012) * direction(rng.uniform(0.0, 2 * math.pi))
        self.sway = sway
        self.phase = rng.uniform(0.0, 2 * math.pi, 3)

    def center(self, h):
        h = np.asarray(h, float)
        bend = self.sway * np.stack([np.sin(h * 0.33 + self.phase[0]), np.sin(h * 0.27 + self.phase[1]), np.zeros_like(h)], -1) * (h / self.full_height)[..., None]
        return self.base + np.multiply.outer(h, self.lean + UP) + bend

    def radius(self, h):
        h = np.clip(np.asarray(h, float), 0.0, None)
        taper = np.clip((self.full_height - h) / (self.full_height - 1.3), 0.0, None) ** 0.85
        return np.maximum(self.radius_value * taper * (1 + self.flare * np.exp(-h / 0.35)), 0.006)

    def build(self, part, material, sides, spacing, u_offset, jagged=None):
        heights = ring_heights(self.height, spacing)
        angles = np.linspace(0.0, 2 * math.pi, sides + 1)
        lobes = 1 + 0.5 * self.flare * np.exp(-np.clip(heights, 0.0, None) / 0.5)[:, None] * (0.5 + 0.5 * np.cos(5 * angles + self.phase[2]))[None, :] ** 3
        radii = self.radius(heights)[:, None] * lobes
        directions = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], -1)
        positions = self.center(heights)[:, None, :] + radii[..., None] * directions[None]
        if jagged is not None:
            positions[-1, :, 2] += np.append(jagged, jagged[0])
        uvs = np.stack(np.broadcast_arrays(angles[None, :] / (2 * math.pi) + u_offset, ((heights + 0.5) / BARK_HEIGHT_SPAN)[:, None]), -1)
        part.add(positions, np.broadcast_to(normalize(directions + 0.08 * UP), positions.shape), uvs, grid_triangles(len(heights), sides + 1), material)
        return positions[-1, :-1]

    def tint_points(self, top):
        heights = np.linspace(1.0, max(min(top, 12.0), 1.2), 4)
        around = np.array([direction(angle) for angle in np.arange(4) * math.pi / 2])
        return list((self.center(heights)[:, None, :] + (self.radius(heights) + 0.15)[:, None, None] * around[None]).reshape(-1, 3))


def neighbor_reach(neighbors, azimuth):
    if len(neighbors) == 0:
        return math.inf
    distance = np.linalg.norm(neighbors, axis=1)
    cosine = neighbors @ direction(azimuth)[:2] / distance
    facing = cosine > 0.5
    return float(np.min(0.6 * distance[facing] / cosine[facing])) if facing.any() else math.inf


def dead_branches(part, rng, stem, bottom, top, rate, length_range, radius):
    z = bottom
    while z < top:
        for _ in range(rng.poisson(rate)):
            azimuth = rng.uniform(0.0, 2 * math.pi)
            length = rng.uniform(*length_range) * (0.4 + 0.6 * z / top)
            heading = normalize(direction(azimuth) + UP * rng.uniform(-0.35, 0.1))
            origin = stem.center(z) + stem.radius(z) * direction(azimuth)
            path = origin + np.outer(np.linspace(0.0, length, 3), heading) - np.outer(np.array([0.0, 0.03, 0.1]) * length, UP)
            start = tube(part, path, radius * np.array([1.0, 0.55, 0.2]), 3, "deadwood", np.array([0.2, 0.5, 0.9]))
            part.banded(start, path[1] + 0.05 * UP)
        z += 0.5 * rng.uniform(0.8, 1.2)


def spruce(rng, base, height, radius, crown_base, crown_radius, intervals, spacing, neighbors, dead):
    part = Part()
    stem = Stem(rng, base, height, radius, 0.55, 0.05)
    stem.build(part, "bark_spruce", {3: 7, 4: 8, 9: 9, 10: 10}[intervals] if height > 3 else 5, {3: 2.5, 4: 2.0, 9: 1.5, 10: 1.5}[intervals] if height > 3 else height / 2, rng.uniform())
    part.tint_points = stem.tint_points(crown_base + 1.0)
    tip = rng.uniform(0.8, 1.0)
    z = crown_base
    whorl = 0
    while z < height - 0.3 * spacing:
        u = (z - crown_base) / (height - crown_base)
        reach = crown_radius * (1 - u) ** 0.85 * (0.7 + 0.3 * min(u / 0.15, 1.0))
        count = int(rng.integers(*{3: (3, 5), 4: (4, 5), 9: (4, 6), 10: (4, 6)}[intervals]))
        for k in range(count):
            azimuth = whorl * 2.4 + k * 2 * math.pi / count + rng.uniform(-0.3, 0.3)
            length = max(min(reach * rng.uniform(0.8, 1.1), neighbor_reach(neighbors, azimuth)), 0.12)
            elevation = math.radians(-14 + 40 * u + rng.uniform(-8, 8))
            droop = (0.18 - 0.12 * u) * rng.uniform(0.7, 1.3)
            width = min(0.16 + 0.24 * length, 0.75) * rng.uniform(0.85, 1.15) * (1.3 if intervals == 3 else 1.0)
            origin = stem.center(z) + stem.radius(z) * direction(azimuth)
            bough(part, origin, azimuth, length, elevation, droop, width, intervals, 1.0 - 0.7 * u, tip)
        z += spacing * rng.uniform(0.85, 1.15)
        whorl += 1
    if dead:
        dead_branches(part, rng, stem, 1.4, crown_base - 0.2, 1.4, (0.2, 0.9), 0.016)
    return part


def branch_path(origin, heading, length, sag, count=4):
    t = np.linspace(0.0, 1.0, count)[:, None]
    return origin + heading * length * t - UP * sag * length * t ** 2


def resample(path, spacing, start_fraction):
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    samples = np.arange(start_fraction * lengths[-1], lengths[-1], spacing)
    return np.stack([np.interp(samples, lengths, path[:, axis]) for axis in range(3)], -1)


def birch(rng, base, height, radius, crown_base, crown_radius, detail):
    part = Part()
    stem = Stem(rng, base, height, radius, 0.25, 0.15)
    stem.build(part, "bark_birch", 9 if detail else 7, 1.4 if detail else 2.5, rng.uniform())
    part.tint_points = stem.tint_points(crown_base + 1.0)
    crown_center = stem.center(0.5 * (crown_base + height))
    step = 0.19 if detail else 0.42
    for k, z in enumerate(np.sort(rng.uniform(crown_base, 0.9 * height, int(rng.integers(10, 16)) if detail else 7))):
        u = (z - crown_base) / (height - crown_base)
        reach = crown_radius * (0.4 + 0.6 * math.sin(math.pi * min(0.1 + 0.85 * u, 1.0)))
        azimuth = k * 2.4 + rng.uniform(-0.4, 0.4)
        horizontal = direction(azimuth)
        tilt = math.radians(rng.uniform(40, 62) - 20 * u)
        heading = math.sin(tilt) * horizontal + math.cos(tilt) * UP
        length = reach / math.sin(tilt) * rng.uniform(0.85, 1.05)
        origin = stem.center(z) + stem.radius(z) * horizontal
        path = branch_path(origin, heading, length, 0.3)
        start = tube(part, path, np.linspace(max(float(stem.radius(z)) * 0.45, 0.015), 0.006, 4), 5 if detail else 4, "deadwood", np.linspace(0.1, 0.7, 4))
        part.banded(start, path[2] + 0.1 * UP)
        twigs = [path]
        side = normalize(np.cross(heading, UP))
        for _ in range(int(rng.integers(2, 4)) if detail else 1):
            fork = path[0] + (path[-1] - path[0]) * rng.uniform(0.35, 0.8)
            sub = branch_path(fork, normalize(heading + side * rng.uniform(-0.9, 0.9) + UP * rng.uniform(-0.3, 0.2)), length * rng.uniform(0.35, 0.55), 0.35, 3)
            start = tube(part, sub, np.array([0.012, 0.007, 0.004]), 4 if detail else 3, "deadwood", np.array([0.3, 0.5, 0.7]))
            part.banded(start, sub[1] + 0.1 * UP)
            twigs.append(sub)
        for twig in twigs:
            for point in resample(twig, step, 0.3):
                for chain in range(int(rng.integers(1, 4))):
                    center = point + rng.normal(0.0, 0.08, 3) - UP * (0.08 + 0.17 * chain)
                    normal = normalize(0.6 * normalize(center - crown_center) + 0.7 * UP + rng.normal(0.0, 0.3, 3))
                    start = rosette(part, rng, center, normal, rng.uniform(0.07, 0.11) * (1.0 if detail else 1.4), 10, rng.uniform(), "leaves", 0.75)
                    part.banded(start, center + 0.06 * UP)
    return part


def snag(rng, base, height, radius):
    part = Part()
    stem = Stem(rng, base, height, radius, 0.5, 0.05, height + 8.0)
    top = stem.build(part, "bark_snag", 9, 1.5, rng.uniform(), rng.uniform(-0.5, 0.15, 9))
    part.tint_points = stem.tint_points(height)
    start = cap(part, top, stem.center(height - 0.15), "deadwood", 0.9)
    part.banded(start, stem.center(height) + 0.1 * UP)
    dead_branches(part, rng, stem, 1.5, height - 0.3, 1.2, (0.4, 1.6), 0.03)
    return part


def stump(rng, base, height, radius):
    part = Part()
    stem = Stem(rng, base, height, radius, 0.5, 0.0, height + 12.0)
    top = stem.build(part, "bark_spruce", 10, 0.6, rng.uniform(), rng.uniform(-0.35, 0.05, 10) * min(height, 0.8))
    part.tint_points = stem.tint_points(height)
    start = cap(part, top, stem.center(height - 0.12), "deadwood", 0.85)
    part.banded(start, stem.center(height) + 0.1 * UP)
    return part


ICOSPHERES = {}


def icosphere(level):
    if level not in ICOSPHERES:
        golden = (1 + math.sqrt(5)) / 2
        vertices = [normalize(np.array(vertex, float)) for vertex in ((-1, golden, 0), (1, golden, 0), (-1, -golden, 0), (1, -golden, 0), (0, -1, golden), (0, 1, golden), (0, -1, -golden), (0, 1, -golden), (golden, 0, -1), (golden, 0, 1), (-golden, 0, -1), (-golden, 0, 1))]
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        for _ in range(level):
            midpoints = {}

            def midpoint(a, b):
                key = (min(a, b), max(a, b))
                if key not in midpoints:
                    vertices.append(normalize(vertices[a] + vertices[b]))
                    midpoints[key] = len(vertices) - 1
                return midpoints[key]

            faces = [face for a, b, c in faces for face in ((a, midpoint(a, b), midpoint(a, c)), (b, midpoint(b, c), midpoint(a, b)), (c, midpoint(a, c), midpoint(b, c)), (midpoint(a, b), midpoint(b, c), midpoint(a, c)))]
        ICOSPHERES[level] = (np.array(vertices), np.array(faces))
    return ICOSPHERES[level]


def vertex_normals(positions, triangles):
    face = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]], positions[triangles[:, 2]] - positions[triangles[:, 0]])
    normals = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face)
    return normalize(normals)


def rock(rng, center, size):
    part = Part()
    vertices, triangles = icosphere(3 if size > 1.0 else 2)
    waves = normalize(rng.normal(size=(8, 3)))
    displacement = (rng.uniform(0.02, 0.06, 8) * np.sin(vertices @ waves.T * rng.uniform(2.0, 7.0, 8) + rng.uniform(0.0, 2 * math.pi, 8))).sum(1)
    shaped = vertices * (1 + displacement)[:, None]
    for normal in normalize(rng.normal(size=(5, 3))):
        shaped -= np.outer(np.maximum(shaped @ normal - rng.uniform(0.6, 0.85), 0.0), normal)
    scale = size * np.array([1.0, rng.uniform(0.7, 1.0), rng.uniform(0.5, 0.8)])
    yaw = rng.uniform(0.0, 2 * math.pi)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    positions = center + (shaped * scale) @ rotation.T
    normals = vertex_normals(positions, triangles)
    start = part.add(positions, normals, atlas_uvs(0.5 * (normals[:, 2] + 1) + 2.0 * displacement, len(positions), rng.uniform(size=len(positions)) ** 3), triangles, "rock")
    part.banded(start, center + UP * (scale[2] + 0.1))
    return part


def log_body(part, rng, start, end, radius_start, radius_end):
    axis = end - start
    length = float(np.linalg.norm(axis))
    along = axis / length
    first = normalize(np.cross(UP, along))
    second = np.cross(along, first)
    t = np.linspace(0.0, 1.0, max(int(length / 0.6), 2) + 1)
    angles = -math.pi / 2 + np.linspace(0.0, 2 * math.pi, 13)
    radii = (radius_start + (radius_end - radius_start) * t) * (1 + 0.05 * rng.normal(size=len(t)))
    ring = np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
    positions = start + np.outer(t, axis)[:, None, :] + radii[:, None, None] * ring[None]
    uvs = np.stack(np.broadcast_arrays((angles[None, :] + math.pi / 2) / (2 * math.pi), (t * length / LOG_TEXTURE_LENGTH)[:, None]), -1)
    part.add(positions, np.broadcast_to(ring, positions.shape), uvs, grid_triangles(len(t), 13), "log_bark")
    for end_ring, center in ((positions[0, :-1], start - along * rng.uniform(-0.05, 0.1)), (positions[-1, :-1], end + along * rng.uniform(-0.05, 0.1))):
        jagged = end_ring + np.outer(rng.uniform(-0.06, 0.06, len(end_ring)), along)
        part.banded(cap(part, jagged, center, "deadwood", 0.8), center + 0.2 * UP)
    part.tint_points += list(start + np.outer([0.25, 0.5, 0.75], axis) + second * (radius_start + 0.15))
    return first, second, radii


def log(rng, start, end, radius_start, radius_end, stubs):
    part = Part()
    axis = end - start
    first, second, _ = log_body(part, rng, start, end, radius_start, radius_end)
    for _ in range(stubs):
        t = rng.uniform(0.15, 0.95)
        angle = rng.uniform(-0.15, 1.15) * math.pi
        radial = math.cos(angle) * first + math.sin(angle) * second
        heading = normalize(radial + normalize(axis) * rng.uniform(0.1, 0.5))
        origin = start + axis * t + radial * (radius_start + (radius_end - radius_start) * t) * 0.9
        path = origin + np.outer(np.linspace(0.0, rng.uniform(0.1, 0.6), 2), heading)
        part.banded(tube(part, path, np.array([0.03, 0.012]), 3, "deadwood", np.array([0.3, 0.8])), path[0] + 0.15 * UP)
    return part


def resting(terrain, start, end, radius_start, radius_end, sink, fixed_height=None):
    t = np.linspace(0.0, 1.0, 24)
    points = start + np.outer(t, end - start)
    required = terrain.height(points[:, 0], points[:, 1]) + (radius_start + (radius_end - radius_start) * t) * (1 - sink)
    if fixed_height is not None:
        slope = np.max((required[1:] - fixed_height) / t[1:])
        return np.array([*start, fixed_height]), np.array([*end, fixed_height + slope])
    lift = np.max(required - (required[0] + (required[-1] - required[0]) * t))
    return np.array([*start, required[0] + lift]), np.array([*end, required[-1] + lift])


def disc(apex, rings):
    count = rings.shape[1]
    index = np.arange(count)
    following = (index + 1) % count
    triangles = [np.stack([np.zeros(count, np.int64), 1 + index, 1 + following], 1)]
    for k in range(rings.shape[0] - 1):
        inner, outer = 1 + count * k, 1 + count * (k + 1)
        triangles += [np.stack([inner + index, outer + index, outer + following], 1), np.stack([inner + index, outer + following, inner + following], 1)]
    return np.vstack([apex, rings.reshape(-1, 3)]), np.concatenate(triangles)


def windthrow(rng, terrain):
    part = Part()
    base = np.array(WINDTHROW_BASE)
    fall = direction(WINDTHROW_AZIMUTH)
    side = np.array([-fall[1], fall[0], 0.0])
    plate_radius = 1.6
    center = terrain.point(*base, plate_radius * 0.75)
    segments = 28
    angles = np.linspace(0.0, 2 * math.pi, segments + 1)[:-1]
    profile = plate_radius * (1 + 0.14 * np.sin(3 * angles + 0.4) + 0.1 * np.sin(7 * angles + 1.3) + 0.08 * rng.normal(size=segments))
    ring = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * UP
    fractions = np.array([0.25, 0.5, 0.75, 1.0])
    spread = fractions[:, None, None] * profile[None, :, None] * ring[None]
    front = center + 0.25 * fall + spread + np.multiply.outer(rng.uniform(-0.18, 0.18, (4, segments)), fall)
    back = center - 0.3 * fall + 0.85 * spread - np.multiply.outer(0.45 * (1 - fractions[:, None] ** 2) + rng.uniform(0.0, 0.25, (4, segments)), fall)
    for apex, rings, facing, material in ((center + 0.3 * fall, front, fall, "soil"), (center - 0.75 * fall, back, -fall, "soil")):
        positions, triangles = disc(apex, rings)
        normals = normalize(facing + 0.3 * np.vstack([np.zeros((1, 3)), np.broadcast_to(ring, rings.shape).reshape(-1, 3)]))
        polar = np.vstack([np.zeros((1, 2)), np.stack(np.broadcast_arrays(fractions[:, None], angles[None, :]), -1).reshape(-1, 2)])
        uvs = atlas_uvs(0.3 + 0.15 * np.sin(3 * polar[:, 1] + 4 * polar[:, 0]), len(positions), 0.5 + 0.4 * np.cos(2 * polar[:, 1] + 3 * polar[:, 0]))
        part.banded(part.add(positions, normals, uvs, triangles, material), center + UP * (plate_radius + 0.2))
    band = np.stack([front[-1], back[-1]])
    part.banded(part.add(band, np.broadcast_to(ring, band.shape), atlas_uvs(np.repeat([0.3, 0.9], segments), 2 * segments, np.tile(0.5 + 0.45 * np.sin(angles), 2)), grid_triangles(2, segments, wrap=True), "soil"), center + UP * (plate_radius + 0.2))
    for _ in range(40):
        layer, corner = int(rng.integers(1, 4)), int(rng.integers(segments))
        heading = normalize(0.6 * ring[corner] - rng.uniform(0.3, 1.0) * fall + rng.normal(0.0, 0.3, 3))
        path = branch_path(back[layer, corner] + 0.05 * fall, heading, rng.uniform(0.3, 1.4), 0.25, 3)
        part.banded(tube(part, path, rng.uniform(0.02, 0.08) * np.array([1.0, 0.5, 0.12]), 4, "root", np.array([0.2, 0.5, 0.8])), path[1] + 0.15 * UP)
    for _ in range(30):
        layer, corner = int(rng.integers(1, 4)), int(rng.integers(segments))
        size = rng.uniform(0.08, 0.25)
        vertices, triangles = icosphere(1)
        stone = back[layer, corner] + vertices * size * np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.5, 0.9)])
        part.banded(part.add(stone, vertices, atlas_uvs(0.5 * (vertices[:, 2] + 1), len(stone), rng.uniform(size=len(stone)) ** 3), triangles, "rock"), stone.mean(0) + 0.15 * UP)
    trunk_start, trunk_end = resting(terrain, (center + 0.2 * fall)[:2], base + fall[:2] * WINDTHROW_LENGTH, 0.27, 0.07, 0.15, center[2])
    first, second, radii = log_body(part, rng, trunk_start, trunk_end, 0.27, 0.07)
    axis = trunk_end - trunk_start
    for _ in range(28):
        t = rng.uniform(0.45, 0.98)
        angle = rng.uniform(0.12, 0.88) * math.pi
        radial = math.cos(angle) * first + math.sin(angle) * second
        origin = trunk_start + axis * t + radial * (0.27 + (0.07 - 0.27) * t) * 0.9
        path = branch_path(origin, normalize(radial + normalize(axis) * 0.35), rng.uniform(0.5, 2.0) * (1.2 - t) * 1.6, -0.08)
        part.banded(tube(part, path, np.array([0.035, 0.025, 0.015, 0.006]), 4, "deadwood", np.linspace(0.2, 0.9, 4)), path[1] + 0.15 * UP)
    return part


def fern(part, rng, base, size):
    start = part.count
    for k in range(int(rng.integers(6, 10))):
        azimuth = k * 2.4 + rng.uniform(-0.3, 0.3)
        horizontal = direction(azimuth)
        length = size * rng.uniform(0.75, 1.1)
        elevation = math.radians(rng.uniform(45, 70))
        control = (base + 0.02 * UP, base + (math.cos(elevation) * horizontal + math.sin(elevation) * UP) * 0.55 * length, base + horizontal * 0.95 * length + UP * length * rng.uniform(0.05, 0.25))
        t = np.linspace(0.0, 1.0, 9)[:, None]
        rachis = (1 - t) ** 2 * control[0] + 2 * t * (1 - t) * control[1] + t ** 2 * control[2]
        profile = 0.2 * length * np.sin(np.pi * (0.08 + 0.88 * t[:, 0])) ** 0.8
        feather(part, rachis, np.array([-horizontal[1], horizontal[0], 0.0]), profile, 0.2, normalize(0.3 * horizontal + 0.8 * UP), t[:, 0], "fern", 0.12, 0.6)
    part.banded(start, base + UP * 0.5 * size)


def shrub(part, rng, base, size):
    start = part.count
    for _ in range(int(rng.integers(6, 10))):
        offset = rng.normal(0.0, 0.12 * size, 3) * np.array([1.0, 1.0, 0.0])
        center = base + offset + UP * rng.uniform(0.25, 1.0) * size
        rosette(part, rng, center, normalize(UP + rng.normal(0.0, 0.35, 3)), rng.uniform(0.06, 0.1), 5, rng.uniform(), "shrub")
    part.banded(start, base + UP * 1.2 * size)


def tuft(part, rng, base, height):
    count = int(rng.integers(12, 21))
    azimuth = rng.uniform(0.0, 2 * math.pi, count)
    lean = rng.uniform(0.1, 0.55, count)[:, None]
    tall = height * rng.uniform(0.6, 1.1, count)[:, None]
    width = rng.uniform(0.004, 0.008, count)[:, None]
    out = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros(count)], 1)
    side = np.stack([-np.sin(azimuth), np.cos(azimuth), np.zeros(count)], 1)
    root = base + out * rng.uniform(0.0, 0.05, (count, 1))
    middle = root + UP * 0.55 * tall + out * 0.25 * lean * tall
    tip = root + UP * tall * (1 - 0.35 * lean) + out * lean * tall
    positions = np.stack([root - side * width, root + side * width, middle - side * 0.7 * width, middle + side * 0.7 * width, tip], 1)
    normals = np.repeat(normalize(0.4 * out + UP)[:, None, :], 5, axis=1)
    triangles = (np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])[None] + 5 * np.arange(count)[:, None, None]).reshape(-1, 3)
    start = part.add(positions, normals, atlas_uvs(np.repeat(rng.uniform(size=count), 5), 5 * count, np.tile([0.0, 0.0, 0.55, 0.55, 1.0], count)), triangles, "grass")
    part.banded(start, base + 0.3 * UP)


def cushion(part, rng, base, size):
    vertices, triangles = icosphere(1)
    bumps = (rng.uniform(0.05, 0.15, 6) * np.sin(vertices @ normalize(rng.normal(size=(6, 3))).T * rng.uniform(2.0, 6.0, 6))).sum(1)
    scale = size * np.array([1.0, rng.uniform(0.7, 1.0), rng.uniform(0.25, 0.4)])
    positions = base + vertices * (1 + bumps)[:, None] * scale - UP * 0.35 * scale[2]
    normals = vertex_normals(positions, triangles)
    start = part.add(positions, normals, atlas_uvs(rng.uniform(), len(positions), 0.5 * (normals[:, 2] + 1)), triangles, "moss")
    part.banded(start, base + UP * (scale[2] + 0.05))


def roots(part, rng, terrain, base, radius, count):
    for k in range(count):
        length = rng.uniform(0.8, 2.0) * min(radius / 0.22, 1.6)
        distance = np.linspace(radius * 0.7, length, 5)
        heading = k * 2 * math.pi / count + rng.uniform(-0.4, 0.4) + rng.uniform(-0.25, 0.25) * distance / length
        xy = base[:2] + distance[:, None] * np.stack([np.cos(heading), np.sin(heading)], 1)
        thickness = radius * 0.45 * np.linspace(1.0, 0.15, 5)
        heights = terrain.height(xy[:, 0], xy[:, 1]) + thickness * rng.uniform(-0.1, 0.35, 5)
        heights[0] = max(heights[0], base[2] + 0.1)
        path = np.column_stack([xy, heights])
        part.banded(tube(part, path, thickness, 6, "root", distance / length), path[2] + 0.2 * UP)


def rooted(build, rng, terrain, base, radius):
    def result():
        part = build()
        roots(part, rng, terrain, base, radius, int(rng.integers(3, 7)))
        return part
    return result


def fallen_branch(part, rng, terrain, x, y):
    length = rng.uniform(0.5, 2.2)
    radius = rng.uniform(0.012, 0.035)
    heading = direction(rng.uniform(0.0, 2 * math.pi))
    points = np.array([x, y, 0.0]) + np.outer(np.linspace(-0.5, 0.5, 3) * length, heading)
    points[:, 2] = terrain.height(points[:, 0], points[:, 1]) + radius
    start = tube(part, points, radius * np.array([1.0, 0.8, 0.5]), 3, "deadwood", np.array([0.2, 0.5, 0.8]))
    twig = points[1] + np.outer(np.linspace(0.0, 0.35 * length, 2), direction(math.atan2(heading[1], heading[0]) + rng.choice((-1.0, 1.0)) * rng.uniform(0.4, 1.0)))
    twig[:, 2] = terrain.height(twig[:, 0], twig[:, 1]) + radius * 0.5
    tube(part, twig, radius * np.array([0.5, 0.25]), 3, "deadwood", np.array([0.5, 0.9]))
    part.banded(start, points[1] + 0.2 * UP)


def detail_level(x, y):
    radius = superellipse(x, y)
    return 2 if radius < CORE_HALF_SIZE + 1 else 1 if radius < CORE_HALF_SIZE + 5 else 0


def layout(rng, terrain, trail):
    occupancy = Occupancy()
    items = []
    fall = direction(WINDTHROW_AZIMUTH)[:2]
    for distance in np.arange(-1.6, WINDTHROW_LENGTH, 0.5):
        occupancy.add(*(np.array(WINDTHROW_BASE) + fall * distance), 1.6 if distance < 0.5 else 0.35)
    items.append(("windthrow", "log", np.array([*WINDTHROW_BASE, 0.0]), lambda: windthrow(rng, terrain)))

    canopy = []
    candidates = rng.uniform(-HALF_SIZE + 0.5, HALF_SIZE - 0.5, (12000, 2))
    trail_distance = trail.distance(candidates[:, 0], candidates[:, 1])
    target = int(MATURE_DENSITY * (2 * HALF_SIZE) ** 2)
    for (x, y), distance in zip(candidates, trail_distance):
        if len(canopy) == target:
            break
        if clearing_depth(x, y) > -1.0 or distance < 2.2:
            continue
        core = superellipse(x, y) < CORE_HALF_SIZE
        species = "birch" if rng.random() < (0.1 + 0.35 * gap_proximity(x, y, distance) if core else 0.08) else "spruce"
        height = rng.uniform(20.0, 27.0) if species == "spruce" else rng.uniform(17.0, 23.0)
        radius = (0.008 if species == "spruce" else 0.006) * height + rng.uniform(0.0, 0.05 if species == "spruce" else 0.04)
        spacing = 1.4 if species == "spruce" else 1.2
        if not occupancy.fits(x, y, radius * 1.8, spacing):
            continue
        occupancy.add(x, y, radius * 1.8, spacing)
        canopy.append({"species": species, "x": x, "y": y, "height": height, "radius": radius})
    core_spruces = [tree for tree in canopy if tree["species"] == "spruce" and superellipse(tree["x"], tree["y"]) < CORE_HALF_SIZE - 3]
    for index in rng.choice(len(core_spruces), SNAG_COUNT, replace=False):
        core_spruces[index].update(species="snag", height=rng.uniform(7.0, 15.0))

    young = []
    belt_area = (2 * HALF_SIZE) ** 2 - (2 * CORE_HALF_SIZE) ** 2
    candidates = rng.uniform(-HALF_SIZE + 0.5, HALF_SIZE - 0.5, (20000, 2))
    trail_distance = trail.distance(candidates[:, 0], candidates[:, 1])
    for (x, y), distance in zip(candidates, trail_distance):
        if len(young) == int(YOUNG_DENSITY * belt_area):
            break
        if superellipse(x, y) < CORE_HALF_SIZE - 1 or distance < 1.8 or not occupancy.fits(x, y, 0.15, 0.95):
            continue
        occupancy.add(x, y, 0.15, 0.95)
        young.append({"x": x, "y": y, "height": rng.uniform(8.0, 16.0)})
    regeneration = 0
    for x, y in rng.uniform(-CORE_HALF_SIZE, CORE_HALF_SIZE, (6000, 2)):
        if regeneration == MIDSTOREY_COUNT:
            break
        distance = float(trail.distance(x, y))
        height = rng.uniform(2.5, 9.0)
        if distance < 0.17 * height + 1.4 or clearing_depth(x, y) > -0.5 or rng.random() > 0.35 + 0.65 * gap_proximity(x, y, distance) or not occupancy.fits(x, y, 0.15, 1.1):
            continue
        occupancy.add(x, y, 0.15, 1.1)
        young.append({"x": x, "y": y, "height": height})
        regeneration += 1

    positions = np.array([[tree["x"], tree["y"]] for tree in canopy + young])
    for tree in canopy + young:
        offsets = positions - np.array([tree["x"], tree["y"]])
        distance = np.linalg.norm(offsets, axis=1)
        tree["neighbors"] = offsets[(distance > 0.01) & (distance < 7.0)]

    names = {"tree": 0, "snag": 0, "sapling": 0}
    for tree in canopy:
        x, y = tree["x"], tree["y"]
        base = terrain.point(x, y)
        level = detail_level(x, y)
        if tree["species"] == "spruce":
            height = tree["height"]
            build = lambda base=base, height=height, tree=tree, level=level: spruce(rng, base, height, tree["radius"], height * (rng.uniform(0.3, 0.45) if level == 2 else rng.uniform(0.2, 0.3)), rng.uniform(1.7, 2.5), (3, 4, 10)[level], (0.75, 0.55, 0.5)[level], tree["neighbors"], level == 2)
            build = rooted(build, rng, terrain, base, tree["radius"]) if level == 2 else build
        elif tree["species"] == "birch":
            height = tree["height"]
            build = lambda base=base, height=height, tree=tree, level=level: birch(rng, base, height, tree["radius"], height * rng.uniform(0.45, 0.6), rng.uniform(2.0, 3.0), level > 0)
            build = rooted(build, rng, terrain, base, tree["radius"]) if level == 2 else build
        else:
            build = lambda base=base, tree=tree: snag(rng, base, tree["height"], tree["radius"])
        kind = "snag" if tree["species"] == "snag" else "tree"
        items.append((f"{kind}_{names[kind]:03d}", kind, base, build))
        names[kind] += 1
    for tree in young:
        x, y, height = tree["x"], tree["y"], tree["height"]
        base = terrain.point(x, y)
        level = detail_level(x, y)
        build = lambda base=base, height=height, tree=tree, level=level: spruce(rng, base, height, 0.012 * height + rng.uniform(0.0, 0.02), rng.uniform(0.15, 0.5), 0.17 * height + 0.4, (3, 4, 9)[level], float(np.clip(0.05 * height + 0.12, 0.2, 0.55)) * (1.5, 1.2, 1.0)[level], tree["neighbors"], False)
        kind = "tree" if height >= 3.0 else "sapling"
        items.append((f"{kind}_{names[kind]:03d}", kind, base, build))
        names[kind] += 1

    logs = 0
    for _ in range(400):
        if logs == LOG_COUNT:
            break
        center = rng.uniform(-HALF_SIZE + 5, HALF_SIZE - 5, 2)
        heading = direction(rng.uniform(0.0, 2 * math.pi))[:2]
        length = rng.uniform(5.0, 16.0)
        radius = rng.uniform(0.12, 0.28)
        start, end = center - heading * length / 2, center + heading * length / 2
        samples = start + np.outer(np.arange(0.0, length + 0.01, 0.4), heading)
        if trail.distance(samples[:, 0], samples[:, 1]).min() < 1.3 or not all(occupancy.fits(x, y, radius + 0.05, margin=0.15) for x, y in samples):
            continue
        for x, y in samples:
            occupancy.add(x, y, radius + 0.05)
        start3, end3 = resting(terrain, start, end, radius, radius * 0.7, rng.uniform(0.05, 0.3))
        items.append((f"log_{logs:03d}", "log", start3, lambda start3=start3, end3=end3, radius=radius: log(rng, start3, end3, radius, radius * 0.7, int(rng.integers(3, 9)))))
        logs += 1

    rocks = []
    for index in range(BOULDER_FIELD_ROCKS + SCATTERED_ROCKS):
        for _ in range(200):
            center = rng.normal(BOULDER_FIELD, 3.0) if index < BOULDER_FIELD_ROCKS else rng.uniform(-HALF_SIZE + 3, HALF_SIZE - 3, 2)
            size = rng.uniform(0.4, 1.6) if index < BOULDER_FIELD_ROCKS else rng.uniform(0.25, 1.1)
            if trail.distance(*center) > 1.2 + size and clearing_depth(*center) < -0.5 and occupancy.fits(*center, size * 0.9, margin=0.2):
                occupancy.add(*center, size * 0.9)
                rocks.append((center, size))
                break
    for index, (center, size) in enumerate(rocks):
        point = terrain.point(*center, -size * rng.uniform(0.1, 0.4))
        items.append((f"rock_{index:03d}", "rock", point, lambda point=point, size=size: rock(rng, point, size)))

    stumps = 0
    for x, y in rng.uniform(-HALF_SIZE + 3, HALF_SIZE - 3, (2000, 2)):
        if stumps == STUMP_COUNT:
            break
        radius = rng.uniform(0.14, 0.3)
        if float(trail.distance(x, y)) < 1.4 or not occupancy.fits(x, y, radius * 1.6, margin=0.3):
            continue
        occupancy.add(x, y, radius * 1.6)
        base = terrain.point(x, y)
        items.append((f"stump_{stumps:03d}", "stump", base, lambda base=base, radius=radius: stump(rng, base, rng.uniform(0.25, 1.3), radius)))
        stumps += 1

    saplings = []
    for x, y in rng.uniform(-CORE_HALF_SIZE, CORE_HALF_SIZE, (6000, 2)):
        if len(saplings) == SPRUCE_SAPLINGS + BIRCH_SAPLINGS:
            break
        in_clearing = clearing_depth(x, y) > 0.5
        distance = float(trail.distance(x, y))
        if distance < 1.0 or (len(saplings) >= SPRUCE_SAPLINGS) != in_clearing or rng.random() > 0.3 + gap_proximity(x, y, distance) or not occupancy.fits(x, y, 0.3, margin=0.1):
            continue
        occupancy.add(x, y, 0.3)
        saplings.append((x, y, in_clearing))
    for x, y, in_clearing in saplings:
        base = terrain.point(x, y)
        if in_clearing:
            height = rng.uniform(1.5, 4.0)
            build = lambda base=base, height=height: birch(rng, base, height, 0.015 + 0.008 * height, 0.35 * height, 0.25 * height + 0.2, True)
        else:
            height = rng.uniform(0.4, 2.2)
            build = lambda base=base, height=height: spruce(rng, base, height, 0.015 + 0.01 * height, 0.08, 0.22 * height + 0.1, 3, float(np.clip(0.05 * height + 0.12, 0.15, 0.3)), np.zeros((0, 2)), False)
        items.append((f"sapling_{names['sapling']:03d}", "sapling", base, build))
        names["sapling"] += 1

    cells = {}
    moss = ValueNoise(rng, 6.0)
    for kind, count, attempts in GROUND_COVER:
        placed = 0
        for x, y in rng.uniform(-HALF_SIZE + 1, HALF_SIZE - 1, (attempts, 2)):
            if placed == count:
                break
            distance = float(trail.distance(x, y))
            if kind == "fern":
                accept = distance > 0.9 and rng.random() < 0.15 + 0.7 * gap_proximity(x, y, distance) and occupancy.fits(x, y, 0.3, margin=0.1)
            elif kind == "shrub":
                accept = distance > 0.8 and clearing_depth(x, y) < 0.0 and moss(x, y) > 0.52 and occupancy.fits(x, y, 0.15)
            elif kind == "branch":
                accept = distance > 0.7 and occupancy.fits(x, y, 0.2)
            elif kind == "grass":
                accept = rng.random() < (0.9 if clearing_depth(x, y) > -0.5 else 0.5 if 0.75 < distance < 1.5 else 0.01) and occupancy.fits(x, y, 0.1)
            else:
                accept = rng.random() < 0.05 + 0.8 * math.exp(-max(float(np.min(np.hypot(positions[:, 0] - x, positions[:, 1] - y))) - 0.4, 0.0) / 0.6) and occupancy.fits(x, y, 0.15)
            if not accept:
                continue
            occupancy.add(x, y, {"fern": 0.3, "shrub": 0.15, "branch": 0.2, "grass": 0.1, "cushion": 0.15}[kind])
            cell = tuple(min(int((coordinate + HALF_SIZE) // CELL_SIZE), int(2 * HALF_SIZE // CELL_SIZE) - 1) for coordinate in (x, y))
            cells.setdefault((kind == "branch", cell), []).append((kind, x, y))
            placed += 1
    for (litter, (column, row)), entries in sorted(cells.items()):
        origin = np.array([-HALF_SIZE + (column + 0.5) * CELL_SIZE, -HALF_SIZE + (row + 0.5) * CELL_SIZE, 0.0])

        def build(entries=entries):
            part = Part()
            for kind, x, y in entries:
                if kind == "fern":
                    fern(part, rng, terrain.point(x, y), rng.uniform(0.45, 0.95))
                elif kind == "shrub":
                    shrub(part, rng, terrain.point(x, y), rng.uniform(0.2, 0.35))
                elif kind == "branch":
                    fallen_branch(part, rng, terrain, x, y)
                elif kind == "grass":
                    tuft(part, rng, terrain.point(x, y), rng.uniform(0.2, 0.5))
                else:
                    cushion(part, rng, terrain.point(x, y), rng.uniform(0.15, 0.45))
            return part

        items.append((f"{'litter' if litter else 'understory'}_{column}_{row}", "litter" if litter else "understory", origin, build))
    return items


def ground_part(terrain):
    count = int(round(2 * HALF_SIZE / GROUND_SPACING)) + 1
    axis = np.linspace(-HALF_SIZE, HALF_SIZE, count)
    x, y = np.meshgrid(axis, axis)
    part = Part()
    part.add(np.stack([x, y, terrain.height(x, y)], -1), terrain.normal(x, y), np.stack([(x + HALF_SIZE) / (2 * HALF_SIZE), (y + HALF_SIZE) / (2 * HALF_SIZE)], -1), grid_triangles(count, count), "ground")
    return part


def backdrop_part(rng, terrain):
    count = 480
    angles = np.linspace(0.0, 2 * math.pi, count + 1)
    outline = np.stack([np.cos(angles), np.sin(angles)], 1)
    outline *= (HALF_SIZE + BACKDROP_DISTANCE) / superellipse(outline[:, 0], outline[:, 1])[:, None]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))])
    spires = np.where(np.arange(count + 1) % 2 == 0, rng.uniform(1.5, 5.0, count + 1), 0.0)
    top = BACKDROP_TOP + 3.0 * np.sin(arc / 37.0 + 1.1) + rng.uniform(-1.0, 1.0, count + 1) + spires
    top[-1] = top[0]
    edge = outline * HALF_SIZE / (HALF_SIZE + BACKDROP_DISTANCE)
    heights = np.stack([terrain.height(edge[:, 0], edge[:, 1]) - 1.0, top])
    positions = np.concatenate([np.broadcast_to(outline, (2, count + 1, 2)), heights[..., None]], -1)
    inward = normalize(np.concatenate([-outline, np.zeros((count + 1, 1))], 1))
    uvs = np.stack(np.broadcast_arrays(arc[None, :] / BACKDROP_TILE, (heights - BACKDROP_SPAN[0]) / (BACKDROP_SPAN[1] - BACKDROP_SPAN[0])), -1)
    part = Part()
    part.add(positions, np.broadcast_to(inward, (2, count + 1, 3)), uvs, grid_triangles(2, count + 1), "backdrop")
    return part


def hemisphere(count):
    index = np.arange(count) + 0.5
    radius = np.sqrt(index / count)
    angle = index * math.pi * (3 - math.sqrt(5))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), np.sqrt(1 - radius ** 2)], 1)


def visibility(bvh, points, rays, rng, top):
    base = hemisphere(rays)
    angle = rng.uniform(0.0, 2 * math.pi, len(points))[:, None]
    directions = np.stack([base[None, :, 0] * np.cos(angle) - base[None, :, 1] * np.sin(angle), base[None, :, 0] * np.sin(angle) + base[None, :, 1] * np.cos(angle), np.broadcast_to(base[None, :, 2], (len(points), rays))], -1)
    origins = points[:, None, :] + 0.01 * directions
    to_top = (top - origins[..., 2]) / directions[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        to_side = np.minimum.reduce([np.where(directions[..., axis] > 0, (HALF_SIZE - origins[..., axis]) / directions[..., axis], np.where(directions[..., axis] < 0, (-HALF_SIZE - origins[..., axis]) / directions[..., axis], np.inf)) for axis in (0, 1)])
    visible = (to_top < to_side).ravel()
    candidates = np.flatnonzero(visible)
    for index, origin, heading, distance in zip(candidates, origins.reshape(-1, 3)[candidates].tolist(), directions.reshape(-1, 3)[candidates].tolist(), to_top.ravel()[candidates].tolist()):
        if bvh.ray_cast(origin, heading, distance)[0] is not None:
            visible[index] = False
    return visible.reshape(len(points), rays).mean(1)


def bake(rng, parts, terrain):
    positions = np.concatenate([part.positions for part in parts])
    offsets = np.cumsum([0] + [len(part.positions) for part in parts[:-1]])
    triangles = np.concatenate([part.triangles + offset for part, offset in zip(parts, offsets)])
    bvh = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    top = float(positions[:, 2].max()) + 0.5
    banded = [(part, start, end) for part in parts for start, end, _ in part.bands]
    points = np.array([point for part in parts for _, _, point in part.bands])
    bands = nearest_factor(light_factor(visibility(bvh, points, AO_PART_RAYS, rng, top)), BAND_FACTORS)
    for (part, start, end), band in zip(banded, bands):
        part.uvs[start:end, 1] = band_v(band, part.uvs[start:end, 1])
    tinted = [part for part in parts if part.tint_points]
    points = np.concatenate([np.array(part.tint_points) for part in tinted])
    tint_visibility = visibility(bvh, points, AO_PART_RAYS, rng, top)
    first = 0
    for part in tinted:
        count = len(part.tint_points)
        tint = nearest_factor(light_factor(np.array([tint_visibility[first:first + count].mean()]), TRUNK_FACTOR_MAX), TINT_FACTORS)[0]
        part.material_names = [f"{name}_{tint}" if name in TINTED else name for name in part.material_names]
        first += count
    x, y = coordinates(AO_GRID_SIZE)
    points = np.stack([x.ravel(), y.ravel(), terrain.height(x, y).ravel() + 0.05], 1)
    return light_factor(visibility(bvh, points, AO_GROUND_RAYS, rng, top)).reshape(AO_GRID_SIZE, AO_GRID_SIZE)


def atlas(name, rng, directory, stops, base_shade=1.0, tip=None, mottling=0.2, tip_along=True, grain=(8, 32), hatch=False):
    row = np.clip(np.arange(BAND_HEIGHT), BAND_PADDING, BAND_HEIGHT - BAND_PADDING - 1)
    q = ((row - BAND_PADDING + 0.5) / (BAND_HEIGHT - 2 * BAND_PADDING))[:, None]
    s = np.linspace(0.0, 1.0, ATLAS_WIDTH)[None, :]
    albedo = ramp(s, stops) * (base_shade + (1 - base_shade) * q ** 0.8)[..., None]
    if tip is not None:
        albedo = lerp(albedo, tip, 0.65 * smoothstep(0.6, 1.0, q) * (smoothstep(0.3, 1.0, s) if tip_along else 1.0))
    albedo = albedo * (1 - mottling + 2 * mottling * fractal_noise(rng, (BAND_HEIGHT, ATLAS_WIDTH), grain, 2)[row])[..., None]
    if hatch:
        phase = (0.5 * np.arange(ATLAS_WIDTH)[None, :] + 0.87 * row[:, None]) / 2.6 + 1.5 * fractal_noise(rng, (BAND_HEIGHT, ATLAS_WIDTH), (4, 16), 2)[row]
        albedo = albedo * (0.65 + 0.7 * (0.5 + 0.5 * np.cos(2 * math.pi * phase)) ** 1.5)[..., None]
    return image(name, linear_to_srgb(np.concatenate([factor * albedo for factor in BAND_FACTORS])), directory, True)


def sky_lights():
    directions = normalize(np.array([[math.cos(math.radians(elevation)) * math.cos(azimuth), math.cos(math.radians(elevation)) * math.sin(azimuth), math.sin(math.radians(elevation))] for ring, (elevation, count) in enumerate(SKY_RINGS) for azimuth in (np.arange(count) + 0.5 * ring) * 2 * math.pi / count]))
    elevation, azimuth = np.meshgrid(np.linspace(0.0, math.pi / 2, 91)[:-1] + math.pi / 360, np.linspace(0.0, 2 * math.pi, 361)[:-1])
    samples = np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], -1).reshape(-1, 3)
    radiance = ((1 + 2 * np.sin(elevation)) / 3 * np.cos(elevation)).ravel()
    weights = np.bincount(np.argmax(samples @ directions.T, axis=1), radiance, len(directions))
    return directions, weights * (1 - SKY_AMBIENT) * SKY_BRIGHTNESS * math.pi / (weights * np.maximum(directions[:, 2], 0.0)).sum()


def bark_texture(rng, kind, directory):
    rows, columns = 2048, 128
    height = BARK_HEIGHT_SPAN * (1 - (np.arange(rows)[:, None] + 0.5) / rows) - 0.5
    shape = (rows, columns)
    base_noise = fractal_noise(rng, shape, (40, 8), 3)
    if kind == "spruce":
        plates = fractal_noise(rng, shape, (500, 48), 3)
        cracks = smoothstep(0.42, 0.3, fractal_noise(rng, shape, (240, 56), 2))
        color = ramp(plates, ((0.0, (0.06, 0.052, 0.045)), (0.6, (0.12, 0.1, 0.082)), (1.0, (0.17, 0.15, 0.125)))) * (1 - 0.55 * cracks)[..., None]
        color = lerp(color, color * np.array([1.3, 0.95, 0.78]), smoothstep(8.0, 18.0, height) * np.ones(shape))
        lichen = smoothstep(0.62, 0.7, base_noise) * smoothstep(0.5, 2.0, height) * (1 - smoothstep(8.0, 14.0, height))
        color = lerp(color, (0.15, 0.16, 0.12), 0.6 * lichen)
        relief = 0.006 * plates - 0.008 * cracks
    elif kind == "birch":
        white = np.array([0.52, 0.5, 0.46]) * (0.9 + 0.15 * fractal_noise(rng, shape, (80, 10), 2))[..., None]
        marks = np.maximum(smoothstep(0.8, 0.86, periodic_noise(rng, shape, (700, 10))), smoothstep(0.78, 0.83, fractal_noise(rng, shape, (220, 12), 3)))
        color = lerp(white, (0.03, 0.028, 0.026), marks)
        rough = lerp(np.full(shape + (3,), 0.06), (0.3, 0.29, 0.27), smoothstep(0.6, 0.7, fractal_noise(rng, shape, (30, 40), 3)))
        base = smoothstep(2.4, 0.4, height + 1.2 * (base_noise - 0.5))
        color = lerp(color, rough, base)
        relief = -0.002 * marks + 0.01 * base * fractal_noise(rng, shape, (60, 30), 3)
    else:
        grain = fractal_noise(rng, shape, (12, 40), 3)
        remnants = smoothstep(0.6, 0.66, fractal_noise(rng, shape, (160, 24), 3))
        color = lerp(ramp(grain, ((0.0, (0.15, 0.14, 0.125)), (1.0, (0.27, 0.26, 0.235)))), (0.08, 0.065, 0.052), remnants)
        relief = 0.004 * grain + 0.005 * remnants
    moss = smoothstep(1.1, 0.2, height + 0.6 * (fractal_noise(rng, shape, (24, 6), 2) - 0.5))
    color = lerp(color, (0.05, 0.08, 0.022), 0.9 * moss)
    profile = 0.6 + 0.4 * smoothstep(0.0, 10.0, height)
    return image(f"bark_{kind}", linear_to_srgb(color * profile[..., None] * TRUNK_FACTOR_MAX), directory, True), normal_map(f"bark_{kind}_normal", relief + 0.006 * moss, 0.012, BARK_HEIGHT_SPAN / rows, directory)


def log_texture(rng, directory):
    shape = (512, 128)
    around = (np.arange(128)[None, :] + 0.5) / 128
    bark = ramp(fractal_noise(rng, shape, (40, 16), 3), ((0.0, (0.06, 0.05, 0.04)), (1.0, (0.12, 0.095, 0.075))))
    color = lerp(bark, (0.2, 0.16, 0.11), smoothstep(0.6, 0.66, fractal_noise(rng, shape, (20, 12), 3)))
    moss = smoothstep(0.3, 0.16, np.abs(around - 0.5) + 0.08 * (fractal_noise(rng, shape, (24, 12), 2) - 0.5))
    tufts = fractal_noise(rng, shape, (60, 30), 2)
    color = lerp(color, ramp(tufts, ((0.0, (0.045, 0.075, 0.02)), (1.0, (0.08, 0.1, 0.03)))), moss)
    relief = 0.005 * fractal_noise(rng, shape, (40, 16), 2) + 0.012 * moss * tufts
    return image("log_bark", linear_to_srgb(color * TRUNK_FACTOR_MAX), directory, True), normal_map("log_bark_normal", relief, 0.01, LOG_TEXTURE_LENGTH / shape[0], directory)


def ground_texture(rng, terrain, light, directory):
    size = GROUND_TEXTURE_SIZE
    shape = (size, size)
    x, y = coordinates(FIELD_SIZE)
    trail_distance = upsample(terrain.trail.distance(x, y), size)
    clearing = upsample(clearing_depth(x, y), size)
    pit = upsample(np.exp(-((x - terrain.pit[0]) ** 2 + (y - terrain.pit[1]) ** 2) / 1.2 ** 2), size)
    broad = fractal_noise(rng, shape, (8, 8), 4)
    patches = fractal_noise(rng, shape, (14, 14), 4)
    fine = fractal_noise(rng, shape, (256, 256), 2)
    needles = fractal_noise(rng, shape, (1024, 1024), 2)
    clumps = fractal_noise(rng, shape, (512, 512), 2)
    blades = fractal_noise(rng, shape, (2048, 256), 2)
    edge = trail_distance + 0.25 * (fine - 0.5)
    litter = ramp(broad, ((0.0, (0.05, 0.034, 0.022)), (0.5, (0.07, 0.047, 0.03)), (1.0, (0.09, 0.062, 0.038)))) * (0.65 + 0.7 * needles)[..., None]
    litter = lerp(litter, (0.13, 0.09, 0.055), 0.6 * smoothstep(0.62, 0.75, needles))
    moss = smoothstep(0.48, 0.58, patches) * smoothstep(TRAIL_HALF_WIDTH, TRAIL_HALF_WIDTH + 1.0, edge)
    color = lerp(litter, ramp(clumps, ((0.0, (0.025, 0.045, 0.012)), (0.5, (0.05, 0.085, 0.02)), (1.0, (0.09, 0.13, 0.03)))), moss)
    trail = 1 - smoothstep(TRAIL_HALF_WIDTH - 0.2, TRAIL_HALF_WIDTH + 0.25, edge)
    pebbles = smoothstep(0.72, 0.78, needles) * smoothstep(0.55, 0.6, clumps)
    soil = lerp(np.full(shape + (3,), (0.11, 0.088, 0.064)), (0.08, 0.062, 0.045), smoothstep(0.0, 0.5, trail_distance)) * (0.85 + 0.3 * clumps)[..., None]
    color = lerp(color, lerp(soil, (0.17, 0.16, 0.145), pebbles), trail)
    grass = smoothstep(-1.0, 1.5, clearing + 1.5 * (broad - 0.5)) * (1 - trail)
    color = lerp(color, ramp(blades, ((0.0, (0.035, 0.06, 0.015)), (0.55, (0.07, 0.1, 0.025)), (0.85, (0.11, 0.11, 0.045)), (1.0, (0.15, 0.13, 0.06)))), grass)
    color = lerp(color, (0.04, 0.028, 0.02), pit)
    color = color * (0.85 + 0.3 * fine)[..., None] * upsample(light, size)[..., None]
    relief = 0.004 * needles + 0.006 * fine + 0.02 * moss * clumps + trail * (0.008 * pebbles - 0.004 * needles) + 0.006 * grass * blades
    scale = size // GROUND_NORMAL_SIZE
    relief = relief.reshape(GROUND_NORMAL_SIZE, scale, GROUND_NORMAL_SIZE, scale).mean((1, 3))
    texel = 2 * HALF_SIZE / GROUND_NORMAL_SIZE
    return image("ground", linear_to_srgb(color), directory, True, JPEG_QUALITY), normal_map("ground_normal", relief, texel, texel, directory, JPEG_QUALITY)


def backdrop_texture(rng, directory):
    rows, columns = 512, 1024
    shape = (rows, columns)
    height = BACKDROP_SPAN[0] + (BACKDROP_SPAN[1] - BACKDROP_SPAN[0]) * (1 - (np.arange(rows)[:, None] + 0.5) / rows)
    crowns = ramp(fractal_noise(rng, shape, (24, 64), 3), ((0.0, (0.012, 0.02, 0.009)), (1.0, (0.03, 0.05, 0.02))))
    trunks = smoothstep(0.62, 0.7, periodic_noise(rng, shape, (2, 160))) * (1 - smoothstep(10.0, 16.0, height))
    understorey = lerp(np.full(shape + (3,), (0.016, 0.014, 0.012)), (0.05, 0.045, 0.038), trunks)
    color = lerp(understorey, crowns, smoothstep(7.0 + 6.0 * fractal_noise(rng, shape, (4, 40), 2), 13.0, height))
    color = lerp(color, (0.02, 0.035, 0.014), 0.7 * smoothstep(0.55, 0.65, fractal_noise(rng, shape, (8, 48), 3)) * (1 - smoothstep(3.0, 8.0, height)))
    return image("backdrop", linear_to_srgb(lerp(color, (0.1, 0.12, 0.13), 0.25)), directory, True)


def normal_map(name, relief, column_size, row_size, directory, quality=None):
    along = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) / (2 * column_size)
    upward = (np.roll(relief, 1, axis=0) - np.roll(relief, -1, axis=0)) / (2 * row_size)
    return image(name, 0.5 + 0.5 * normalize(np.stack([-along, -upward, np.ones_like(relief)], -1)), directory, False, quality)


def material(name, texture, roughness, tint=1.0, normal=None):
    result = bpy.data.materials.new(name)
    nodes = result.node_tree.nodes
    links = result.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    texture_node = nodes.new("ShaderNodeTexImage")
    texture_node.image = texture
    if tint == 1.0:
        links.new(texture_node.outputs["Color"], shader.inputs["Base Color"])
    else:
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(texture_node.outputs["Color"], mix.inputs[6])
        mix.inputs[7].default_value = (tint, tint, tint, 1.0)
        links.new(mix.outputs[2], shader.inputs["Base Color"])
    if normal is not None:
        normal_texture = nodes.new("ShaderNodeTexImage")
        normal_texture.image = normal
        normal_node = nodes.new("ShaderNodeNormalMap")
        links.new(normal_texture.outputs["Color"], normal_node.inputs["Color"])
        links.new(normal_node.outputs["Normal"], shader.inputs["Normal"])
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = 0.0
    return result


def materials(rng, terrain, light, directory):
    ground = ground_texture(rng, terrain, light, directory)
    table = {
        "ground": material("ground", ground[0], 0.95, normal=ground[1]),
        "grass": material("grass", atlas("grass", rng, directory, ((0.0, (0.04, 0.075, 0.018)), (0.6, (0.07, 0.11, 0.025)), (0.85, (0.12, 0.13, 0.04)), (1.0, (0.17, 0.15, 0.07))), 0.35, None, 0.15), 0.85),
        "moss": material("moss", atlas("moss", rng, directory, ((0.0, (0.035, 0.065, 0.015)), (0.6, (0.06, 0.1, 0.02)), (1.0, (0.1, 0.14, 0.03))), 0.55, None, 0.35), 0.95),
        "root": material("root", atlas("root", rng, directory, ((0.0, (0.075, 0.06, 0.045)), (1.0, (0.1, 0.085, 0.065))), 0.75, (0.05, 0.085, 0.02), 0.3, False), 0.95),
        "needles": material("needles", atlas("needles", rng, directory, ((0.0, (0.02, 0.026, 0.015)), (0.45, (0.03, 0.05, 0.024)), (1.0, (0.042, 0.072, 0.03))), 0.4, (0.1, 0.15, 0.045), 0.38, grain=(12, 48), hatch=True), 0.92),
        "leaves": material("leaves", atlas("leaves", rng, directory, ((0.0, (0.05, 0.085, 0.02)), (0.5, (0.075, 0.12, 0.03)), (0.85, (0.1, 0.15, 0.035)), (1.0, (0.14, 0.16, 0.04))), 0.5, (0.16, 0.2, 0.05), 0.25), 0.8),
        "fern": material("fern", atlas("fern", rng, directory, ((0.0, (0.06, 0.07, 0.025)), (0.3, (0.06, 0.11, 0.025)), (1.0, (0.09, 0.15, 0.035))), 0.55, (0.12, 0.18, 0.045), 0.2, hatch=True), 0.85),
        "shrub": material("shrub", atlas("shrub", rng, directory, ((0.0, (0.03, 0.065, 0.018)), (0.8, (0.055, 0.1, 0.028)), (0.9, (0.07, 0.06, 0.03)), (1.0, (0.09, 0.045, 0.03))), 0.5, None, 0.25), 0.85),
        "deadwood": material("deadwood", atlas("deadwood", rng, directory, ((0.0, (0.09, 0.075, 0.06)), (1.0, (0.13, 0.11, 0.09)))), 0.95),
        "rock": material("rock", atlas("rock", rng, directory, ((0.0, (0.05, 0.045, 0.04)), (0.3, (0.13, 0.13, 0.12)), (0.55, (0.19, 0.19, 0.18)), (0.8, (0.15, 0.155, 0.14)), (0.88, (0.07, 0.1, 0.03)), (1.0, (0.055, 0.085, 0.025))), 0.7, (0.22, 0.24, 0.2), 0.3), 0.85),
        "backdrop": material("backdrop", backdrop_texture(rng, directory), 0.95),
        "soil": material("soil", atlas("soil", rng, directory, ((0.0, (0.045, 0.033, 0.023)), (0.7, (0.085, 0.062, 0.042)), (1.0, (0.12, 0.09, 0.06))), mottling=0.35), 0.95),
    }
    textures = {"bark_spruce": bark_texture(rng, "spruce", directory), "bark_birch": bark_texture(rng, "birch", directory), "bark_snag": bark_texture(rng, "snag", directory), "log_bark": log_texture(rng, directory)}
    for name, (texture, normal) in textures.items():
        for index, factor in enumerate(TINT_FACTORS):
            table[f"{name}_{index}"] = material(f"{name}_{index}", texture, 0.95, float(factor / TRUNK_FACTOR_MAX), normal)
    return table


def add_object(name, part, segmentation_class, origin, table):
    names = sorted(set(part.material_names))
    index = np.repeat([names.index(name) for name in part.material_names], part.material_counts)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(part.positions))
    mesh.vertices.foreach_set("co", (part.positions - origin).astype(np.float32).ravel())
    mesh.loops.add(part.triangles.size)
    mesh.loops.foreach_set("vertex_index", part.triangles.astype(np.int32).ravel())
    mesh.polygons.add(len(part.triangles))
    mesh.polygons.foreach_set("loop_start", np.arange(0, part.triangles.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("material_index", index.astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(part.triangles), dtype=bool))
    for material_name in names:
        mesh.materials.append(table[material_name])
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", part.uvs[part.triangles.ravel()].astype(np.float32).ravel())
    mesh.update(calc_edges=True)
    mesh.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", part.normals.astype(np.float32).ravel())
    result = bpy.data.objects.new(name, mesh)
    result.location = tuple(origin)
    bpy.context.scene.collection.objects.link(result)
    result["rl_tools"] = {"segmentation_class": SEGMENTATION_CLASSES.index(segmentation_class)}


def build_scene(rng, directory):
    trail = Trail()
    terrain = Terrain(rng, trail)
    items = layout(rng, terrain, trail)
    objects = [("ground", "ground", np.zeros(3), ground_part(terrain)), ("backdrop", "backdrop", np.zeros(3), backdrop_part(rng, terrain))] + [(name, segmentation_class, origin, build()) for name, segmentation_class, origin, build in items]
    for _, _, _, part in objects:
        part.finish()
    light = bake(rng, [part for _, _, _, part in objects], terrain)
    table = materials(rng, terrain, light, directory)
    for name, segmentation_class, origin, part in objects:
        add_object(name, part, segmentation_class, origin, table)
    for index, (to_light, strength) in enumerate(zip(*sky_lights())):
        sun = bpy.data.lights.new(f"sky_light_{index}", type="SUN")
        sun.energy = float(strength)
        sun.color = SKY_TINT
        emitter = bpy.data.objects.new(f"sky_light_{index}", sun)
        emitter.rotation_euler = Vector(to_light).normalized().to_track_quat("Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(emitter)
        emitter["rl_tools"] = {"segmentation_class": 0}
    # the sun is five point lights far enough away to be parallel, spread over its disc so their single shadow rays soften the sunflecks; HyperLux traces these shadows only in VeryHigh, where the baked sky occlusion still dims the sunflecks under the canopy
    sun = bpy.data.lights.new("sun", type="POINT")
    sun.energy = SUN_IRRADIANCE * SUN_DISTANCE ** 2 / 5
    sun.color = SUN_COLOR
    for index, (elevation, azimuth) in enumerate([(0.0, 0.0)] + [(SUN_SPREAD * math.sin(angle), SUN_SPREAD * math.cos(angle) / math.cos(SUN_ELEVATION)) for angle in np.arange(4) * math.pi / 2]):
        emitter = bpy.data.objects.new(f"sun_{index}", sun)
        emitter.location = tuple(SUN_DISTANCE * np.array([math.cos(SUN_ELEVATION + elevation) * math.cos(SUN_AZIMUTH + azimuth), math.cos(SUN_ELEVATION + elevation) * math.sin(SUN_AZIMUTH + azimuth), math.sin(SUN_ELEVATION + elevation)]))
        bpy.context.scene.collection.objects.link(emitter)
        emitter["rl_tools"] = {"segmentation_class": 0}
    bpy.context.scene["rl_tools"] = {
        "environment": {"mode": "solid", "ambient": [bounce + SKY_AMBIENT * SKY_BRIGHTNESS * tint for bounce, tint in zip(BOUNCE, SKY_TINT)], "background": list(SKY)},
        "segmentation": {"taxonomy": SEGMENTATION_TAXONOMY, "classes": {name: index for index, name in enumerate(SEGMENTATION_CLASSES)}},
    }
    # the loader reads spawn regions only in HSSD's Y-up region schema; terrain-following cells keep free-space spawns on the core floor below the canopy even for single-probe scans, which cannot tell under the ground from under the canopy
    regions = []
    half = SPAWN_CELL / 2
    for x in np.arange(-SPAWN_HALF_SIZE + half, SPAWN_HALF_SIZE, SPAWN_CELL):
        for y in np.arange(-SPAWN_HALF_SIZE + half, SPAWN_HALF_SIZE, SPAWN_CELL):
            if superellipse(x, y) > SPAWN_HALF_SIZE - half:
                continue
            samples = np.meshgrid(np.linspace(x - half, x + half, 9), np.linspace(y - half, y + half, 9))
            floor = float(terrain.height(*samples).max()) + SPAWN_CLEARANCE
            regions.append({"label": "forest_floor", "poly_loop": [[float(x + dx), floor, float(-(y + dy))] for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))], "floor_height": floor, "extrusion_height": SPAWN_HEIGHT})
    bpy.context.scene["hssd"] = {"region_annotations": regions}
    print("forest:", len(objects), "objects,", sum(len(part.triangles) for _, _, _, part in objects), "triangles")


def main():
    parser = argparse.ArgumentParser(prog="blender -b --factory-startup -P forest.py --")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as directory:
        build_scene(rng, Path(directory))
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(arguments.output), export_format="GLB", export_yup=True, export_extras=True, export_lights=True, export_import_convert_lighting_mode="RAW", export_image_format="AUTO")


main()
