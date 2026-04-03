import logging
import pathlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage


logging.getLogger("trimesh").setLevel(logging.ERROR)


@dataclass
class CollisionField:
    distance: np.ndarray
    origin: np.ndarray
    pitch: float
    shape: tuple[int, int, int]


@dataclass
class ModelData:
    vertices: np.ndarray
    normals: np.ndarray
    bounds: np.ndarray
    center: np.ndarray
    size: np.ndarray
    name: str
    path: pathlib.Path
    outline: np.ndarray
    collision: CollisionField


def fallback_box():
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    return _mesh_to_model(mesh, pathlib.Path("fallback_box"), "Fallback box")


def load_model(path: pathlib.Path, target_size: float = 2.6) -> ModelData:
    path = pathlib.Path(path)
    if not path.exists():
        return fallback_box()

    mesh = _load_mesh(path)
    if mesh is None or mesh.is_empty:
        return fallback_box()

    mesh = mesh.copy()
    bounds = np.array(mesh.bounds, dtype=np.float32)
    center = (bounds[0] + bounds[1]) * 0.5
    mesh.apply_translation(-center)
    size = bounds[1] - bounds[0]
    longest = float(np.max(size))
    if longest > 1e-6:
        mesh.apply_scale(target_size / longest)

    try:
        return _mesh_to_model(mesh, path, path.stem)
    except Exception:
        return fallback_box()


def build_box_lines(bounds: np.ndarray) -> np.ndarray:
    low = bounds[0]
    high = bounds[1]
    corners = np.array(
        [
            [low[0], low[1], low[2]],
            [high[0], low[1], low[2]],
            [high[0], high[1], low[2]],
            [low[0], high[1], low[2]],
            [low[0], low[1], high[2]],
            [high[0], low[1], high[2]],
            [high[0], high[1], high[2]],
            [low[0], high[1], high[2]],
        ],
        dtype=np.float32,
    )
    pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    lines = []
    for start, end in pairs:
        lines.append(corners[start])
        lines.append(corners[end])
    return np.array(lines, dtype=np.float32)


def _load_mesh(path: pathlib.Path):
    try:
        loaded = trimesh.load(path, force="scene", process=False)
        mesh = _scene_to_mesh(loaded)
        if mesh is not None and not mesh.is_empty:
            return mesh
    except Exception:
        pass

    try:
        mesh = trimesh.load_mesh(path, process=False)
        if isinstance(mesh, trimesh.Trimesh) and not mesh.is_empty:
            return mesh
    except Exception:
        pass

    try:
        loaded = trimesh.load(path, process=False)
        mesh = _scene_to_mesh(loaded)
        if mesh is not None and not mesh.is_empty:
            return mesh
    except Exception:
        pass

    assimp = shutil.which("assimp")
    if assimp is None:
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="nasa_model_") as temp_dir:
            temp_dir = pathlib.Path(temp_dir)
            converted = temp_dir / "converted.obj"
            result = subprocess.run(
                [assimp, "export", str(path), str(converted), "-fobj"],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0 or not converted.exists():
                return None
            loaded = trimesh.load(converted, force="scene", process=False)
            return _scene_to_mesh(loaded)
    except Exception:
        return None


def _scene_to_mesh(loaded):
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        try:
            parts = []
            for item in loaded.dump():
                if isinstance(item, trimesh.Trimesh) and not item.is_empty and len(item.vertices) > 0:
                    parts.append(item)
            if not parts:
                return None
            if len(parts) == 1:
                return parts[0]
            return trimesh.util.concatenate(parts)
        except Exception:
            return None
    return None


def _mesh_to_model(mesh: trimesh.Trimesh, path: pathlib.Path, name: str) -> ModelData:
    triangles = np.array(mesh.triangles, dtype=np.float32)
    vertices = triangles.reshape(-1, 3).astype(np.float32)
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    face_normals = np.cross(edge_a, edge_b)
    face_lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = face_normals / np.maximum(face_lengths, 1e-8)
    normals = np.repeat(face_normals, 3, axis=0).astype(np.float32)

    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)], dtype=np.float32)
    size = bounds[1] - bounds[0]
    outline = _build_outline(mesh)
    collision = _build_collision_field(mesh, float(np.max(size)))

    return ModelData(
        vertices=vertices,
        normals=normals,
        bounds=bounds,
        center=np.zeros(3, dtype=np.float32),
        size=size,
        name=name,
        path=path,
        outline=outline,
        collision=collision,
    )


def _build_outline(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        edges = mesh.edges_unique
        if len(edges) == 0:
            return build_box_lines(np.array(mesh.bounds, dtype=np.float32))
        max_edges = 4000
        if len(edges) > max_edges:
            step = int(np.ceil(len(edges) / max_edges))
            edges = edges[::step]
        return mesh.vertices[edges].reshape(-1, 3).astype(np.float32)
    except Exception:
        return build_box_lines(np.array(mesh.bounds, dtype=np.float32))


def _build_collision_field(mesh: trimesh.Trimesh, longest_size: float) -> CollisionField:
    pitch = float(np.clip(longest_size / 34.0, 0.04, 0.12))
    try:
        voxels = mesh.voxelized(pitch)
        matrix = voxels.matrix.astype(bool)
        padded = np.pad(matrix, 2, mode="constant", constant_values=False)
        distance = ndimage.distance_transform_edt(~padded).astype(np.float32) * pitch
        origin = np.array(voxels.translation, dtype=np.float32) - pitch * 2.0
        return CollisionField(
            distance=distance,
            origin=origin,
            pitch=pitch,
            shape=tuple(int(v) for v in distance.shape),
        )
    except Exception:
        bounds = np.array(mesh.bounds, dtype=np.float32)
        size = bounds[1] - bounds[0]
        shape = np.maximum(np.ceil(size / max(pitch, 1e-6)).astype(np.int32) + 5, 7)
        distance = np.full(tuple(int(v) for v in shape), 10.0 * pitch, dtype=np.float32)
        return CollisionField(
            distance=distance,
            origin=bounds[0] - pitch * 2.0,
            pitch=pitch,
            shape=tuple(int(v) for v in distance.shape),
        )
