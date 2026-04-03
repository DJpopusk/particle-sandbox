import argparse
import json
import math
import pathlib
import sys
from dataclasses import asdict

import glfw
import moderngl
import numpy as np

from src.loader import build_box_lines, fallback_box, load_model
from src.recording import FrameRecorder, RunMetrics
from src.simulation import FLOW_MODES, EnvironmentParams, ParticleSimulation, build_domain

imgui = None
GlfwRenderer = None
IMGUI_ERROR = None


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 780
BACKGROUND = (0.06, 0.08, 0.11)
DEFAULT_SIMULATION_TIME_SCALE = 1.0
CONFIG_DIR = pathlib.Path("assets/configs")
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.json"
FLOW_LABELS = {
    "wall": "Wall",
    "jet": "Jet",
    "block": "Block",
    "tornado": "Tornado",
}


MODEL_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;

uniform mat4 mvp;
uniform mat3 normal_matrix;
uniform mat3 model_rotation;
uniform float impact_level;
uniform float wobble_angle;
uniform vec3 model_offset;

out vec3 v_norm;

void main() {
    mat2 rot = mat2(cos(wobble_angle), -sin(wobble_angle), sin(wobble_angle), cos(wobble_angle));
    vec3 pos = in_pos;
    vec3 norm = in_norm;
    pos.xy = rot * pos.xy;
    norm.xy = rot * norm.xy;
    pos = model_rotation * pos;
    norm = model_rotation * norm;
    pos += model_offset;
    gl_Position = mvp * vec4(pos, 1.0);
    v_norm = normalize(normal_matrix * norm);
}
"""


MODEL_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_norm;

uniform vec3 light_dir;
uniform float impact_level;

out vec4 fragColor;

void main() {
    vec3 n = normalize(v_norm);
    float diff = max(dot(n, normalize(light_dir)), 0.0);
    vec3 base = vec3(0.78, 0.80, 0.83);
    vec3 hit = vec3(1.00, 0.52, 0.22);
    vec3 color = mix(base, hit, impact_level);
    color *= 0.30 + 0.70 * diff;
    fragColor = vec4(color, 1.0);
}
"""


POINT_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in float in_size;
layout(location = 2) in float in_speed;

uniform mat4 mvp;

out float v_speed;

void main() {
    vec4 clip = mvp * vec4(in_pos, 1.0);
    gl_Position = clip;
    gl_PointSize = clamp(in_size, 2.0, 40.0);
    v_speed = in_speed;
}
"""


POINT_FRAGMENT_SHADER = """
#version 330 core
in float v_speed;

uniform float speed_mid;

out vec4 fragColor;

vec3 speed_gradient(float t) {
    vec3 c0 = vec3(0.10, 0.35, 1.00);
    vec3 c1 = vec3(0.05, 0.85, 0.95);
    vec3 c2 = vec3(0.98, 0.88, 0.18);
    vec3 c3 = vec3(0.92, 0.16, 0.12);

    if (t < 0.33) {
        return mix(c0, c1, t / 0.33);
    }
    if (t < 0.66) {
        return mix(c1, c2, (t - 0.33) / 0.33);
    }
    return mix(c2, c3, (t - 0.66) / 0.34);
}

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) {
        discard;
    }
    float t = clamp(v_speed / max(speed_mid * 2.0, 0.2), 0.0, 1.0);
    vec3 color = speed_gradient(t);
    float alpha = 1.0 - smoothstep(0.6, 1.0, sqrt(r2));
    fragColor = vec4(color, alpha);
}
"""


LINE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;

uniform mat4 mvp;
uniform mat3 model_rotation;
uniform vec3 model_offset;

void main() {
    gl_Position = mvp * vec4(model_rotation * in_pos + model_offset, 1.0);
}
"""


LINE_FRAGMENT_SHADER = """
#version 330 core
uniform vec4 color;

out vec4 fragColor;

void main() {
    fragColor = color;
}
"""


class OrbitCamera:
    def __init__(self, distance: float = 6.0):
        self.distance = distance
        self.yaw = -0.9
        self.pitch = 0.35
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.last_pos = None
        self.drag_mode = "rotate"

    def begin_drag(self, window, mode: str = "rotate"):
        self.last_pos = glfw.get_cursor_pos(window)
        self.drag_mode = mode

    def end_drag(self):
        self.last_pos = None

    def drag(self, window):
        if self.last_pos is None:
            return
        x, y = glfw.get_cursor_pos(window)
        last_x, last_y = self.last_pos
        dx = x - last_x
        dy = y - last_y
        if self.drag_mode == "zoom":
            self.zoom(-dy * 0.03)
        else:
            self.yaw += dx * 0.005
            self.pitch += dy * 0.005
            self.pitch = float(np.clip(self.pitch, -1.2, 1.2))
        self.last_pos = (x, y)

    def zoom(self, delta):
        self.distance *= math.exp(-delta * 0.12)
        self.distance = float(np.clip(self.distance, 2.5, 20.0))

    def view_matrix(self):
        eye_x = self.target[0] + self.distance * math.cos(self.pitch) * math.cos(self.yaw)
        eye_y = self.target[1] + self.distance * math.sin(self.pitch)
        eye_z = self.target[2] + self.distance * math.cos(self.pitch) * math.sin(self.yaw)
        eye = np.array([eye_x, eye_y, eye_z], dtype=np.float32)
        return make_look_at(eye, self.target, np.array([0.0, 1.0, 0.0], dtype=np.float32))


def make_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / max(np.linalg.norm(forward), 1e-8)
    side = np.cross(forward, up)
    side = side / max(np.linalg.norm(side), 1e-8)
    up_vector = np.cross(side, forward)

    matrix = np.eye(4, dtype=np.float32)
    matrix[0, :3] = side
    matrix[1, :3] = up_vector
    matrix[2, :3] = -forward
    matrix[0, 3] = -float(np.dot(side, eye))
    matrix[1, 3] = -float(np.dot(up_vector, eye))
    matrix[2, 3] = float(np.dot(forward, eye))
    return matrix


def make_perspective(fov_y: float, aspect: float, near: float, far: float) -> np.ndarray:
    scale = 1.0 / math.tan(math.radians(fov_y) * 0.5)
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = scale / aspect
    matrix[1, 1] = scale
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = (2.0 * far * near) / (near - far)
    matrix[3, 2] = -1.0
    return matrix


def make_rotation_xyz(x_deg: float, y_deg: float, z_deg: float) -> np.ndarray:
    rx = math.radians(x_deg)
    ry = math.radians(y_deg)
    rz = math.radians(z_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rot_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
        dtype=np.float32,
    )
    rot_y = np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=np.float32,
    )
    rot_z = np.array(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return (rot_z @ rot_y @ rot_x).astype(np.float32)


class MeshRenderer:
    def __init__(self, ctx: moderngl.Context, program: moderngl.Program):
        self.ctx = ctx
        self.program = program
        self.vbo = None
        self.nbo = None
        self.vao = None

    def set_model(self, vertices: np.ndarray, normals: np.ndarray):
        self.release()
        self.vbo = self.ctx.buffer(vertices.astype("f4").tobytes())
        self.nbo = self.ctx.buffer(normals.astype("f4").tobytes())
        self.vao = self.ctx.vertex_array(
            self.program,
            [
                (self.vbo, "3f", "in_pos"),
                (self.nbo, "3f", "in_norm"),
            ],
        )

    def draw(self, proj, view, impact_level: float, wobble_angle: float, model_offset: np.ndarray, model_rotation: np.ndarray):
        if self.vao is None:
            return
        mvp = (proj @ view).T.astype(np.float32)
        normal_matrix = model_rotation.astype(np.float32)
        self.program["mvp"].write(mvp.tobytes())
        self.program["normal_matrix"].write(normal_matrix.tobytes())
        self.program["model_rotation"].write(model_rotation.astype(np.float32).tobytes())
        self.program["light_dir"].value = (0.8, 1.0, 0.6)
        self.program["impact_level"].value = impact_level
        self.program["wobble_angle"].value = wobble_angle
        self.program["model_offset"].value = tuple(float(v) for v in model_offset)
        self.vao.render(mode=moderngl.TRIANGLES)

    def release(self):
        if self.vao is not None:
            self.vao.release()
            self.vao = None
        if self.vbo is not None:
            self.vbo.release()
            self.vbo = None
        if self.nbo is not None:
            self.nbo.release()
            self.nbo = None


class PointRenderer:
    def __init__(self, ctx: moderngl.Context, program: moderngl.Program):
        self.ctx = ctx
        self.program = program
        self.buffer = None
        self.vao = None
        self.count = 0

    def upload(self, data: np.ndarray):
        self.count = len(data)
        raw = data.astype("f4").tobytes()
        if self.buffer is None or self.buffer.size != len(raw):
            if self.vao is not None:
                self.vao.release()
            if self.buffer is not None:
                self.buffer.release()
            self.buffer = self.ctx.buffer(raw)
            self.vao = self.ctx.vertex_array(
                self.program,
                [(self.buffer, "3f 1f 1f", "in_pos", "in_size", "in_speed")],
            )
        else:
            self.buffer.write(raw)

    def draw(self, proj, view, speed_mid: float):
        if self.vao is None or self.count == 0:
            return
        mvp = (proj @ view).T.astype(np.float32)
        self.program["mvp"].write(mvp.tobytes())
        self.program["speed_mid"].value = max(float(speed_mid), 0.1)
        self.vao.render(mode=moderngl.POINTS, vertices=self.count)


class LineRenderer:
    def __init__(self, ctx: moderngl.Context, program: moderngl.Program):
        self.ctx = ctx
        self.program = program
        self.grid_vbo = None
        self.grid_vao = None
        self.grid_count = 0
        self.box_vbo = None
        self.box_vao = None
        self.box_count = 0
        self.domain_vbo = None
        self.domain_vao = None
        self.domain_count = 0

    def set_grid(self, vertices: np.ndarray):
        self.grid_count = len(vertices)
        raw = vertices.astype("f4").tobytes()
        if self.grid_vbo is not None:
            self.grid_vbo.release()
        if self.grid_vao is not None:
            self.grid_vao.release()
        self.grid_vbo = self.ctx.buffer(raw)
        self.grid_vao = self.ctx.vertex_array(self.program, [(self.grid_vbo, "3f", "in_pos")])

    def set_box(self, vertices: np.ndarray):
        self.box_count = len(vertices)
        raw = vertices.astype("f4").tobytes()
        if self.box_vbo is not None:
            self.box_vbo.release()
        if self.box_vao is not None:
            self.box_vao.release()
        self.box_vbo = self.ctx.buffer(raw)
        self.box_vao = self.ctx.vertex_array(self.program, [(self.box_vbo, "3f", "in_pos")])

    def set_domain(self, vertices: np.ndarray):
        self.domain_count = len(vertices)
        raw = vertices.astype("f4").tobytes()
        if self.domain_vbo is not None:
            self.domain_vbo.release()
        if self.domain_vao is not None:
            self.domain_vao.release()
        self.domain_vbo = self.ctx.buffer(raw)
        self.domain_vao = self.ctx.vertex_array(self.program, [(self.domain_vbo, "3f", "in_pos")])

    def draw(self, proj, view, model_offset: np.ndarray, model_rotation: np.ndarray):
        mvp = (proj @ view).T.astype(np.float32)
        identity = np.eye(3, dtype=np.float32)
        self.program["mvp"].write(mvp.tobytes())
        if self.grid_vao is not None:
            self.program["color"].value = (0.16, 0.19, 0.25, 0.6)
            self.program["model_offset"].value = (0.0, 0.0, 0.0)
            self.program["model_rotation"].write(identity.tobytes())
            self.grid_vao.render(mode=moderngl.LINES)
        if self.domain_vao is not None:
            self.program["color"].value = (0.24, 0.70, 0.86, 0.95)
            self.program["model_offset"].value = (0.0, 0.0, 0.0)
            self.program["model_rotation"].write(identity.tobytes())
            self.domain_vao.render(mode=moderngl.LINES)
        if self.box_vao is not None:
            self.program["color"].value = (0.95, 0.82, 0.26, 1.0)
            self.program["model_offset"].value = tuple(float(v) for v in model_offset)
            self.program["model_rotation"].write(model_rotation.astype(np.float32).tobytes())
            self.box_vao.render(mode=moderngl.LINES)


def build_grid(y_level: float, span: float = 4.0, step: float = 0.5) -> np.ndarray:
    values = np.arange(-span, span + 0.001, step, dtype=np.float32)
    lines = []
    for value in values:
        lines.append([value, y_level, -span])
        lines.append([value, y_level, span])
        lines.append([-span, y_level, value])
        lines.append([span, y_level, value])
    return np.array(lines, dtype=np.float32)


def init_window():
    if not glfw.init():
        raise SystemExit("GLFW init failed")
    glfw.window_hint(glfw.SAMPLES, 4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
    window = glfw.create_window(WINDOW_WIDTH, WINDOW_HEIGHT, "Atmosphere Model", None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("Window creation failed")
    glfw.make_context_current(window)
    return window


def build_programs(ctx: moderngl.Context):
    return {
        "model": ctx.program(vertex_shader=MODEL_VERTEX_SHADER, fragment_shader=MODEL_FRAGMENT_SHADER),
        "points": ctx.program(vertex_shader=POINT_VERTEX_SHADER, fragment_shader=POINT_FRAGMENT_SHADER),
        "lines": ctx.program(vertex_shader=LINE_VERTEX_SHADER, fragment_shader=LINE_FRAGMENT_SHADER),
    }


def init_imgui_backend():
    try:
        from imgui_bundle import imgui as imgui_module
        from imgui_bundle.python_backends.glfw_backend import GlfwRenderer as glfw_renderer
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)
    return imgui_module, glfw_renderer, None


def run_verify(model_path: pathlib.Path, steps: int):
    params = EnvironmentParams()
    model = load_model(model_path)
    domain = build_domain(model.bounds)
    simulation = ParticleSimulation(domain, model.collision, params)
    for _ in range(steps):
        simulation.step(1.0 / 60.0)
    mean_speed = float(np.linalg.norm(simulation.vel, axis=1).mean())
    print(
        "verify ok",
        f"model={model.name}",
        f"particles={simulation.count}",
        f"hits={simulation.total_hits}",
        f"particle_collisions={simulation.total_particle_collisions}",
        f"mean_speed={mean_speed:.3f}",
    )


def normalize_model_path(value) -> pathlib.Path:
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return pathlib.Path(text).expanduser()


def main():
    global imgui, GlfwRenderer, IMGUI_ERROR
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, default=pathlib.Path("assets/models/CubeSat-2.obj"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-steps", type=int, default=300)
    args = parser.parse_args()

    if args.verify:
        run_verify(args.model, args.verify_steps)
        return

    window = init_window()
    ctx = moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.enable(moderngl.BLEND)
    ctx.enable(moderngl.PROGRAM_POINT_SIZE)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    programs = build_programs(ctx)
    mesh_renderer = MeshRenderer(ctx, programs["model"])
    point_renderer = PointRenderer(ctx, programs["points"])
    line_renderer = LineRenderer(ctx, programs["lines"])

    params = EnvironmentParams()
    camera = OrbitCamera()
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    bundled_models = {
        "Galileo": pathlib.Path("assets/models/galileo.stl"),
        "CYGNSS": pathlib.Path("assets/models/cygnss.stl"),
        "CubeSat-2": pathlib.Path("assets/models/CubeSat-2.obj"),
        "Zorkiy": pathlib.Path("assets/models/Zorkiy_2M_09_03_2025 (2).obj"),
    }
    bundled_model_names = list(bundled_models.keys())

    current_model = fallback_box()
    simulation = ParticleSimulation(build_domain(current_model.bounds), current_model.collision, params)
    model_path_text = str(args.model)
    config_path_text = str(DEFAULT_CONFIG_PATH)
    record_path_text = "captures/atmosphere_run.mp4"
    status_text = ""
    paused = False
    simulation_time_scale = DEFAULT_SIMULATION_TIME_SCALE
    domain_scale_x = 1.0
    domain_scale_y = 1.0
    domain_scale_z = 1.0
    model_rotate_x = 0.0
    model_rotate_y = 0.0
    model_rotate_z = 0.0
    model_rotation = np.eye(3, dtype=np.float32)
    object_movement_scale = 1.0
    object_return_strength = 1.2
    object_wobble_scale = 1.0
    timed_run_seconds = 8.0
    timed_run_active = False
    last_run_summary = None
    recorder = FrameRecorder()
    run_metrics = RunMetrics()
    simulation.set_object_movement_scale(object_movement_scale)
    simulation.set_object_return_rate(object_return_strength)
    simulation.set_object_wobble_scale(object_wobble_scale)
    simulation.set_particle_mass(params.particle_mass)
    simulation.set_model_rotation(model_rotation)

    def apply_domain():
        domain = build_domain(current_model.bounds, (domain_scale_x, domain_scale_y, domain_scale_z))
        simulation.set_bounds(domain)
        line_renderer.set_domain(build_box_lines(domain))
        line_renderer.set_grid(build_grid(float(simulation.bounds[0, 1])))

    def apply_model_rotation():
        nonlocal model_rotation
        model_rotation = make_rotation_xyz(model_rotate_x, model_rotate_y, model_rotate_z)
        simulation.set_model_rotation(model_rotation)

    def apply_model(path_value: pathlib.Path):
        nonlocal current_model, simulation, status_text
        model_file = normalize_model_path(path_value)
        if not model_file.exists():
            status_text = f"Model not found: {model_file}"
            return
        if model_file.is_dir():
            status_text = f"Expected file, got folder: {model_file}"
            return
        try:
            model = load_model(model_file)
        except Exception as exc:  # noqa: BLE001
            status_text = f"Model load error: {exc}"
            return
        if model.name == "Fallback box" and model_file.name != "fallback_box":
            status_text = f"Could not load model: {model_file.name}"
            return
        current_model = model
        mesh_renderer.set_model(model.vertices, model.normals)
        apply_domain()
        simulation.set_obstacle(model.collision)
        line_renderer.set_box(model.outline)
        camera.distance = max(4.5, float(np.max(model.size)) * 3.2)
        apply_model_rotation()
        glfw.set_window_title(window, f"Atmosphere Model - {model.name}")
        if model.name == "Fallback box":
            status_text = f"Fallback box: {model_file.name}"
        else:
            status_text = f"Model loaded: {model.name}"

    def collect_config_data():
        return {
            "version": 1,
            "model_path": model_path_text,
            "record_path": record_path_text,
            "timer_seconds": timed_run_seconds,
            "simulation_speed": simulation_time_scale,
            "domain_scale": {
                "x": domain_scale_x,
                "y": domain_scale_y,
                "z": domain_scale_z,
            },
            "model_rotation_deg": {
                "x": model_rotate_x,
                "y": model_rotate_y,
                "z": model_rotate_z,
            },
            "object_reaction": {
                "move_force": object_movement_scale,
                "return_strength": object_return_strength,
                "hit_wobble": object_wobble_scale,
            },
            "environment": asdict(params),
        }

    def save_config(path_value: pathlib.Path):
        nonlocal status_text
        config_file = pathlib.Path(path_value).expanduser()
        try:
            config_file.parent.mkdir(parents=True, exist_ok=True)
            config_file.write_text(json.dumps(collect_config_data(), indent=2), encoding="utf-8")
            status_text = f"Config saved: {config_file.name}"
        except Exception as exc:  # noqa: BLE001
            status_text = f"Config save error: {exc}"

    def load_config(path_value: pathlib.Path):
        nonlocal model_path_text, record_path_text, timed_run_seconds, simulation_time_scale
        nonlocal domain_scale_x, domain_scale_y, domain_scale_z
        nonlocal model_rotate_x, model_rotate_y, model_rotate_z
        nonlocal object_movement_scale, object_return_strength, object_wobble_scale
        nonlocal timed_run_active, last_run_summary, status_text

        config_file = pathlib.Path(path_value).expanduser()
        if not config_file.exists():
            status_text = f"Config not found: {config_file}"
            return
        try:
            data = json.loads(config_file.read_text(encoding="utf-8"))
            env_data = data.get("environment", {})
            defaults = EnvironmentParams()
            for key, default_value in asdict(defaults).items():
                if key not in env_data:
                    continue
                setattr(params, key, env_data[key])

            if params.flow_mode not in FLOW_MODES:
                params.flow_mode = defaults.flow_mode

            simulation_time_scale = float(data.get("simulation_speed", simulation_time_scale))
            timed_run_seconds = float(data.get("timer_seconds", timed_run_seconds))
            record_path_text = str(data.get("record_path", record_path_text))

            domain_data = data.get("domain_scale", {})
            domain_scale_x = float(domain_data.get("x", domain_scale_x))
            domain_scale_y = float(domain_data.get("y", domain_scale_y))
            domain_scale_z = float(domain_data.get("z", domain_scale_z))

            rotation_data = data.get("model_rotation_deg", {})
            model_rotate_x = float(rotation_data.get("x", model_rotate_x))
            model_rotate_y = float(rotation_data.get("y", model_rotate_y))
            model_rotate_z = float(rotation_data.get("z", model_rotate_z))

            reaction_data = data.get("object_reaction", {})
            object_movement_scale = float(reaction_data.get("move_force", object_movement_scale))
            object_return_strength = float(reaction_data.get("return_strength", object_return_strength))
            object_wobble_scale = float(reaction_data.get("hit_wobble", object_wobble_scale))

            model_path_text = str(data.get("model_path", model_path_text))
            apply_model(pathlib.Path(model_path_text).expanduser())
            simulation.set_concentration(params.concentration)
            simulation.set_particle_mass(params.particle_mass)
            simulation.set_object_movement_scale(object_movement_scale)
            simulation.set_object_return_rate(object_return_strength)
            simulation.set_object_wobble_scale(object_wobble_scale)
            apply_domain()
            apply_model_rotation()
            simulation.reset()
            timed_run_active = False
            last_run_summary = None
            status_text = f"Config loaded: {config_file.name}"
        except Exception as exc:  # noqa: BLE001
            status_text = f"Config load error: {exc}"

    def config_presets():
        return sorted(CONFIG_DIR.glob("*.json"))

    apply_model(args.model)

    def start_recording():
        nonlocal status_text
        try:
            recorder.start(pathlib.Path(record_path_text).expanduser(), fps=30)
            status_text = f"Recording: {pathlib.Path(record_path_text).name}"
        except Exception as exc:  # noqa: BLE001
            status_text = f"Recording error: {exc}"

    def stop_recording():
        nonlocal status_text
        output_path = recorder.stop()
        if output_path is not None:
            status_text = f"Saved recording: {output_path}"

    def start_timed_run(with_record: bool):
        nonlocal paused, timed_run_active, last_run_summary, status_text
        simulation.reset()
        run_metrics.reset()
        last_run_summary = None
        timed_run_active = True
        paused = False
        if with_record:
            start_recording()
        elif recorder.active:
            stop_recording()
        status_text = f"Timed run: {timed_run_seconds:.1f}s"

    imgui, GlfwRenderer, IMGUI_ERROR = init_imgui_backend()
    imgui_renderer = None
    if imgui is not None and GlfwRenderer is not None:
        imgui.create_context()
        imgui_renderer = GlfwRenderer(window, attach_callbacks=False)

    def key_callback(win, key, scancode, action, mods):
        nonlocal paused, model_path_text, timed_run_active
        if imgui_renderer is not None:
            imgui_renderer.keyboard_callback(win, key, scancode, action, mods)
            io = imgui.get_io()
            shortcut_mod = mods & (glfw.MOD_SUPER | glfw.MOD_CONTROL)
            if io.want_capture_keyboard or io.want_text_input or shortcut_mod:
                return
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_SPACE:
                paused = not paused
            elif key == glfw.KEY_R:
                simulation.reset()
                timed_run_active = False
            elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD, glfw.KEY_PAGE_UP):
                camera.zoom(1.0)
            elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT, glfw.KEY_PAGE_DOWN):
                camera.zoom(-1.0)
            elif key == glfw.KEY_T:
                start_timed_run(with_record=False)
            elif key == glfw.KEY_V:
                if recorder.active:
                    stop_recording()
                else:
                    start_recording()
            elif key == glfw.KEY_1:
                model_path_text = str(bundled_models["Galileo"])
                apply_model(bundled_models["Galileo"])
            elif key == glfw.KEY_2:
                model_path_text = str(bundled_models["CYGNSS"])
                apply_model(bundled_models["CYGNSS"])
            elif key == glfw.KEY_3:
                model_path_text = str(bundled_models["CubeSat-2"])
                apply_model(bundled_models["CubeSat-2"])
            elif key == glfw.KEY_4:
                model_path_text = str(bundled_models["Zorkiy"])
                apply_model(bundled_models["Zorkiy"])

    def char_callback(win, codepoint):
        if imgui_renderer is not None:
            imgui_renderer.char_callback(win, codepoint)

    def scroll_callback(win, x_offset, y_offset):
        if imgui_renderer is not None:
            imgui_renderer.scroll_callback(win, x_offset, y_offset)
            if imgui.get_io().want_capture_mouse:
                return
        camera.zoom(y_offset * 2.0)

    def cursor_callback(win, x_value, y_value):
        if imgui_renderer is not None:
            imgui_renderer.mouse_callback(win, x_value, y_value)
            if imgui.get_io().want_capture_mouse:
                return
        camera.drag(win)

    def mouse_button_callback(win, button, action, mods):
        if imgui_renderer is not None:
            imgui_renderer.mouse_button_callback(win, button, action, mods)
            if imgui.get_io().want_capture_mouse:
                return
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                if mods & glfw.MOD_SHIFT:
                    camera.begin_drag(win, mode="zoom")
                else:
                    camera.begin_drag(win, mode="rotate")
            elif action == glfw.RELEASE:
                camera.end_drag()
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            if action == glfw.PRESS:
                camera.begin_drag(win, mode="zoom")
            elif action == glfw.RELEASE:
                camera.end_drag()

    glfw.set_key_callback(window, key_callback)
    glfw.set_char_callback(window, char_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_cursor_pos_callback(window, cursor_callback)
    glfw.set_mouse_button_callback(window, mouse_button_callback)

    last_time = glfw.get_time()

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        dt = min(0.03, now - last_time)
        last_time = now
        sim_dt = dt * simulation_time_scale

        if not paused:
            simulation.step(sim_dt)
            if timed_run_active:
                run_metrics.update(simulation, sim_dt)
                if run_metrics.elapsed >= timed_run_seconds:
                    timed_run_active = False
                    paused = True
                    last_run_summary = run_metrics.summary()
                    if recorder.active:
                        stop_recording()
                    status_text = f"Timed run complete: {timed_run_seconds:.1f}s"

        point_renderer.upload(simulation.get_render_data())

        width, height = glfw.get_framebuffer_size(window)
        if width <= 0 or height <= 0:
            glfw.poll_events()
            continue

        ctx.viewport = (0, 0, width, height)
        ctx.clear(*BACKGROUND, 1.0)

        projection = make_perspective(55.0, width / float(height), 0.05, 100.0)
        view = camera.view_matrix()

        ctx.disable(moderngl.DEPTH_TEST)
        line_renderer.draw(projection, view, simulation.object_offset, model_rotation)
        ctx.enable(moderngl.DEPTH_TEST)
        mesh_renderer.draw(
            projection,
            view,
            simulation.impact_level,
            simulation.object_wobble_angle,
            simulation.object_offset,
            model_rotation,
        )
        point_renderer.draw(projection, view, params.spawn_speed)

        if imgui_renderer is not None:
            imgui_renderer.process_inputs()
            imgui.new_frame()

            imgui.set_next_window_pos((12.0, 12.0), imgui.Cond_.always)
            imgui.set_next_window_size((380.0, 700.0), imgui.Cond_.always)
            imgui.begin("Environment")

            changed, model_path_text = imgui.input_text("Model path", model_path_text)
            if imgui.button("Load path"):
                model_path_text = str(normalize_model_path(model_path_text))
                apply_model(model_path_text)
            imgui.same_line()
            if imgui.button("Reset"):
                simulation.reset()
                run_metrics.reset()
                last_run_summary = None
                timed_run_active = False
                if recorder.active:
                    stop_recording()

            changed, config_path_text = imgui.input_text("Config path", config_path_text)
            if imgui.button("Load config"):
                load_config(pathlib.Path(config_path_text).expanduser())
            imgui.same_line()
            if imgui.button("Save config"):
                save_config(pathlib.Path(config_path_text).expanduser())

            preset_files = config_presets()
            for index, config_file in enumerate(preset_files[:4]):
                if imgui.button(f"Cfg {index + 1}: {config_file.stem}"):
                    config_path_text = str(config_file)
                    load_config(config_file)
                if index % 2 == 0 and index + 1 < min(len(preset_files), 4):
                    imgui.same_line()

            for index, model_name in enumerate(bundled_model_names):
                if imgui.button(f"{index + 1}. {model_name}"):
                    model_path_text = str(bundled_models[model_name])
                    apply_model(bundled_models[model_name])
                if index % 2 == 0 and index + 1 < len(bundled_model_names):
                    imgui.same_line()

            imgui.separator()
            imgui.text(f"Flow mode: {FLOW_LABELS.get(params.flow_mode, params.flow_mode)}")
            for index, flow_mode in enumerate(FLOW_MODES):
                if imgui.button(FLOW_LABELS.get(flow_mode, flow_mode)):
                    params.flow_mode = flow_mode
                    simulation.reset()
                if index % 2 == 0 and index + 1 < len(FLOW_MODES):
                    imgui.same_line()

            changed, concentration = imgui.slider_int("Concentration", params.concentration, 100, 20000)
            if changed:
                params.concentration = concentration
                simulation.set_concentration(concentration)
            changed_x, domain_scale_x = imgui.slider_float("Domain X", domain_scale_x, 0.35, 2.0)
            changed_y, domain_scale_y = imgui.slider_float("Domain Y", domain_scale_y, 0.35, 2.0)
            changed_z, domain_scale_z = imgui.slider_float("Domain Z", domain_scale_z, 0.35, 2.0)
            if changed_x or changed_y or changed_z:
                apply_domain()

            changed_speed, simulation_time_scale = imgui.slider_float("Simulation speed", simulation_time_scale, 0.1, 2.0)
            changed_force, object_movement_scale = imgui.slider_float("Object move force", object_movement_scale, 0.0, 5.0)
            changed_return, object_return_strength = imgui.slider_float("Return strength", object_return_strength, 0.0, 4.0)
            changed_wobble, object_wobble_scale = imgui.slider_float("Hit wobble", object_wobble_scale, 0.0, 6.0)
            if changed_force:
                simulation.set_object_movement_scale(object_movement_scale)
            if changed_return:
                simulation.set_object_return_rate(object_return_strength)
            if changed_wobble:
                simulation.set_object_wobble_scale(object_wobble_scale)

            changed, flow_x = imgui.slider_float("Flow X", params.flow_x, -4.0, 4.0)
            if changed:
                params.flow_x = flow_x
            changed, flow_y = imgui.slider_float("Flow Y", params.flow_y, -1.5, 1.5)
            if changed:
                params.flow_y = flow_y
            changed, flow_z = imgui.slider_float("Flow Z", params.flow_z, -1.5, 1.5)
            if changed:
                params.flow_z = flow_z
            changed, jet_width = imgui.slider_float("Jet width", params.jet_width, 0.4, 3.5)
            if changed:
                params.jet_width = jet_width
            changed, jet_height = imgui.slider_float("Jet height", params.jet_height, 0.4, 3.5)
            if changed:
                params.jet_height = jet_height
            changed, vortex_strength = imgui.slider_float("Vortex", params.vortex_strength, 0.0, 4.5)
            if changed:
                params.vortex_strength = vortex_strength
            changed, turbulence = imgui.slider_float("Turbulence", params.turbulence, 0.0, 1.5)
            if changed:
                params.turbulence = turbulence
            changed, drag_value = imgui.slider_float("Resistance", params.resistance, 0.05, 3.0)
            if changed:
                params.resistance = drag_value
            changed, particle_mass = imgui.slider_float("Particle mass", params.particle_mass, 0.05, 10.0)
            if changed:
                params.particle_mass = particle_mass
                simulation.set_particle_mass(particle_mass)
            changed, spawn_speed = imgui.slider_float("Spawn speed", params.spawn_speed, 0.5, 3.0)
            if changed:
                params.spawn_speed = spawn_speed
            changed, restitution = imgui.slider_float("Bounce", params.restitution, 0.1, 0.95)
            if changed:
                params.restitution = restitution
            changed, particle_bounce = imgui.slider_float("Particle bounce", params.particle_bounce, 0.1, 0.98)
            if changed:
                params.particle_bounce = particle_bounce
            changed, particle_mixing = imgui.slider_float("Particle mixing", params.particle_mixing, 0.0, 0.45)
            if changed:
                params.particle_mixing = particle_mixing
            changed, surface_flow = imgui.slider_float("Sliding on model", params.surface_sliding, 0.0, 0.9)
            if changed:
                params.surface_sliding = surface_flow
            changed, particle_size = imgui.slider_float("Particle size", params.particle_size, 2.0, 20.0)
            if changed:
                params.particle_size = particle_size
            changed_rot_x, model_rotate_x = imgui.slider_float("Rotate X", model_rotate_x, -180.0, 180.0)
            changed_rot_y, model_rotate_y = imgui.slider_float("Rotate Y", model_rotate_y, -180.0, 180.0)
            changed_rot_z, model_rotate_z = imgui.slider_float("Rotate Z", model_rotate_z, -180.0, 180.0)
            if changed_rot_x or changed_rot_y or changed_rot_z:
                apply_model_rotation()

            changed, paused = imgui.checkbox("Pause", paused)
            imgui.separator()
            changed, record_path_text = imgui.input_text("Record path", record_path_text)
            changed, timed_run_seconds = imgui.slider_float("Timer seconds", timed_run_seconds, 2.0, 60.0)
            if imgui.button("Start timer"):
                start_timed_run(with_record=False)
            imgui.same_line()
            if imgui.button("Timer + rec"):
                start_timed_run(with_record=True)
            imgui.same_line()
            if imgui.button("Stop timer"):
                timed_run_active = False
                paused = True
                if recorder.active:
                    stop_recording()
            if recorder.active:
                if imgui.button("Stop recording"):
                    stop_recording()
            else:
                if imgui.button("Start recording"):
                    start_recording()
            imgui.separator()
            imgui.text(f"Current model: {current_model.name}")
            imgui.text(f"Config: {pathlib.Path(config_path_text).name}")
            imgui.text(f"Model rotation: {model_rotate_x:.0f}, {model_rotate_y:.0f}, {model_rotate_z:.0f}")
            imgui.text(f"Particles: {simulation.count}")
            imgui.text(f"Domain scale: {domain_scale_x:.2f}, {domain_scale_y:.2f}, {domain_scale_z:.2f}")
            imgui.text(f"Hits total: {simulation.total_hits}")
            imgui.text(f"Hits this frame: {simulation.last_hits}")
            imgui.text(f"Particle collisions: {simulation.frame_particle_collisions}")
            imgui.text(f"Object reaction: {simulation.impact_level:.2f}")
            imgui.text(f"Timer: {run_metrics.elapsed:.1f} / {timed_run_seconds:.1f}s")
            imgui.text(f"Recording frames: {recorder.frame_count if recorder.active else 0}")
            imgui.text(status_text)
            imgui.separator()
            imgui.text("Particles: blue slow, red fast")
            imgui.text("Spawn speed = middle of color scale")
            imgui.text("Cyan frame: simulation domain, no collision")
            imgui.text("Yellow contour: model collision shape")
            imgui.text("Sliding on model = how much particles slip around the body")
            imgui.text("Return strength = how fast object goes back to center")
            imgui.text("Flow modes: wall, jet, block, tornado")
            imgui.text("Object movement and hit wobble = reaction")
            imgui.separator()
            imgui.text("Controls:")
            imgui.text("LMB rotate")
            imgui.text("Wheel or touchpad zoom")
            imgui.text("Shift+LMB or RMB drag zoom")
            imgui.text("+/- and PgUp/PgDn zoom")
            imgui.text(f"Simulation speed: x{simulation_time_scale:.2f}")
            imgui.text("Space pause")
            imgui.text("R reset")
            imgui.text("T timed run, V record")
            imgui.text("1..4 load NASA models")

            imgui.end()

            imgui.set_next_window_pos((404.0, 12.0), imgui.Cond_.always)
            imgui.set_next_window_size((360.0, 330.0), imgui.Cond_.always)
            imgui.begin("Interaction results")
            object_speed = float(np.linalg.norm(simulation.object_velocity))
            force_value = float(np.linalg.norm(simulation.frame_force))
            impulse_value = float(np.linalg.norm(simulation.frame_impulse))
            offset_value = float(np.linalg.norm(simulation.object_offset))
            imgui.text(f"Hits this frame: {simulation.last_hits}")
            imgui.text(f"Hits total: {simulation.total_hits}")
            imgui.text(f"Particle collisions: {simulation.frame_particle_collisions}")
            imgui.separator()
            imgui.text(f"Impulse: {impulse_value:.3f}")
            imgui.text(f"Force: {force_value:.3f}")
            imgui.text(f"Peak force: {simulation.peak_force:.3f}")
            imgui.text(f"Impact energy: {simulation.frame_energy:.3f}")
            imgui.text(f"Move force factor: {object_movement_scale:.2f}")
            imgui.text(f"Return strength: {object_return_strength:.2f}")
            imgui.text(f"Wobble factor: {object_wobble_scale:.2f}")
            imgui.text(f"Particle mass: {params.particle_mass:.2f}")
            imgui.separator()
            imgui.text(
                "Object shift: "
                f"{simulation.object_offset[0]:.3f}, "
                f"{simulation.object_offset[1]:.3f}, "
                f"{simulation.object_offset[2]:.3f}"
            )
            imgui.text(
                "Object velocity: "
                f"{simulation.object_velocity[0]:.3f}, "
                f"{simulation.object_velocity[1]:.3f}, "
                f"{simulation.object_velocity[2]:.3f}"
            )
            imgui.text(f"Shift length: {offset_value:.3f}")
            imgui.text(f"Max shift: {simulation.max_offset:.3f}")
            imgui.text(f"Object speed: {object_speed:.3f}")
            imgui.text(f"Wobble angle: {simulation.object_wobble_angle:.3f}")
            imgui.end()

            imgui.set_next_window_pos((776.0, 12.0), imgui.Cond_.always)
            imgui.set_next_window_size((360.0, 240.0), imgui.Cond_.always)
            imgui.begin("Run summary")
            if timed_run_active:
                imgui.text(f"Timer running: {run_metrics.elapsed:.2f} / {timed_run_seconds:.2f}s")
                imgui.text(f"Frames: {run_metrics.frames}")
                imgui.text(f"Hits so far: {run_metrics.total_hits}")
                imgui.text(f"Particle collisions: {run_metrics.particle_collisions}")
            elif last_run_summary is not None:
                imgui.text(f"Elapsed: {last_run_summary['elapsed']:.2f}s")
                imgui.text(f"Hits total: {last_run_summary['total_hits']:.0f}")
                imgui.text(f"Hits / second: {last_run_summary['hits_per_second']:.2f}")
                imgui.text(f"Particle collisions: {last_run_summary['particle_collisions']:.0f}")
                imgui.text(f"Average force: {last_run_summary['avg_force']:.3f}")
                imgui.text(f"Peak force: {last_run_summary['peak_force']:.3f}")
                imgui.text(f"Average impulse: {last_run_summary['avg_impulse']:.3f}")
                imgui.text(f"Energy sum: {last_run_summary['energy_sum']:.3f}")
                imgui.text(f"Average speed: {last_run_summary['avg_speed']:.3f}")
                imgui.text(f"Max speed: {last_run_summary['max_speed']:.3f}")
                imgui.text(f"Max shift: {last_run_summary['max_shift']:.3f}")
                imgui.text(f"Average impact: {last_run_summary['avg_impact']:.3f}")
            else:
                imgui.text("Start a timed run to collect metrics.")
                imgui.text("You can also record it to MP4.")
            imgui.end()

            imgui.render()
            imgui_renderer.render(imgui.get_draw_data())

        if recorder.active:
            pixels = ctx.screen.read(components=3, alignment=1)
            recorder.add_frame(pixels, width, height)

        glfw.swap_buffers(window)
        glfw.poll_events()

    if imgui_renderer is not None:
        imgui_renderer.shutdown()
    if recorder.active:
        recorder.stop()
    mesh_renderer.release()
    glfw.terminate()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
