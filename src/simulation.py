from dataclasses import dataclass

import numpy as np


FLOW_MODES = ("wall", "jet", "block", "tornado")


@dataclass
class EnvironmentParams:
    concentration: int = 500
    flow_mode: str = "wall"
    flow_x: float = 2.2
    flow_y: float = 0.0
    flow_z: float = 0.0
    turbulence: float = 0.35
    resistance: float = 1.2
    particle_size: float = 6.0
    particle_mass: float = 1.0
    spawn_speed: float = 1.4
    restitution: float = 0.65
    jet_width: float = 1.5
    jet_height: float = 1.0
    vortex_strength: float = 2.1
    particle_bounce: float = 0.85
    particle_mixing: float = 0.16
    surface_sliding: float = 0.45


class ParticleSimulation:
    def __init__(self, bounds: np.ndarray, obstacle: np.ndarray, params: EnvironmentParams):
        self.params = params
        self.bounds = np.array(bounds, dtype=np.float32)
        self.base_obstacle = obstacle
        self.model_rotation = np.eye(3, dtype=np.float32)
        self.model_rotation_inv = np.eye(3, dtype=np.float32)
        self.count = 0
        self.pos = np.zeros((0, 3), dtype=np.float32)
        self.vel = np.zeros((0, 3), dtype=np.float32)
        self.radius = np.zeros((0,), dtype=np.float32)
        self.mass = np.zeros((0,), dtype=np.float32)
        self.contact_time = np.zeros((0,), dtype=np.float32)
        self.total_hits = 0
        self.last_hits = 0
        self.frame_particle_collisions = 0
        self.total_particle_collisions = 0
        self.impact_level = 0.0
        self.time_value = 0.0
        self.object_offset = np.zeros(3, dtype=np.float32)
        self.object_velocity = np.zeros(3, dtype=np.float32)
        self.object_wobble_angle = 0.0
        self.object_wobble_velocity = 0.0
        self.object_mass = 28.0
        self.base_object_push_scale = 0.004
        self.object_movement_scale = 1.0
        self.object_wobble_scale = 1.0
        self.object_damping = 2.8
        self.object_return_rate = 1.2
        self.object_offset_limit = 0.9
        self.base_object_wobble_strength = 0.0045
        self.object_wobble_spring = 14.0
        self.object_wobble_damping = 3.8
        self.frame_impulse = np.zeros(3, dtype=np.float32)
        self.frame_force = np.zeros(3, dtype=np.float32)
        self.frame_energy = 0.0
        self.peak_force = 0.0
        self.max_offset = 0.0
        self.set_concentration(params.concentration)

    def set_obstacle(self, obstacle: np.ndarray):
        self.base_obstacle = obstacle
        self.reset()

    def set_bounds(self, bounds: np.ndarray):
        self.bounds = np.array(bounds, dtype=np.float32)
        self.reset()

    def set_model_rotation(self, rotation: np.ndarray):
        rotation = np.array(rotation, dtype=np.float32).reshape(3, 3)
        self.model_rotation = rotation
        self.model_rotation_inv = rotation.T

    def set_object_movement_scale(self, value: float):
        self.object_movement_scale = max(0.0, float(value))

    def set_object_return_rate(self, value: float):
        self.object_return_rate = max(0.0, float(value))

    def set_object_wobble_scale(self, value: float):
        self.object_wobble_scale = max(0.0, float(value))
        if self.object_wobble_scale == 0.0:
            self.object_wobble_angle = 0.0
            self.object_wobble_velocity = 0.0

    def set_particle_mass(self, value: float):
        self.params.particle_mass = max(0.05, float(value))
        if self.count:
            self.mass.fill(self.params.particle_mass)

    def set_concentration(self, concentration: int):
        concentration = max(100, int(concentration))
        if concentration == self.count:
            return
        self.count = concentration
        self.pos = np.zeros((self.count, 3), dtype=np.float32)
        self.vel = np.zeros((self.count, 3), dtype=np.float32)
        self.radius = np.full((self.count,), 0.035, dtype=np.float32)
        self.mass = np.full((self.count,), max(0.05, float(self.params.particle_mass)), dtype=np.float32)
        self.contact_time = np.zeros((self.count,), dtype=np.float32)
        self.reset()

    def reset(self):
        self.total_hits = 0
        self.last_hits = 0
        self.frame_particle_collisions = 0
        self.total_particle_collisions = 0
        self.impact_level = 0.0
        self.time_value = 0.0
        self.object_offset[:] = 0.0
        self.object_velocity[:] = 0.0
        self.object_wobble_angle = 0.0
        self.object_wobble_velocity = 0.0
        self.frame_impulse[:] = 0.0
        self.frame_force[:] = 0.0
        self.frame_energy = 0.0
        self.peak_force = 0.0
        self.max_offset = 0.0
        self.contact_time[:] = 0.0
        for index in range(self.count):
            self._respawn(index)

    def current_mean_speed(self) -> float:
        if self.count == 0:
            return 0.0
        return float(np.linalg.norm(self.vel, axis=1).mean())

    def current_max_speed(self) -> float:
        if self.count == 0:
            return 0.0
        return float(np.linalg.norm(self.vel, axis=1).max())

    def step(self, dt: float):
        self.last_hits = 0
        self.frame_particle_collisions = 0
        self.frame_impulse[:] = 0.0
        self.frame_force[:] = 0.0
        self.frame_energy = 0.0
        previous_offset = self.object_offset.copy()

        base_flow = self._flow_field(self.pos)
        swirl = np.stack(
            [
                np.sin(self.pos[:, 1] * 1.3 + self.time_value) * 0.35,
                np.cos(self.pos[:, 2] * 1.1 + self.time_value * 0.7) * 0.25,
                np.sin(self.pos[:, 0] * 0.9 - self.time_value * 0.5) * 0.35,
            ],
            axis=1,
        ).astype(np.float32)

        target = base_flow + swirl * self.params.turbulence
        self.vel += (target - self.vel) * self.params.resistance * dt
        self.pos += self.vel * dt

        self._solve_particle_collisions()

        low = self.bounds[0]
        high = self.bounds[1]
        for i in range(self.count):
            if self._is_out_of_domain(i, low, high):
                self._respawn(i)
                continue

            impulse = self._handle_obstacle(i, base_flow[i], dt)
            if impulse is not None:
                self.last_hits += 1
                self.total_hits += 1
                self.frame_impulse += impulse
                self.frame_energy += float(np.linalg.norm(impulse) ** 2) / max(self.object_mass, 1e-6)
            else:
                self.contact_time[i] = max(0.0, self.contact_time[i] - dt * 4.0)

        movement_scale = self.object_movement_scale
        self.object_velocity += self.frame_impulse * (self.base_object_push_scale * movement_scale)
        self.object_velocity += (
            -self.object_offset * self.object_return_rate
            - self.object_velocity * self.object_damping
        ) * dt
        self.object_offset += self.object_velocity * dt
        clipped_offset = np.clip(
            self.object_offset,
            -self.object_offset_limit,
            self.object_offset_limit,
        )
        clamped_axes = np.abs(clipped_offset - self.object_offset) > 1e-6
        self.object_offset = clipped_offset
        if np.any(clamped_axes):
            self.object_velocity[clamped_axes] = 0.0
        if self.last_hits == 0 and np.linalg.norm(self.object_offset) < 1e-4 and np.linalg.norm(self.object_velocity) < 1e-4:
            self.object_offset[:] = 0.0
            self.object_velocity[:] = 0.0
        self.object_velocity = (self.object_offset - previous_offset) / max(dt, 1e-6)
        self.max_offset = max(self.max_offset, float(np.linalg.norm(self.object_offset)))

        self.object_wobble_velocity += (
            float(self.frame_impulse[0])
            * self.base_object_wobble_strength
            * self.object_wobble_scale
        )
        self.object_wobble_velocity += (
            -self.object_wobble_angle * self.object_wobble_spring
            - self.object_wobble_velocity * self.object_wobble_damping
        ) * dt
        self.object_wobble_angle += self.object_wobble_velocity * dt

        if dt > 1e-6:
            self.frame_force = self.frame_impulse / dt
            self.peak_force = max(self.peak_force, float(np.linalg.norm(self.frame_force)))

        self.impact_level *= max(0.0, 1.0 - 2.0 * dt)
        if self.last_hits:
            self.impact_level = min(1.0, self.impact_level + self.last_hits / max(self.count, 1) * 12.0)
        self.time_value += dt

    def get_render_data(self) -> np.ndarray:
        speed = np.linalg.norm(self.vel, axis=1).astype(np.float32)
        point_radius = np.full((self.count, 1), self.params.particle_size, dtype=np.float32)
        return np.hstack([self.pos, point_radius, speed[:, None]]).astype(np.float32)

    def obstacle_bounds(self) -> np.ndarray:
        return self.bounds

    def _is_out_of_domain(self, index: int, low: np.ndarray, high: np.ndarray) -> bool:
        point = self.pos[index]
        return bool(np.any(point < low) or np.any(point > high))

    def _flow_field(self, points: np.ndarray) -> np.ndarray:
        flow = np.array([self.params.flow_x, self.params.flow_y, self.params.flow_z], dtype=np.float32)
        result = np.repeat(flow[None, :], len(points), axis=0).astype(np.float32)
        mode = self.params.flow_mode
        if mode == "wall":
            return result

        y = points[:, 1]
        z = points[:, 2]
        width = max(0.4, float(self.params.jet_width))
        height = max(0.4, float(self.params.jet_height))
        rect_profile = self._rectangular_profile(y, z, height, width)

        if mode == "jet":
            result *= (0.15 + 0.85 * rect_profile[:, None]).astype(np.float32)
            return result

        if mode == "block":
            block_profile = ((np.abs(y) <= height * 0.5) & (np.abs(z) <= width * 0.5)).astype(np.float32)
            result *= (0.02 + 0.98 * block_profile[:, None]).astype(np.float32)
            return result

        x = points[:, 0]
        radius = np.sqrt(y * y + z * z)
        core_radius = max(0.25, 0.45 * max(width, height))
        core = np.exp(-((radius / core_radius) ** 2)).astype(np.float32)
        axial_focus = np.exp(-((x / 1.6) ** 2)).astype(np.float32)
        safe_radius = np.maximum(radius, 1e-5)
        tangent_y = -z / safe_radius
        tangent_z = y / safe_radius
        forward = float(flow[0])
        if abs(forward) < 0.2:
            forward = 1.8
        focus_pull = 0.55 + 1.45 * axial_focus
        result[:, 0] = forward * (0.65 + 0.35 * core)
        result[:, 1] = flow[1] + tangent_y * self.params.vortex_strength * core - y * focus_pull
        result[:, 2] = flow[2] + tangent_z * self.params.vortex_strength * core - z * focus_pull
        return result

    def _rectangular_profile(self, y: np.ndarray, z: np.ndarray, height: float, width: float) -> np.ndarray:
        hy = max(0.2, height * 0.5)
        hz = max(0.2, width * 0.5)
        y_term = np.clip(1.0 - np.abs(y) / hy, 0.0, 1.0)
        z_term = np.clip(1.0 - np.abs(z) / hz, 0.0, 1.0)
        return np.power(y_term * z_term, 0.35, dtype=np.float32)

    def _solve_particle_collisions(self):
        if self.count < 2:
            return
        cell_size = float(max(np.max(self.radius) * 4.0, 0.18))
        cells = np.floor(self.pos / cell_size).astype(np.int32)
        grid: dict[tuple[int, int, int], list[int]] = {}
        for index, cell in enumerate(cells):
            key = (int(cell[0]), int(cell[1]), int(cell[2]))
            grid.setdefault(key, []).append(index)

        bounce = float(np.clip(self.params.particle_bounce, 0.1, 0.98))
        mixing = float(np.clip(self.params.particle_mixing, 0.0, 0.45))
        offsets = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx < 0:
                        continue
                    if dx == 0 and dy < 0:
                        continue
                    if dx == 0 and dy == 0 and dz < 0:
                        continue
                    offsets.append((dx, dy, dz))

        for cell_key, indices in grid.items():
            for offset in offsets:
                neighbor_key = (cell_key[0] + offset[0], cell_key[1] + offset[1], cell_key[2] + offset[2])
                neighbor_indices = grid.get(neighbor_key)
                if not neighbor_indices:
                    continue
                for i in indices:
                    for j in neighbor_indices:
                        if j <= i:
                            continue
                        delta = self.pos[j] - self.pos[i]
                        dist2 = float(np.dot(delta, delta))
                        min_dist = float(self.radius[i] + self.radius[j])
                        if dist2 >= min_dist * min_dist:
                            continue
                        if dist2 < 1e-10:
                            delta = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                            dist = 1e-5
                        else:
                            dist = float(np.sqrt(dist2))
                        normal = delta / max(dist, 1e-6)
                        overlap = min_dist - dist
                        correction = normal * (overlap * 0.5)
                        self.pos[i] -= correction
                        self.pos[j] += correction

                        rel = self.vel[j] - self.vel[i]
                        rel_normal = float(np.dot(rel, normal))
                        tangent = rel - normal * rel_normal
                        if rel_normal < 0.0:
                            inv_mass = 1.0 / self.mass[i] + 1.0 / self.mass[j]
                            impulse_mag = -(1.0 + bounce) * rel_normal / max(inv_mass, 1e-6)
                            impulse = normal * impulse_mag
                            self.vel[i] -= impulse / self.mass[i]
                            self.vel[j] += impulse / self.mass[j]
                            if mixing > 0.0:
                                mix_push = tangent * (mixing * 0.5)
                                self.vel[i] += mix_push
                                self.vel[j] -= mix_push
                            self.frame_particle_collisions += 1
                            self.total_particle_collisions += 1

    def _respawn(self, index: int):
        low = self.bounds[0]
        high = self.bounds[1]
        direction = -1.0 if self.params.flow_x < -0.05 else 1.0
        if direction > 0.0:
            self.pos[index, 0] = low[0] + np.random.rand() * 0.2
        else:
            self.pos[index, 0] = high[0] - np.random.rand() * 0.2

        mode = self.params.flow_mode
        if mode in ("jet", "block"):
            self._spawn_rectangular(index)
        elif mode == "tornado":
            self._spawn_tornado(index)
        else:
            spread_y = (high[1] - low[1]) * 0.45
            spread_z = (high[2] - low[2]) * 0.45
            self.pos[index, 1] = (np.random.rand() * 2.0 - 1.0) * spread_y
            self.pos[index, 2] = (np.random.rand() * 2.0 - 1.0) * spread_z

        base_speed = max(abs(self.params.flow_x), self.params.spawn_speed)
        self.vel[index, 0] = direction * (base_speed + np.random.rand() * 0.4)
        self.vel[index, 1] = self.params.flow_y + (np.random.rand() * 2.0 - 1.0) * 0.2
        self.vel[index, 2] = self.params.flow_z + (np.random.rand() * 2.0 - 1.0) * 0.2
        self.contact_time[index] = 0.0

        if mode == "tornado":
            angle = float(np.arctan2(self.pos[index, 2], self.pos[index, 1]))
            swirl = self.params.vortex_strength * 0.5
            self.vel[index, 1] += -np.sin(angle) * swirl
            self.vel[index, 2] += np.cos(angle) * swirl

    def _spawn_rectangular(self, index: int):
        height = max(0.4, float(self.params.jet_height))
        width = max(0.4, float(self.params.jet_width))
        self.pos[index, 1] = (np.random.rand() * 2.0 - 1.0) * height * 0.45
        self.pos[index, 2] = (np.random.rand() * 2.0 - 1.0) * width * 0.45

    def _spawn_tornado(self, index: int):
        radius = max(0.22, 0.30 * max(float(self.params.jet_width), float(self.params.jet_height)))
        angle = np.random.rand() * np.pi * 2.0
        radial = np.sqrt(np.random.rand()) * radius
        self.pos[index, 1] = np.cos(angle) * radial
        self.pos[index, 2] = np.sin(angle) * radial

    def _handle_obstacle(self, index: int, local_flow: np.ndarray, dt: float):
        radius = float(self.radius[index])
        particle_mass = max(float(self.mass[index]), 1e-6)
        point = self.pos[index]
        distance = self._sample_obstacle_distance(point)
        if distance is None or distance > radius:
            return None

        self.contact_time[index] += dt
        velocity = self.vel[index].copy()
        normal = self._sample_obstacle_normal(point)
        if np.linalg.norm(normal) < 1e-6:
            speed = float(np.linalg.norm(velocity))
            if speed > 1e-6:
                normal = -velocity / speed
            else:
                local_point = point - self.object_offset
                normal = local_point / max(float(np.linalg.norm(local_point)), 1e-6)
        if float(np.dot(normal, velocity)) > 0.0:
            normal = -normal

        self.pos[index] += normal * max(radius - distance + 0.01, 0.0)
        normal_speed = float(np.dot(velocity, normal))
        normal_component = normal * normal_speed
        tangent_component = velocity - normal_component
        relative_normal_speed = float(np.dot(velocity - self.object_velocity, normal))
        surface_flow = local_flow - normal * float(np.dot(local_flow, normal))
        face_vector = point - self.object_offset
        face_tangent = face_vector - normal * float(np.dot(face_vector, normal))
        face_tangent_norm = float(np.linalg.norm(face_tangent))
        if face_tangent_norm > 1e-6:
            face_tangent = face_tangent / face_tangent_norm
        else:
            face_tangent = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if abs(float(np.dot(face_tangent, normal))) > 0.8:
                face_tangent = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        surface_resistance = float(np.clip(self.params.resistance * 0.15, 0.0, 0.95))
        tangent_keep = 1.0 - surface_resistance
        tangent_component = tangent_component * tangent_keep + surface_flow * self.params.surface_sliding + face_tangent * 0.38
        if relative_normal_speed < 0.0:
            inv_mass = 1.0 / particle_mass + 1.0 / max(self.object_mass, 1e-6)
            impulse_mag = -(1.0 + self.params.restitution) * relative_normal_speed / max(inv_mass, 1e-6)
            post_collision_velocity = velocity + normal * (impulse_mag / particle_mass)
            rebound = normal * float(np.dot(post_collision_velocity, normal))
        else:
            rebound = normal * 0.05
        self.vel[index] = tangent_component + rebound + normal * 0.03
        self.pos[index] += face_tangent * 0.018 + normal * 0.01

        if self.contact_time[index] > 0.08:
            self.vel[index] += surface_flow * 0.45 + face_tangent * 0.18
        if self.contact_time[index] > 0.18 or np.linalg.norm(self.vel[index]) < 0.35:
            self.vel[index] += surface_flow * 0.75 + face_tangent * 0.32 + normal * 0.28
            self.contact_time[index] = 0.0

        object_impulse = particle_mass * (velocity - self.vel[index])
        return object_impulse.astype(np.float32)

    def _sample_obstacle_distance(self, point: np.ndarray):
        field = self.base_obstacle
        if field is None:
            return None
        local_point = self.model_rotation_inv @ (point - self.object_offset)
        local = (local_point - field.origin) / field.pitch
        if np.any(local < 0.0) or np.any(local > (np.array(field.shape, dtype=np.float32) - 1.001)):
            return None
        return float(self._trilinear_sample(field.distance, local))

    def _sample_obstacle_normal(self, point: np.ndarray) -> np.ndarray:
        field = self.base_obstacle
        eps = float(field.pitch)
        local_point = self.model_rotation_inv @ (point - self.object_offset)
        dx = self._sample_obstacle_distance_local(local_point + np.array([eps, 0.0, 0.0], dtype=np.float32))
        dx2 = self._sample_obstacle_distance_local(local_point - np.array([eps, 0.0, 0.0], dtype=np.float32))
        dy = self._sample_obstacle_distance_local(local_point + np.array([0.0, eps, 0.0], dtype=np.float32))
        dy2 = self._sample_obstacle_distance_local(local_point - np.array([0.0, eps, 0.0], dtype=np.float32))
        dz = self._sample_obstacle_distance_local(local_point + np.array([0.0, 0.0, eps], dtype=np.float32))
        dz2 = self._sample_obstacle_distance_local(local_point - np.array([0.0, 0.0, eps], dtype=np.float32))
        samples = [dx, dx2, dy, dy2, dz, dz2]
        if any(value is None for value in samples):
            return np.zeros(3, dtype=np.float32)
        gradient_local = np.array(
            [dx - dx2, dy - dy2, dz - dz2],
            dtype=np.float32,
        ) / max(2.0 * eps, 1e-6)
        norm = float(np.linalg.norm(gradient_local))
        if norm < 1e-6:
            return np.zeros(3, dtype=np.float32)
        return self.model_rotation @ (gradient_local / norm)

    def _sample_obstacle_distance_local(self, local_point: np.ndarray):
        field = self.base_obstacle
        if field is None:
            return None
        local = (local_point - field.origin) / field.pitch
        if np.any(local < 0.0) or np.any(local > (np.array(field.shape, dtype=np.float32) - 1.001)):
            return None
        return float(self._trilinear_sample(field.distance, local))

    def _trilinear_sample(self, field: np.ndarray, local: np.ndarray) -> float:
        base = np.floor(local).astype(np.int32)
        frac = local - base
        max_base = np.array(field.shape, dtype=np.int32) - 2
        base = np.clip(base, 0, max_base)
        x0, y0, z0 = base
        x1, y1, z1 = base + 1
        xd, yd, zd = frac
        c000 = field[x0, y0, z0]
        c100 = field[x1, y0, z0]
        c010 = field[x0, y1, z0]
        c110 = field[x1, y1, z0]
        c001 = field[x0, y0, z1]
        c101 = field[x1, y0, z1]
        c011 = field[x0, y1, z1]
        c111 = field[x1, y1, z1]
        c00 = c000 * (1.0 - xd) + c100 * xd
        c10 = c010 * (1.0 - xd) + c110 * xd
        c01 = c001 * (1.0 - xd) + c101 * xd
        c11 = c011 * (1.0 - xd) + c111 * xd
        c0 = c00 * (1.0 - yd) + c10 * yd
        c1 = c01 * (1.0 - yd) + c11 * yd
        return float(c0 * (1.0 - zd) + c1 * zd)



def build_domain(model_bounds: np.ndarray, scale=1.0) -> np.ndarray:
    size = model_bounds[1] - model_bounds[0]
    if np.isscalar(scale):
        scale_vec = np.full(3, max(0.3, float(scale)), dtype=np.float32)
    else:
        scale_vec = np.array(scale, dtype=np.float32)
        scale_vec = np.maximum(scale_vec, 0.3)
    padding = np.array(
        [
            max(2.0, float(size[0]) * 3.0) * scale_vec[0],
            max(1.4, float(size[1]) * 1.5) * scale_vec[1],
            max(1.4, float(size[2]) * 1.5) * scale_vec[2],
        ],
        dtype=np.float32,
    )
    return np.array([model_bounds[0] - padding, model_bounds[1] + padding], dtype=np.float32)
