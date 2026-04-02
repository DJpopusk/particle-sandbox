from dataclasses import dataclass
import pathlib

import numpy as np


class FrameRecorder:
    def __init__(self):
        self.writer = None
        self.output_path = None
        self.frame_count = 0
        self.error_text = ""

    @property
    def active(self) -> bool:
        return self.writer is not None

    def start(self, output_path: pathlib.Path, fps: int = 30):
        if self.writer is not None:
            self.stop()
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("imageio is not installed") from exc
        self.writer = imageio.get_writer(
            output_path,
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=None,
        )
        self.output_path = output_path
        self.frame_count = 0
        self.error_text = ""

    def add_frame(self, pixels: bytes, width: int, height: int):
        if self.writer is None:
            return
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
        self.writer.append_data(np.flipud(frame))
        self.frame_count += 1

    def stop(self):
        if self.writer is None:
            return None
        self.writer.close()
        self.writer = None
        return self.output_path


@dataclass
class RunMetrics:
    elapsed: float = 0.0
    frames: int = 0
    total_hits: int = 0
    particle_collisions: int = 0
    impulse_sum: float = 0.0
    force_sum: float = 0.0
    peak_force: float = 0.0
    energy_sum: float = 0.0
    mean_speed_sum: float = 0.0
    max_speed: float = 0.0
    max_shift: float = 0.0
    impact_sum: float = 0.0

    def reset(self):
        self.elapsed = 0.0
        self.frames = 0
        self.total_hits = 0
        self.particle_collisions = 0
        self.impulse_sum = 0.0
        self.force_sum = 0.0
        self.peak_force = 0.0
        self.energy_sum = 0.0
        self.mean_speed_sum = 0.0
        self.max_speed = 0.0
        self.max_shift = 0.0
        self.impact_sum = 0.0

    def update(self, simulation, dt: float):
        self.elapsed += dt
        self.frames += 1
        self.total_hits += simulation.last_hits
        self.particle_collisions += simulation.frame_particle_collisions
        self.impulse_sum += float(np.linalg.norm(simulation.frame_impulse))
        force_value = float(np.linalg.norm(simulation.frame_force))
        self.force_sum += force_value
        self.peak_force = max(self.peak_force, force_value)
        self.energy_sum += float(simulation.frame_energy)
        mean_speed = simulation.current_mean_speed()
        self.mean_speed_sum += mean_speed
        self.max_speed = max(self.max_speed, simulation.current_max_speed())
        self.max_shift = max(self.max_shift, float(np.linalg.norm(simulation.object_offset)))
        self.impact_sum += float(simulation.impact_level)

    def summary(self) -> dict[str, float]:
        frames = max(self.frames, 1)
        elapsed = max(self.elapsed, 1e-6)
        return {
            "elapsed": self.elapsed,
            "frames": float(self.frames),
            "total_hits": float(self.total_hits),
            "particle_collisions": float(self.particle_collisions),
            "hits_per_second": self.total_hits / elapsed,
            "avg_impulse": self.impulse_sum / frames,
            "avg_force": self.force_sum / frames,
            "peak_force": self.peak_force,
            "energy_sum": self.energy_sum,
            "avg_speed": self.mean_speed_sum / frames,
            "max_speed": self.max_speed,
            "max_shift": self.max_shift,
            "avg_impact": self.impact_sum / frames,
        }
