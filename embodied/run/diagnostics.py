"""Opt-in, worker-local UAV evaluation diagnostics; never changes observations."""
import hashlib
import json
from pathlib import Path

import numpy as np


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(value), sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def recording_factory(factory, directory, mode, quota, worker):
    return DiagnosticEnv(factory(), directory, mode, quota, worker)


class DiagnosticEnv:
    def __init__(self, env, directory, mode, quota, worker):
        self.env = env
        self.directory = Path(directory)
        self.mode, self.quota, self.worker = mode, quota, worker
        self.completed = 0
        self.rows = []
        self.physics = env
        while not hasattr(type(self.physics), '_resample_task'):
            self.physics = self.physics.env
        self.previous = None

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.env, name)

    def step(self, action):
        # Copy BEFORE stepping: this is the action that produced the returned state.
        executed = np.array(action['action'], copy=True)
        obs = self.env.step(action)
        if self.completed >= self.quota:
            return obs
        p = self.physics
        state = np.array(p._getDroneStateVector(0), copy=True)
        first = bool(obs['is_first'])
        if first:
            self.rows = []
            self.previous = state
            self.length = 0.0
            self.steps = 0
            self.geometry = dict(seed=int(p.CURRENT_EVAL_SEED),
                start=state[:3], goal=p.TARGET_POS.copy(), bounds=p.BOUNDS,
                static_boxes=p._obstacle_specs,
                dynamic_cylinders=p._dynamic_obstacle_specs,
                static_body_ids=list(p._static_obstacle_ids),
                dynamic_body_ids=list(p._dynamic_obstacle_ids),
                ctrl_freq=p.CTRL_FREQ, pyb_freq=p.PYB_FREQ,
                speed_limit=p.SPEED_LIMIT, collision_distance=p.COLLISION_DISTANCE,
                lidar_range=p.LIDAR_RANGE, lidar_start_offset=p.LIDAR_START_OFFSET)
            # Freeze lists that moving-obstacle updates might mutate.
            self.geometry = plain(self.geometry)
        else:
            self.steps += 1
            self.length += float(np.linalg.norm(state[:3] - self.previous[:3]))
        bounds = np.asarray(p.BOUNDS)
        margins = np.stack((state[:3] - bounds[:, 0], bounds[:, 1] - state[:3]), axis=1)
        events = dict(horizontal_oob=bool((margins[:2] < 0).any()),
            below_floor=bool(margins[2, 0] < 0), above_ceiling=bool(margins[2, 1] < 0),
            roll_limit=bool(abs(state[7]) > 1.2), pitch_limit=bool(abs(state[8]) > 1.2))
        # Independent diagnostic query: do not touch reward/termination clearance cache.
        import pybullet as bullet
        nearby = []
        radius = max(1.0, float(p.COLLISION_DISTANCE) + 0.05)
        for kind, ids in [('static', p._static_obstacle_ids), ('dynamic', p._dynamic_obstacle_ids)]:
            for body in ids:
                points = bullet.getClosestPoints(int(p.DRONE_IDS[0]), body,
                    distance=radius, physicsClientId=p.CLIENT)
                if points:
                    nearby.append(dict(body_id=int(body), kind=kind,
                        clearance=min(float(x[8]) for x in points)))
        # BaseRLAviary buffers the action received after outer action wrappers.
        # Prefer that value to the pre-wrapper driver action for command metrics.
        submitted = executed
        if not first and hasattr(p, 'action_buffer') and len(p.action_buffer):
            executed = np.array(p.action_buffer[-1], copy=True).reshape(-1)
        direction = executed.reshape(-1)[:3]
        norm = np.linalg.norm(direction)
        command = (p.SPEED_LIMIT * abs(executed.reshape(-1)[3]) * direction / norm
                   if norm else np.zeros(3))
        row = dict(step=self.steps, time_s=self.steps / p.CTRL_FREQ,
            state=state, boundary_margins=margins, events=events,
            nearby_obstacles=nearby, clearance_query_radius=radius,
            dynamic_cylinders=plain(p._dynamic_obstacle_specs),
            action_submitted=None if first else submitted,
            action_executed=None if first else executed,
            target_velocity=None if first else command,
            reward=float(obs['reward']), is_first=first, is_last=bool(obs['is_last']))
        if self.mode == 'full':
            row['observation'] = {k: np.array(v, copy=True) for k, v in obs.items()
                                  if not k.startswith('log/')}
            self.rows.append(plain(row))
        self.previous = state
        if obs['is_last']:
            stem = f'worker_{self.worker:03d}_episode_{self.completed:04d}_seed_{p.CURRENT_EVAL_SEED}'
            geometry_text = json.dumps(self.geometry, sort_keys=True)
            summary = dict(schema_version=1, worker=self.worker, episode=self.completed,
                seed=int(p.CURRENT_EVAL_SEED), steps=self.steps, path_length=self.length,
                geometry_sha256=hashlib.sha256(geometry_text.encode()).hexdigest(),
                terminal=row, outcome={k.split('/')[-1]: plain(v) for k, v in obs.items()
                                      if k.startswith('log/') and np.ndim(v) == 0})
            if self.mode == 'full':
                path = self.directory / (stem + '.trajectory.jsonl')
                temporary = path.with_suffix('.tmp')
                temporary.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in self.rows))
                temporary.replace(path)
                summary['trajectory'] = path.name
            write_json(self.directory / (stem + '.map.json'), self.geometry)
            write_json(self.directory / (stem + '.episode.json'), summary)
            self.completed += 1
            self.rows = []
        return obs
