"""Build-time adapter for the sealed 1064-sphere/eight-body MORA benchmark.

There is no Python/MORA callback during Query or QueryBatch. Real radii are
preserved; historical environment/self margins are configuration thresholds.
"""
from pathlib import Path
import numpy as np
from shua import (CompileModel, KinematicsDescription, PoeDescription, JointNode,
    JointType, CollisionDescription, Body, Sphere, CollisionPair, MapResource,
    MapSnapshot, StandardDhCalibration, UnsupportedCalibration)


def _table(rows):
    return np.array([[r.a, r.alpha, r.d, r.theta] for r in rows], np.float64)


def scene_descriptions(scene, *, include_environment=True, include_self=True,
                       nominal_dh=None, reference_homes=None, model_id=1, revision=1):
    robot = scene.robot
    flexibility = np.asarray(robot.GetFlexibility(), dtype=np.float64)
    if not np.isfinite(flexibility).all():
        raise ValueError('MORA flexibility must be finite')
    if np.any(flexibility != 0):
        raise UnsupportedCalibration('Nonzero MORA flexibility cannot be imported as rigid POE')
    directions = np.asarray(robot.GetJointDirection(), dtype=np.float64)
    effective = _table(robot.GetDHparams())
    if effective.shape != (7, 4) or directions.shape != (6,):
        raise ValueError('This benchmark adapter requires MORA six-axis/seven-row standard DH')
    poses = np.asarray([np.asarray(p.matrix) for p in robot.ComputeLinkPose(np.zeros(6))])
    if poses.shape != (8, 4, 4):
        raise ValueError('Benchmark requires base, six links and tool reference poses')
    base = poses[0].copy()
    homes = np.linalg.inv(base)[None] @ poses
    if (nominal_dh is None) != (reference_homes is None):
        raise ValueError('Nominal DH and reference homes must be supplied together')
    if nominal_dh is not None:
        nominal = np.asarray(nominal_dh, dtype=np.float64)
        if nominal.shape != (7, 4):
            raise ValueError('Nominal MORA DH must be a (7,4) a/alpha/d/theta table')
        dh = StandardDhCalibration(nominal, effective, reference_homes, tuple(range(8)),
            (-1, 1, 2, 3, 4, 5, 6, 6), (1, 2, 3, 4, 5, 6), (JointType.Revolute,)*6,
            tuple(range(6)), directions, flexibility=flexibility)
        kin = KinematicsDescription(6, standard_dh=dh, root_pose=base, model_id=model_id, revision=revision)
    else:
        # MORA has already applied its fixed nominal frame compensation to
        # these homes. Axis extraction uses effective DH and direction once.
        from shua.model import _dh_transform
        chain = _dh_transform(effective[0], 0.)
        nodes = [JointNode(0, home=homes[0], name='base')]
        for i in range(6):
            omega = chain[:3, 2]*directions[i]
            screw = np.r_[omega, -np.cross(omega, chain[:3, 3])]
            nodes.append(JointNode(i+1, i, JointType.Revolute, i, screw, homes[i+1], f'link{i+1}'))
            chain = chain @ _dh_transform(effective[i+1], effective[i+1, 3])
        nodes.append(JointNode(7, 6, home=homes[7], name='tool'))
        kin = KinematicsDescription(6, poe=PoeDescription(nodes), root_pose=base, model_id=model_id, revision=revision)
    if len(scene.radii) != 1064 or len(scene.self_pairs) != 17 or len(scene.layers) != 2:
        raise ValueError('Unexpected benchmark sphere/pair/map counts (expected 1064/17/2)')
    bodies = [Body(i, i, scene.frame_offsets[i], robot_id=0, link_id=i, name=f'body{i}') for i in range(8)]
    spheres = [Sphere(i, int(group), center, radius) for i, (group, center, radius) in
               enumerate(zip(scene.group, scene.local, scene.radii, strict=True))]
    pairs = []
    if include_self:
        pairs += [CollisionPair(i, int(a), int(b), is_self=True) for i, (a, b) in enumerate(scene.self_pairs)]
    if include_environment:
        pairs += [CollisionPair(17+i, i, map_id=int(layer)) for i, layer in enumerate(scene.layer_for_group)]
    return kin, CollisionDescription(bodies, spheres, pairs)


def compile_scene(scene, *, dll_path=None, include_environment=True, include_self=True,
                  nominal_dh=None, reference_homes=None, model_id=1, revision=1):
    kin, collision = scene_descriptions(scene, include_environment=include_environment, include_self=include_self,
        nominal_dh=nominal_dh, reference_homes=reference_homes, model_id=model_id, revision=revision)
    return CompileModel(kin, collision, dll_path=dll_path or Path(__file__).resolve().parents[2]/'build/Release/shua_core.dll')


def snapshot_maps(maps):
    """Borrow sealed read-only fields and retain their storage owners."""
    resources = []
    for i, (values, meta) in enumerate(zip(maps.fields, maps.metadata, strict=True)):
        if list(values.shape) != list(reversed(meta['dims_xyz'])):
            raise ValueError('Map shape does not match sealed xyz dimensions')
        resources.append(MapResource(i, values, meta['origin_m'], meta.get('resolution_m', .002), copy=False, metadata=meta))
    return MapSnapshot(resources)
