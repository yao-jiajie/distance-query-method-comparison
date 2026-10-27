"""Extract a local scene from saved source geometry; no decomposition or benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


ARM = '2100853058689830912'
TOOL = '2085287965436678144'
FIXED_ARM = '2100854484769968128'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def transformed_bounds(bounds, transform):
    low, high = np.asarray(bounds, dtype=float)
    corners = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    world = corners @ transform[:3, :3].T + transform[:3, 3]
    return np.array([world.min(axis=0), world.max(axis=0)])


def intersects(bounds, center, radius):
    low, high = np.asarray(bounds)
    delta = np.maximum(np.maximum(low - center, center - high), 0.)
    return bool(np.dot(delta, delta) <= radius * radius)


def write_ply(path, mesh):
    vertices = np.empty(len(mesh.vertices), dtype=[('x', '<f8'), ('y', '<f8'), ('z', '<f8')])
    for axis, name in enumerate(('x', 'y', 'z')):
        vertices[name] = mesh.vertices[:, axis]
    faces = np.empty(len(mesh.faces), dtype=[('count', 'u1'), ('indices', '<i4', (3,))])
    faces['count'] = 3
    faces['indices'] = mesh.faces
    header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n'
              'property double x\nproperty double y\nproperty double z\n'
              f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        vertices.tofile(stream)
        faces.tofile(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', default='assets/scenes/fanuc_01_local')
    parser.add_argument('--environment-margin-m', type=float, default=.012)
    args = parser.parse_args()
    if not math.isfinite(args.environment_margin_m) or args.environment_margin_m < 0:
        raise ValueError('Invalid environment margin')
    source = args.source_project.resolve()
    project = args.project_root.resolve()
    destination = (project / args.output).resolve()
    if not destination.is_relative_to(project) or destination == project:
        raise ValueError('Output must be a subdirectory of the project')
    if destination.exists():
        raise ValueError('Output already exists; choose a new output directory')
    staging = destination.with_name(destination.name + '.preparing')
    staging.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(source))
    from scene_viewer.scene import Scene, origin_matrix, pose_matrix, vector

    config_path = source / 'assets/docker_config/config.json'
    assets = config_path.parent
    config = json.loads(config_path.read_text())
    scene = Scene(config_path)
    world = scene.world_transforms()
    items = {}

    def collect(groups):
        for entries in groups.values():
            for item in entries:
                if item.get('urdf_path'):
                    items[str(item['id'])] = item
                collect(item.get('link_components') or {})
    collect(config['components'])
    urdfs = {key: (assets / item['urdf_path']).resolve() for key, item in items.items()}
    parsed = {key: ET.parse(path).getroot() for key, path in urdfs.items()}
    arm, tool = scene.components[ARM], scene.components[TOOL]
    if len(arm.movable_joints) != 6 or any(j.kind != 'revolute' for j in arm.movable_joints):
        raise ValueError('Expected the selected six-revolute-joint robot')
    if tool.parent_id != ARM or tool.parent_link != 'link6' or tool.movable_joints:
        raise ValueError('Expected a rigid tool attached to link6')

    copied = {}
    def copy_checked(original, relative):
        original = Path(original).resolve()
        path = staging / relative
        identity = sha(original)
        if path.exists():
            if sha(path) != identity:
                raise ValueError('Conflicting copied asset: ' + str(relative))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, path)
            if sha(path) != identity:
                raise ValueError('Copied asset hash mismatch')
        copied[str(relative)] = {'source': str(original), 'bytes': path.stat().st_size, 'sha256': identity}
        return str(relative)

    first = arm.movable_joints[0]
    center = (world[ARM][first.parent] @ first.origin)[:3, 3]
    budgets = {first.child: 0.}
    offset = 0.
    for joint in arm.movable_joints[1:]:
        offset += float(np.linalg.norm(joint.origin[:3, 3]))
        budgets[joint.child] = offset
    contributors = []
    tool_frames = tool.link_transforms()
    tool_mount = tool.pose @ np.linalg.inv(tool_frames[tool.current_link or tool.root_link])

    def radial_bound(points, name, is_tool):
        if is_tool:
            return budgets['link6'] + np.linalg.norm(points, axis=1).max()
        if name in budgets:
            return budgets[name] + np.linalg.norm(points, axis=1).max()
        tf = world[ARM][name]
        return np.linalg.norm(points @ tf[:3, :3].T + tf[:3, 3] - center, axis=1).max()

    for ident, is_tool in ((ARM, False), (TOOL, True)):
        for link in parsed[ident].findall('link'):
            name = link.get('name')
            maximum = 0.
            for parent in list(link.findall('visual')) + list(link.findall('collision')):
                tf = origin_matrix(parent.find('origin'))
                if is_tool:
                    tf = tool_mount @ tool_frames[name] @ tf
                for tag in ('mesh', 'convex_hull', 'convex'):
                    for geometry in parent.findall('geometry/' + tag):
                        mesh = trimesh.load_mesh(urdfs[ident].parent / geometry.get('filename'), process=False)
                        verts = np.asarray(mesh.vertices) * vector(geometry.get('scale', '1 1 1'), 3)
                        verts = verts @ tf[:3, :3].T + tf[:3, 3]
                        maximum = max(maximum, float(radial_bound(verts, name, is_tool)))
            if maximum:
                contributors.append({'kind': 'source_visual_and_collision', 'component_id': ident,
                                     'link': name, 'radius_upper_m': maximum})

    sphere_path = project / 'assets/robots/Fanuc_200id_7L_optical_sphere/robot_spheres.urdf'
    for link in ET.parse(sphere_path).getroot().findall('link'):
        name = link.get('name')
        maximum = 0.
        for collision in link.findall('collision'):
            tf = origin_matrix(collision.find('origin'))
            for sphere in collision.findall('geometry/sphere'):
                p = tf[:3, :3] @ vector(sphere.get('xyz'), 3) + tf[:3, 3]
                maximum = max(maximum, float(radial_bound(p[None, :], name, name == 'optical_module'))
                              + float(sphere.get('radius')))
        if maximum:
            contributors.append({'kind': 'supplied_spheres', 'link': name, 'radius_upper_m': maximum})
    geometry_radius = max(row['radius_upper_m'] for row in contributors)
    radius = math.ceil((geometry_radius + args.environment_margin_m) / .01) * .01
    print('Selection sphere:', center.tolist(), radius, 'm', flush=True)

    dynamic = []
    for ident in (ARM, TOOL):
        comp = scene.components[ident]
        source_urdf = urdfs[ident]
        prefix = Path('dynamic') / ('comp_' + ident)
        urdf_copy = copy_checked(source_urdf, prefix / source_urdf.name)
        for tag in ('mesh', 'convex_hull', 'convex'):
            for geometry in parsed[ident].iter(tag):
                relative = Path(geometry.get('filename'))
                original = (source_urdf.parent / relative).resolve()
                if relative.is_absolute() or not original.is_relative_to(source_urdf.parent):
                    raise ValueError('Unexpected dynamic URDF asset path')
                copy_checked(original, prefix / relative)
        dynamic.append({'component_id': ident, 'name': comp.name, 'category': comp.category,
                        'urdf': urdf_copy, 'parent_component_id': comp.parent_id,
                        'parent_link': comp.parent_link, 'current_link': comp.current_link,
                        'mount_transform': comp.pose.tolist(),
                        'world_root_home': world[ident][comp.root_link].tolist(),
                        'home_positions_as_loaded_from_source': comp.home,
                        'joints': [{'name': j.name, 'lower_rad': j.lower, 'upper_rad': j.upper}
                                   for j in comp.movable_joints]})

    static_collision = []
    component_stats = {key: {'id': key, 'name': c.name, 'category': c.category,
        'source_visual_groups': 0, 'retained_visual_groups': 0, 'source_visual_triangles': 0,
        'retained_visual_triangles': 0, 'source_convex_pieces': 0, 'retained_convex_pieces': 0,
        'source_preparation_statuses_retained': Counter()}
        for key, c in scene.components.items() if key not in (ARM, TOOL)}
    for ident, stats in component_stats.items():
        component = scene.components[ident]
        for link in parsed[ident].findall('link'):
            name = link.get('name')
            for collision_index, collision in enumerate(link.findall('collision')):
                tf_collision = world[ident][name] @ origin_matrix(collision.find('origin'))
                primitives = list(collision.findall('geometry/*'))
                if any(p.tag not in {'mesh', 'convex_hull', 'convex'} for p in primitives):
                    raise ValueError('Unaccounted source primitive in ' + ident)
                for primitive_index, geometry in enumerate(collision.findall('geometry/convex')):
                    stats['source_convex_pieces'] += 1
                    original = (urdfs[ident].parent / geometry.get('filename')).resolve()
                    mesh = trimesh.load_mesh(original, process=False)
                    scale = vector(geometry.get('scale', '1 1 1'), 3)
                    if np.any(scale <= 0):
                        raise ValueError('Expected positive geometry scale')
                    tf = tf_collision @ pose_matrix(geometry.get('xyz', '0 0 0'), geometry.get('rpy', '0 0 0'))
                    bounds = transformed_bounds(np.asarray(mesh.bounds) * scale, tf)
                    if not intersects(bounds, center, radius):
                        continue
                    target = Path('static/collision_meshes') / ident / original.name
                    asset = copy_checked(original, target)
                    stats['retained_convex_pieces'] += 1
                    static_collision.append({'component_id': ident, 'component_name': component.name,
                        'link': name, 'collision_index': collision_index, 'primitive_index': primitive_index,
                        'mesh': asset, 'scale': scale.tolist(), 'world_from_geometry': tf.tolist(),
                        'world_aabb_m': bounds.tolist(), 'source_sha256': sha(original)})
        print('Convex selection:', component.name, stats['retained_convex_pieces'], '/', stats['source_convex_pieces'], flush=True)

    reference_path = source / 'reports/method_02_scene_0_5mm/manifest.json'
    reference = json.loads(reference_path.read_text())
    partition_path = Path(reference['partition_reference']['path'])
    if sha(partition_path) != reference['partition_reference']['sha256']:
        raise ValueError('Partition identity changed')
    if sha(config_path) != reference['config_sha256']:
        raise ValueError('Scene configuration differs from saved results')
    partition = json.loads(partition_path.read_text())
    lookup = {(instance['component_id'], instance['link']): item for item in reference['meshes']
              for instance in item['input']['instances']}
    selected_visuals = []
    source_group_records = {}
    all_selected_group_ids = set()
    for ident, stats in component_stats.items():
        comp = scene.components[ident]
        for visual_index, visual in enumerate(comp.visuals):
            item = lookup[(ident, visual.link)]
            if list(visual.scale) != item['input']['scale']:
                raise ValueError('Source scale differs from partition')
            if sha(visual.filename) != item['input']['sha256']:
                raise ValueError('Visual source differs from partition')
            tf = world[ident][visual.link] @ visual.origin
            chosen = []
            for group in item['groups']:
                stats['source_visual_groups'] += 1
                stats['source_visual_triangles'] += group['triangles']
                if intersects(transformed_bounds(group['bounds_m'], tf), center, radius):
                    chosen.append(group)
                    stats['retained_visual_groups'] += 1
                    stats['retained_visual_triangles'] += group['triangles']
                    stats['source_preparation_statuses_retained'][group['preparation_status']] += 1
                    all_selected_group_ids.add(group['id'])
                    source_group_records[group['id']] = {k: group[k] for k in
                        ('id', 'mesh_id', 'shell_ids', 'triangles', 'bounds_m', 'preparation_status')}
            if not chosen:
                continue
            label_file = Path(partition['output']) / 'prepared' / item['input']['id'] / 'face_shell_labels.npz'
            with np.load(label_file, allow_pickle=False) as saved:
                labels = saved['labels']
            mesh = trimesh.load_mesh(visual.filename, process=True)
            mesh.apply_scale(visual.scale)
            if len(mesh.faces) != item['triangles'] or len(labels) != len(mesh.faces):
                raise ValueError('Source face count differs from partition')
            counts = np.bincount(labels, minlength=item['connected_shell_count'])
            if not np.array_equal(counts, [shell['triangles'] for shell in item['shells']]):
                raise ValueError('Source shell labels differ from partition')
            selected_shells = [shell for group in chosen for shell in group['shell_ids']]
            if len(set(selected_shells)) != len(selected_shells):
                raise ValueError('Source groups share shells')
            indices = np.flatnonzero(np.isin(labels, selected_shells))
            if len(indices) != sum(group['triangles'] for group in chosen):
                raise ValueError('Selection triangle count mismatch')
            part = mesh.submesh([indices], append=True, repair=False)
            prefix = Path('static/visual_meshes') / f'{ident}_{visual.link}_{visual_index}'
            path = staging / prefix.with_suffix('.ply')
            path.parent.mkdir(parents=True, exist_ok=True)
            write_ply(path, part)
            mapping = staging / prefix.with_suffix('.source_faces.npz')
            np.savez_compressed(mapping, original_face_indices=indices, original_shell_labels=labels[indices])
            saved = trimesh.load_mesh(path, process=False, maintain_order=True)
            if not np.array_equal(saved.faces, part.faces) or not np.array_equal(saved.vertices, part.vertices):
                raise ValueError('PLY export changed geometry')
            selected_visuals.append({'component_id': ident, 'component_name': comp.name, 'link': visual.link,
                'visual_index': visual_index, 'mesh': str(prefix.with_suffix('.ply')),
                'mesh_sha256': sha(path), 'source_face_map': str(prefix.with_suffix('.source_faces.npz')),
                'source_face_map_sha256': sha(mapping), 'source_mesh': str(visual.filename),
                'source_mesh_sha256': item['input']['sha256'], 'source_partition_labels_sha256': sha(label_file),
                'source_scale_baked_into_vertices': visual.scale.tolist(), 'world_from_geometry': tf.tolist(),
                'vertices': len(part.vertices), 'triangles': len(part.faces),
                'retained_group_ids': [group['id'] for group in chosen]})
            print('Visual selection:', comp.name, visual.link, len(chosen), '/', len(item['groups']),
                  len(part.faces), 'triangles', flush=True)

    for row in component_stats.values():
        row['source_preparation_statuses_retained'] = dict(row['source_preparation_statuses_retained'])
        row['retained'] = bool(row['retained_visual_groups'] or row['retained_convex_pieces'])
    selection = {
        'schema_version': 1, 'scene_id': 'fanuc_01_local', 'source_machine_id': str(config['id']),
        'source_machine_name': 'dongfeng01', 'unit': 'm', 'active_robot_id': ARM,
        'fixed_other_robot_id': FIXED_ARM, 'source_project': str(source),
        'source_config': str(config_path), 'source_config_sha256': sha(config_path),
        'source_partition': str(partition_path), 'source_partition_sha256': sha(partition_path),
        'extractor_sha256': sha(__file__),
        'supplied_sphere_urdf': str(sphere_path.relative_to(project)), 'supplied_sphere_urdf_sha256': sha(sphere_path),
        'extraction_runtime': {'python': sys.version.split()[0], 'numpy': np.__version__, 'trimesh': trimesh.__version__},
        'selection': {'center_world_m': center.tolist(), 'geometry_radius_upper_m': geometry_radius,
            'environment_margin_m': args.environment_margin_m, 'radius_rounding_m': .01,
            'radius_m': radius, 'aabb_world_m': [(center - radius).tolist(), (center + radius).tolist()],
            'method': 'Keep complete source visual groups and original convex pieces whose world AABB intersects the selection sphere.',
            'kinematic_bound': 'Sum of intervening joint-origin translation norms plus farthest local geometry norm; rotation preserves norm. Limits are not used to tighten the bound.',
            'translation_budgets_m': budgets, 'radius_contributors': contributors},
        'dynamic_components': dynamic, 'static_collision_pieces': static_collision,
        'static_visuals': selected_visuals, 'static_components': list(component_stats.values()),
        'frozen_positions_as_loaded_from_source': {c.id: c.home for c in scene.components.values() if c.id not in (ARM, TOOL)},
        'scope': {'active_robot': 'All joint states within supplied limits; the radial bound also permits arbitrary joint rotations.',
            'passive_scene': 'Source configured HOME positions; both rotary stages remain at 0 rad. Stage-angle changes require a new selection.',
            'boundary': 'Complete intersecting source groups are retained, including attached cavity shells. Faces are not clipped, capped, welded or repaired.',
            'invalid_geometry': 'Open/winding/nonpositive/undefined groups remain visible with their original status; no new solid validity is asserted.',
            'distance_query': 'Queries against this retained local scene. Unbounded global nearest distance to discarded geometry is not preserved.',
            'results': 'Only source geometry is exported here. Saved method results are indexed by original group ID; no decomposition or benchmark is rerun.'},
        'summary': {'static_components_retained': sum(row['retained'] for row in component_stats.values()),
            'static_components_excluded': sum(not row['retained'] for row in component_stats.values()),
            'static_visual_groups_retained': sum(row['retained_visual_groups'] for row in component_stats.values()),
            'static_visual_triangles_retained': sum(row['retained_visual_triangles'] for row in component_stats.values()),
            'static_convex_pieces_retained': len(static_collision), 'dynamic_components_retained': 2},
        'copied_original_files': copied,
    }
    save(staging / 'scene.json', selection)
    save(staging / 'source_group_index.json', {'source_project': str(source),
        'selected_unique_group_ids': sorted(all_selected_group_ids), 'groups': source_group_records,
        'existing_result_roots': {
            'spheres_original': 'artifacts/method_01/scene_timeout_retry_20261017',
            'spheres_adaptive': 'artifacts/method_01/adaptive_empty_20261021',
            'coacd': 'artifacts/method_02/scene_timeout_retry_20261017',
            'tsdf': 'artifacts/method_03/scene_isosurface_memory_recheck_20261019',
            'lse_merged': 'reports/method_04_scene_merged_2_5mm_20261020'},
        'binding': 'Use saved source group IDs and retained instance transforms; keep each result status and actual parameters.'})
    table = '\n'.join(f"| {r['name']} | {r['retained_visual_groups']}/{r['source_visual_groups']} | {r['retained_convex_pieces']}/{r['source_convex_pieces']} | {'保留' if r['retained'] else '排除'} |"
                      for r in component_stats.values())
    (staging / 'README.md').write_text(f'''# FANUC 01 local scene

从 `geometry-simplification-comparison` 的 `dongfeng01` 工台提取。01号机械臂与其光学模块作为运动侧完整保留，02号机械臂固定在源配置 HOME 后参与空间筛选。

筛选球中心为世界坐标 `{center.tolist()}` m，机械臂与工具的保守半径上界为 `{geometry_radius:.9f}` m；计入 `{args.environment_margin_m * 1000:g}` mm 环境距离并向上取整到厘米，筛选半径为 **{radius:g} m**。世界坐标包围盒为 `{(center - radius).tolist()}` 至 `{(center + radius).tolist()}` m。

该外包球使用各关节平移长度与几何半径上界相加，不依赖姿态抽样，也未利用关节限位收紧；它不是精确可达集合。范围估算同时包含原始 visual、原生碰撞凸块及提供的球模型。

| 静态组件 | 保留visual组/原组数 | 保留凸块/原凸块数 | 结果 |
| --- | ---: | ---: | --- |
{table}

静态 visual 共保留 **{selection['summary']['static_visual_groups_retained']} 组、{selection['summary']['static_visual_triangles_retained']:,} 个三角形**；原生静态碰撞凸块保留 **{len(static_collision)} 块**。运动侧原始 URDF、visual、凸块及全部资源引用原样保存于 `dynamic/`。

`scene.json` 记录几何文件、原始组件ID、连杆、局部到世界变换、冻结关节值及校验和。静态 PLY 已烘焙源 mesh scale，读取时不要再乘一次 scale。`source_group_index.json` 对接旧项目的已保存结果，未复制其大体积计算产物。

相交的连通组和凸块均完整保留，所以几何可能伸出筛选球。开口、绕向异常或实体参考未定义的组也原样保留；没有切面、封口或修复。本次只导出局部场景资产，未执行距离查询性能测试。

02号机械臂及载台均按源配置的 HOME/零角度筛选。若改变被固定机械臂、载台或工件状态，需要重新提取。此场景定义的是局部距离查询对象；不声称保留被移除远处物体所决定的全工台无限距离查询结果。
''')
    hashes = {p.relative_to(staging).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
              for p in sorted(staging.rglob('*')) if p.is_file()}
    save(staging / 'checksums.json', {'files': hashes, 'scope': 'Every emitted asset except this checksum manifest itself.'})
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(destination)
    print(json.dumps({'output': str(destination), **selection['summary'], 'files': len(hashes) + 1,
                      'bytes': sum(r['bytes'] for r in hashes.values())}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
