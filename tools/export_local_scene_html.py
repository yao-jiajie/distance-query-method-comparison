"""Export the selected local scene as a self-contained Viser HTML document."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import viser
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origin(node):
    transform = np.eye(4)
    if node is not None:
        xyz = np.array(node.get('xyz', '0 0 0').split(), dtype=float)
        rpy = np.array(node.get('rpy', '0 0 0').split(), dtype=float)
        transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
        transform[:3, 3] = xyz
    return transform


def kinematics(model, positions):
    links = {link.get('name') for link in model.findall('link')}
    pending = list(model.findall('joint'))
    roots = links - {joint.find('child').get('link') for joint in pending}
    if len(roots) != 1:
        raise ValueError('Expected one URDF root')
    transforms = {roots.pop(): np.eye(4)}
    while pending:
        ready = [joint for joint in pending if joint.find('parent').get('link') in transforms]
        if not ready:
            raise ValueError('Disconnected joint tree')
        for joint in ready:
            transform = origin(joint.find('origin'))
            kind = joint.get('type')
            if kind != 'fixed':
                axis_node = joint.find('axis')
                axis_text = axis_node.get('xyz', '1 0 0') if axis_node is not None else '1 0 0'
                axis = np.array(axis_text.split(), dtype=float)
                axis /= np.linalg.norm(axis)
                motion = np.eye(4)
                value = positions[joint.get('name')]
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * value
                else:
                    raise ValueError('Unsupported joint type')
                transform = transform @ motion
            transforms[joint.find('child').get('link')] = transforms[joint.find('parent').get('link')] @ transform
            pending.remove(joint)
    return transforms


def world_vertices(mesh, transform, scale=(1., 1., 1.)):
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale
    return vertices @ transform[:3, :3].T + transform[:3, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--scene', default='assets/scenes/fanuc_01_local')
    parser.add_argument('--output', default='visualizations/fanuc_01_local.html')
    args = parser.parse_args()
    project = args.project_root.resolve()
    directory = project / args.scene
    metadata = json.loads((directory / 'scene.json').read_text())
    config_path = project / 'config/scene.json'
    config = json.loads(config_path.read_text())
    if (config_path.parent / config['scene_manifest']).resolve() != (directory / 'scene.json').resolve():
        raise ValueError('Scene does not match the confirmed configuration')
    if sha(directory / 'scene.json') != config['scene_manifest_sha256']:
        raise ValueError('Confirmed scene manifest changed')
    environment = config['fixed_environment']
    if environment['representation'] != 'source_convex_union' or environment['pieces_collection'] != 'static_collision_pieces':
        raise ValueError('Unsupported fixed environment representation')
    if environment['piece_count'] != len(metadata['static_collision_pieces']):
        raise ValueError('Fixed environment piece count changed')
    if set(environment['component_ids']) != {row['component_id'] for row in metadata['static_collision_pieces']}:
        raise ValueError('Fixed environment components changed')
    if config['moving_components']['robot_id'] != metadata['active_robot_id'] or config['moving_components']['tool_id'] != metadata['dynamic_components'][1]['component_id']:
        raise ValueError('Moving components differ from the confirmed scene')
    checks = json.loads((directory / 'checksums.json').read_text())['files']
    for relative, row in checks.items():
        if sha(directory / relative) != row['sha256']:
            raise ValueError('Scene asset changed: ' + relative)
    colors = {
        '2100853058689830912': (245, 190, 42), '2085287965436678144': (48, 198, 212),
        '2100856782225149952': (61, 149, 211), '2085301452401545216': (178, 119, 207),
        '2091346642614620160': (231, 233, 214), '2093273409940099072': (232, 114, 139),
        '2108104619107291136': (122, 151, 171), '2088218426890784768': (147, 166, 187),
        '2108105154648608768': (174, 190, 197),
    }
    names = {row['id']: row['name'] for row in metadata['static_components']}
    names.update({row['component_id']: row['name'] for row in metadata['dynamic_components']})
    dynamic_ids = {row['component_id'] for row in metadata['dynamic_components']}

    def visual_node(ident, suffix):
        root = '/运动侧原始外形' if ident in dynamic_ids else '/原始工台外形参考'
        return root + '/' + names[ident] + '/' + suffix

    def convex_node(ident):
        root = '/运动侧碰撞凸块' if ident in dynamic_ids else '/固定环境'
        return root + '/' + names[ident]
    visual_rows = []
    convex = defaultdict(list)
    dynamic_frames = {}
    positions = metadata['dynamic_components'][0]['home_positions_as_loaded_from_source']
    for component in metadata['dynamic_components']:
        ident = component['component_id']
        path = directory / component['urdf']
        model = ET.parse(path).getroot()
        frames = kinematics(model, component['home_positions_as_loaded_from_source'])
        base = np.array(component['world_root_home'])
        dynamic_frames[ident] = {key: base @ value for key, value in frames.items()}
        for link in model.findall('link'):
            link_name = link.get('name')
            for index, visual in enumerate(link.findall('visual')):
                geometry = visual.find('geometry/mesh')
                mesh = trimesh.load_mesh(path.parent / geometry.get('filename'), process=False)
                transform = base @ frames[link_name] @ origin(visual.find('origin'))
                scale = np.array(geometry.get('scale', '1 1 1').split(), dtype=float)
                visual_rows.append((ident, link_name + '_' + str(index), world_vertices(mesh, transform, scale), np.asarray(mesh.faces)))
            for collision in link.findall('collision'):
                transform = base @ frames[link_name] @ origin(collision.find('origin'))
                for geometry in collision.findall('geometry/convex'):
                    mesh = trimesh.load_mesh(path.parent / geometry.get('filename'), process=False)
                    scale = np.array(geometry.get('scale', '1 1 1').split(), dtype=float)
                    convex[ident].append((world_vertices(mesh, transform, scale), np.asarray(mesh.faces)))
    for row in metadata['static_visuals']:
        mesh = trimesh.load_mesh(directory / row['mesh'], process=False, maintain_order=True)
        visual_rows.append((row['component_id'], row['link'] + '_' + str(row['visual_index']),
            world_vertices(mesh, np.array(row['world_from_geometry'])), np.asarray(mesh.faces)))
    for row in metadata['static_collision_pieces']:
        mesh = trimesh.load_mesh(directory / row['mesh'], process=False)
        convex[row['component_id']].append((world_vertices(mesh, np.array(row['world_from_geometry']), np.array(row['scale'])), np.asarray(mesh.faces)))

    sphere_path = project / metadata['supplied_sphere_urdf']
    if sha(sphere_path) != metadata['supplied_sphere_urdf_sha256']:
        raise ValueError('Supplied sphere model changed')
    sphere_model = ET.parse(sphere_path).getroot()
    sphere_frames = kinematics(sphere_model, positions)
    base = np.array(metadata['dynamic_components'][0]['world_root_home'])
    for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6'):
        if not np.allclose(base @ sphere_frames[link], dynamic_frames[metadata['active_robot_id']][link], rtol=0, atol=1e-12):
            raise ValueError('Sphere and source robot FK differ')
    if not np.allclose(base @ sphere_frames['optical_module'], metadata['dynamic_components'][1]['world_root_home'], rtol=0, atol=1e-12):
        raise ValueError('Sphere and source optical-module mounting differ')
    sphere_batches = []
    for link in sphere_model.findall('link'):
        centers, radii = [], []
        for collision in link.findall('collision'):
            transform = base @ sphere_frames[link.get('name')] @ origin(collision.find('origin'))
            for sphere in collision.findall('geometry/sphere'):
                p = np.array(sphere.get('xyz').split(), dtype=float)
                centers.append(transform[:3, :3] @ p + transform[:3, 3])
                radii.append(float(sphere.get('radius')))
        if centers:
            sphere_batches.append((link.get('name'), np.array(centers), np.array(radii)))

    server = viser.ViserServer(host='127.0.0.1', port=0, label='FANUC 01 局部工台', verbose=False)
    try:
        server.scene.set_up_direction('+z')
        server.scene.set_environment_map(hdri=None)
        server.scene.add_light_ambient('/灯光/环境', intensity=1.25)
        server.scene.add_light_directional('/灯光/主光', position=(3., -4., 6.), intensity=2.2)
        server.scene.add_light_directional('/灯光/补光', position=(-3., 2., 3.), intensity=.7)
        server.initial_camera.position = (3.2, -3.1, 2.45)
        server.initial_camera.look_at = (.22, -.12, .56)
        server.initial_camera.up = (0., 0., 1.)
        server.initial_camera.fov = np.deg2rad(48.)
        server.scene.add_frame('/运动侧原始外形', show_axes=False)
        server.scene.add_frame('/原始工台外形参考', show_axes=False, visible=False)
        for ident, suffix, vertices, faces in visual_rows:
            enclosure = ident == '2088218426890784768'
            server.scene.add_mesh_simple(visual_node(ident, suffix),
                np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.uint32),
                color=colors.get(ident, (165, 180, 195)), opacity=.19 if enclosure else 1.,
                side='double', cast_shadow=False, receive_shadow=False)
        server.scene.add_frame('/固定环境', show_axes=False)
        server.scene.add_frame('/运动侧碰撞凸块', show_axes=False, visible=False)
        for ident, pieces in convex.items():
            verts, faces, offset = [], [], 0
            for v, f in pieces:
                verts.append(v);faces.append(f + offset);offset += len(v)
            server.scene.add_mesh_simple(convex_node(ident),
                np.concatenate(verts).astype(np.float32), np.concatenate(faces).astype(np.uint32),
                color=colors.get(ident, (165, 180, 195)), side='double',
                opacity=.19 if ident == '2088218426890784768' else 1.,
                cast_shadow=False, receive_shadow=False)
        server.scene.add_frame('/机械臂球模型', show_axes=False, visible=False)
        sphere_mesh = trimesh.creation.icosphere(subdivisions=2)
        for name, centers, radii in sphere_batches:
            server.scene.add_batched_meshes_simple('/机械臂球模型/' + name,
                np.asarray(sphere_mesh.vertices, dtype=np.float32), np.asarray(sphere_mesh.faces, dtype=np.uint32),
                np.tile([1., 0., 0., 0.], (len(centers), 1)), centers,
                batched_scales=radii, batched_colors=(48, 198, 212) if name == 'optical_module' else (245, 190, 42),
                lod='off', cast_shadow=False, receive_shadow=False)
        center = np.array(metadata['selection']['center_world_m'])
        radius = metadata['selection']['radius_m']
        rings = []
        angles = np.linspace(0., 2 * np.pi, 145)
        for fixed in range(3):
            other = [axis for axis in range(3) if axis != fixed]
            points = np.tile(center, (len(angles), 1))
            points[:, other[0]] += radius * np.cos(angles)
            points[:, other[1]] += radius * np.sin(angles)
            rings.append(np.stack([points[:-1], points[1:]], axis=1))
        server.scene.add_line_segments('/筛选范围/半径1.31m', np.concatenate(rings),
            colors=(251, 151, 57), thickness=1.8, thickness_units='screen')
        server.scene.add_frame('/筛选范围/中心', position=tuple(center), axes_length=.13, axes_radius=.003)
        server.scene.add_label('/标注/范围', '保守筛选范围 R = 1.31 m', position=tuple(center + [0., 0., radius]),
            font_screen_scale=.85, anchor='bottom-center')
        for name, text, p in [('arm', '01号机械臂 · HOME', (-.10, .02, .67)),
                              ('tool', '光学模块', (.43, .04, 1.23)),
                              ('stage', '载台01 / 工件01', (.67, -.40, .16))]:
            server.scene.add_label('/标注/' + name, text, position=p, font_screen_scale=.8)
        server.scene.add_frame('/参考坐标/世界原点', axes_length=.23, axes_radius=.004)
        server.scene.add_grid('/参考坐标/0.25m网格', width=3.5, height=3.5, cell_size=.25,
            section_size=1., cell_color=(58, 72, 89), section_color=(90, 108, 127),
            plane_opacity=0., shadow_opacity=0.)
        document = server.scene.as_html(dark_mode=True)
    finally:
        server.stop()

    info = {'scene_id': metadata['scene_id'], 'source_scene_sha256': sha(directory / 'scene.json'),
        'renderer': 'viser ' + viser.__version__, 'pose': 'Source configured HOME',
        'visual_meshes': len(visual_rows), 'visual_triangles': sum(len(row[3]) for row in visual_rows),
        'visual_nodes': [visual_node(ident, suffix) for ident, suffix, _, _ in visual_rows],
        'required_mesh_nodes': [visual_node(ident, suffix) for ident, suffix, _, _ in visual_rows] + [convex_node(ident) for ident in convex],
        'confirmed_config_sha256': sha(config_path),
        'fixed_environment_representation': environment['representation'],
        'fixed_environment_pieces': sum(len(pieces) for ident, pieces in convex.items() if ident not in dynamic_ids),
        'moving_convex_pieces': sum(len(pieces) for ident, pieces in convex.items() if ident in dynamic_ids),
        'convex_pieces': sum(len(pieces) for pieces in convex.values()),
        'robot_spheres': sum(len(row[1]) for row in sphere_batches),
        'selection_center_m': center.tolist(), 'selection_radius_m': radius,
        'geometry_simplified_for_preview': False,
        'note': 'Scene and source sphere model use matching FK and optical-module mounting. Source double precision is displayed as float32.'}
    panel = '''<aside id="local-info"><header><strong>FANUC 01 · 固定环境</strong><button id="fold-info" title="收起说明">−</button></header>
<div id="local-info-body"><p id="scene-loading">正在加载场景…</p>
<div class="stats"><span>7 类静态组件</span><span>288 个静态凸块</span></div>
<p><i class="dot robot"></i>01号机械臂　<i class="dot tool"></i>光学模块<br><i class="dot stage"></i>载台01　<i class="dot product"></i>工件01</p>
<p><i class="dot roi"></i>橙色圆环：半径 <b>1.31 m</b> 的保守外包球<br>中心 (0, 0, 0.33 m)，不是精确可达集合。</p>
<p>已选定源资源自带的 <b>288 个静态碰撞凸块</b>作为固定环境，保持世界位姿。01号机械臂与工具属于运动侧。</p>
<p>默认显示固定环境与运动侧原始外形；原始工台 mesh 保留作参考。完整凸块可能伸出圆环，外罩默认半透明。</p>
<p>左键拖动旋转 · 右键拖动平移 · 滚轮缩放</p>
<button id="show-layers">图层显隐 / 外形、凸块、球模型</button><button id="reset-view">重置视角</button>
<details><summary>场景口径</summary><p>固定环境的凸块来自原始 docker_config.zip，不代表本次调用MORA生成。原始生成算法尚未确认。02号机械臂按源配置HOME参与筛选后位于范围之外。载台固定零角度。</p><p>运动侧有278个源碰撞凸块，也可查看用户提供的1064个球。图层切换仅改变显示，不执行碰撞判定或距离测试。</p></details>
</div></aside>'''
    css = '''<style>#local-info{position:fixed;z-index:20;top:16px;left:16px;width:300px;max-width:calc(100vw - 88px);max-height:calc(100vh - 32px);overflow:auto;background:rgba(15,23,35,.91);color:#dbe4ee;border:1px solid #334155;border-radius:10px;font:13px/1.65 system-ui,sans-serif;box-shadow:0 8px 30px #0005;backdrop-filter:blur(10px)}#local-info header{display:flex;align-items:center;justify-content:space-between;padding:12px 14px;font-size:15px;color:white}#local-info-body{padding:0 14px 14px}#local-info p{margin:9px 0}#local-info button{color:#e2e8f0;background:#26364c;border:1px solid #455770;padding:6px 9px;border-radius:5px;cursor:pointer;margin:3px 4px 3px 0;font:inherit}#local-info header button{padding:0 8px;font-size:18px}#local-info .stats{display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:#9eb3cc}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}.robot{background:#f5be2a}.tool{background:#30c6d4}.stage{background:#3d95d3}.product{background:#b277cf}.roi{background:#fb9739}#scene-loading{color:#93c5fd}#local-info details{font-size:12px;color:#aebdd0;margin-top:9px}#local-info summary{cursor:pointer}</style>'''
    script = '''<script>window.__LOCAL_SCENE_INFO__=__METADATA_JSON__;window.__LOCAL_SCENE_READY__=false;document.getElementById('fold-info').onclick=function(){const body=document.getElementById('local-info-body');body.hidden=!body.hidden;this.textContent=body.hidden?'+':'−'};document.getElementById('show-layers').onclick=function(){document.querySelector('[aria-label="Show scene tree"]')?.click()};document.getElementById('reset-view').onclick=function(){window.__viserMutable?.resetCameraPose?.(true)};const ready=setInterval(()=>{const refs=window.__viserMutable?.nodeRefFromName||{};const loaded=window.__LOCAL_SCENE_INFO__.required_mesh_nodes.every(k=>{let found=false;refs[k]?.traverse?.(obj=>{if(obj.isMesh&&obj.geometry?.attributes?.position?.count)found=true});return found});if(loaded){window.__LOCAL_SCENE_READY__=true;document.getElementById('scene-loading').textContent='场景已加载 · 当前为源配置 HOME';clearInterval(ready)}},250);</script>'''.replace('__METADATA_JSON__', json.dumps(info, ensure_ascii=False))
    document = re.sub(r'<title>.*?</title>', '<title>FANUC 01 局部工台确认</title>', document, count=1)
    diagnostics = '<script>window.__LOCAL_SCENE_ERRORS__=[];addEventListener("error",e=>window.__LOCAL_SCENE_ERRORS__.push(e.message||String(e.error)));addEventListener("unhandledrejection",e=>window.__LOCAL_SCENE_ERRORS__.push(String(e.reason)));</script>'
    document = document.replace('<head>', '<head>' + diagnostics, 1)
    document = document.replace('</head>', css + '</head>', 1)
    document = document.replace('</body>', panel + script + '</body>', 1)
    output = project / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.html.tmp')
    temporary.write_text(document)
    temporary.replace(output)
    info.update(html_bytes=output.stat().st_size, html_sha256=sha(output))
    output.with_suffix('.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(output), **info}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
