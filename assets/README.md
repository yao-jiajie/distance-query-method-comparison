# Robot assets

Original archive: `archives/Fanuc_200id_7L_optical_sphere.zip`.
Extracted model: `robots/Fanuc_200id_7L_optical_sphere/`.
Source files and relative mesh references are preserved byte for byte.

The supplied URDF declares six revolute joints, two fixed joints and nine links, including the `world` frame. Eight links contain geometry. The archive contains 44 STL meshes and one URDF. All declared mesh, convex-hull and convex-piece file references resolve locally.

| Link | Spheres |
| --- | ---: |
| base_link | 27 |
| link1 | 57 |
| link2 | 303 |
| link3 | 23 |
| link4 | 272 |
| link5 | 18 |
| link6 | 20 |
| optical_module | 344 |
| **Total** | **1064** |

## Sphere format

This file uses a URDF extension: multiple `<sphere xyz="x y z" radius="r"/>` elements appear together inside `collision/geometry`, alongside mesh and convex representations. Read every sphere element. A loader that accepts only one geometry primitive may omit data.

Coordinates and radii use metres; revolute joint angles use radians. Radii range from 0.005 m to approximately 0.105157 m. Transform each sphere centre through its enclosing collision origin and the link's forward kinematics before a world-space distance query. The collision origin can include rotation, notably on `link6`.

The manifest records sphere counts, joint connectivity, collision origins, the original archive hash and the hash of each extracted source file. The import check verifies ZIP integrity, XML parsing, finite sphere centres, positive radii and local mesh references. It does not measure the approximation error between the supplied sphere set and the meshes.

## Joint-state dataset

The original archive is `dongfeng2_collision_all_points.zip`. Its eight CSV files and two source metadata files are preserved under [joint_states/dongfeng2_collision_all_points/](joint_states/dongfeng2_collision_all_points/). See the [dataset description](joint_states/README.md) and [verified inventory](joint_states/dongfeng2_collision_all_points.manifest.json). The active arm contributes 963,979 discrete states; these files do not define a timed continuous trajectory.

原始ZIP未随Git分发；已提取输入及校验清单保留。详见[仓库数据说明](../docs/repository_data.md)。
