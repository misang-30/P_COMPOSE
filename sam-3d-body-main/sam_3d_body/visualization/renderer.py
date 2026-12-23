# Copyright (c) Meta Platforms, Inc. and affiliates.
# ruff: noqa
# 운영체제 환경 변수와 렌더링에 필요한 외부 라이브러리를 불러온다.
import os
# 화면이 없는(headless) 환경에서도 OpenGL 렌더링이 가능하도록 EGL 백엔드를 사용한다.
if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "egl"
from typing import List, Optional
import cv2
import numpy as np
import pyrender
import torch
import trimesh
# -----------------------------------------------------------------------------
# 조명과 3D 변환 행렬을 만들기 위한 유틸리티 함수들
# -----------------------------------------------------------------------------
# 원점을 둘러싸는 여러 개의 조명 위치/자세(pose)를 생성한다.
def get_light_poses(n_lights=5, elevation=np.pi / 3, dist=12):
    # get lights in a circle around origin at elevation
    # 모든 조명의 고도각(theta)을 동일하게 설정한다.
    thetas = elevation * np.ones(n_lights)
    # 조명들을 원 주위에 균등한 방위각(phi)으로 배치한다.
    phis = 2 * np.pi * np.arange(n_lights) / n_lights
    poses = []
    # 조명을 원점으로부터 dist만큼 떨어뜨리기 위한 평행이동 행렬이다.
    trans = make_translation(torch.tensor([0, 0, dist]))
    # 각 조명의 회전과 평행이동을 결합해 최종 4x4 pose를 만든다.
    for phi, theta in zip(phis, thetas):
        rot = make_rotation(rx=-theta, ry=phi, order="xyz")
        poses.append((rot @ trans).numpy())
    return poses
# 3차원 평행이동 벡터 t를 homogeneous 4x4 변환 행렬로 변환한다.
def make_translation(t):
    return make_4x4_pose(torch.eye(3), t)
# x/y/z축 회전을 만들고, 지정된 회전 순서(order)에 따라 하나의 회전 행렬로 합친다.
def make_rotation(rx=0, ry=0, rz=0, order="xyz"):
    # 각 축에 대한 개별 회전 행렬을 생성한다.
    Rx = rotx(rx)
    Ry = roty(ry)
    Rz = rotz(rz)
    # 회전 순서에 따라 행렬 곱의 순서를 달리한다.
    if order == "xyz":
        R = Rz @ Ry @ Rx
    elif order == "xzy":
        R = Ry @ Rz @ Rx
    elif order == "yxz":
        R = Rz @ Rx @ Ry
    elif order == "yzx":
        R = Rx @ Rz @ Ry
    elif order == "zyx":
        R = Rx @ Ry @ Rz
    elif order == "zxy":
        R = Ry @ Rx @ Rz
    # 3x3 회전 행렬을 평행이동이 없는 4x4 pose 행렬로 확장한다.
    return make_4x4_pose(R, torch.zeros(3))
# 회전 R과 평행이동 t를 결합하여 homogeneous transformation matrix를 만든다.
def make_4x4_pose(R, t):
    """
    :param R (*, 3, 3)
    :param t (*, 3)
    return (*, 4, 4)
    """
    # 배치 차원이 있을 경우에도 동일하게 처리할 수 있도록 앞쪽 차원을 보존한다.
    dims = R.shape[:-2]
    # [R | t] 형태의 3x4 행렬을 만든다.
    pose_3x4 = torch.cat([R, t.view(*dims, 3, 1)], dim=-1)
    # homogeneous 좌표계의 마지막 행 [0, 0, 0, 1]을 만든다.
    bottom = (
        torch.tensor([0, 0, 0, 1], device=R.device)
        .reshape(*(1,) * len(dims), 1, 4)
        .expand(*dims, 1, 4)
    )
    # 3x4 행렬과 마지막 행을 이어 붙여 최종 4x4 pose를 반환한다.
    return torch.cat([pose_3x4, bottom], dim=-2)
# x축 기준 회전 행렬을 생성한다.
def rotx(theta):
    return torch.tensor(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ],
        dtype=torch.float32,
    )
# y축 기준 회전 행렬을 생성한다.
def roty(theta):
    return torch.tensor(
        [
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)],
        ],
        dtype=torch.float32,
    )
# z축 기준 회전 행렬을 생성한다.
def rotz(theta):
    return torch.tensor(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ],
        dtype=torch.float32,
    )
# 물체를 여러 방향에서 비추는 Raymond lighting용 방향성 조명 3개를 만든다.
def create_raymond_lights() -> List[pyrender.Node]:
    """
    Return raymond light nodes for the scene.
    """
    # 세 조명의 고도각과 방위각을 정의한다.
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])
    nodes = []
    # 구면좌표 형태의 각도를 3차원 방향 벡터로 변환한다.
    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)
        # 조명이 바라보는 z축 방향을 단위 벡터로 정규화한다.
        z = np.array([xp, yp, zp])
        z = z / np.linalg.norm(z)
        # z축에 수직인 x축을 만들고, 특이한 경우 기본 x축을 사용한다.
        x = np.array([-z[1], z[0], 0.0])
        if np.linalg.norm(x) == 0:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        # x와 z에 수직인 y축을 외적으로 계산한다.
        y = np.cross(z, x)
        # 계산한 x/y/z축을 이용해 조명의 4x4 자세 행렬을 구성한다.
        matrix = np.eye(4)
        matrix[:3, :3] = np.c_[x, y, z]
        # 방향성 조명을 pyrender Node로 만들어 목록에 추가한다.
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
                matrix=matrix,
            )
        )
    return nodes
# -----------------------------------------------------------------------------
# 3D mesh를 이미지 또는 RGBA 결과로 렌더링하는 핵심 클래스
# -----------------------------------------------------------------------------
class Renderer:
    def __init__(self, focal_length, faces=None):
        """
        Wrapper around the pyrender renderer to render meshes.
        Args:
            cfg (CfgNode): Model config file.
            faces (np.array): Array of shape (F, 3) containing the mesh faces.
        """
        # 카메라 초점거리와 mesh face 정보를 Renderer 객체에 저장한다.
        self.focal_length = focal_length
        self.faces = faces
    # Renderer 객체를 함수처럼 호출했을 때 실행되는 메인 렌더링 함수이다.
    # 입력 이미지 위에 3D mesh를 투영하고, 필요하면 side/top view도 적용한다.
    def __call__(
        self,
        vertices: np.array,
        cam_t: np.array,
        image: np.ndarray,
        full_frame: bool = False,
        imgname: Optional[str] = None,
        side_view=False,
        top_view=False,
        rot_angle=90,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        tri_color_lights=False,
        return_rgba=False,
        camera_center=None,
    ) -> np.array:
        """
        Render meshes on input image
        Args:
            vertices (np.array): Array of shape (V, 3) containing the mesh vertices.
            cam_t (np.array): Array of shape (3,) with the camera translation.
            image (np.array): Array of (H, W, 3) containing the cropped image (unnormalized values).
            full_frame (bool): If True, then render on the full image.
            imgname (Optional[str]): Contains the original image filenamee. Used only if full_frame == True.
        """
        # full_frame 모드이면 전달받은 파일 경로에서 원본 전체 이미지를 다시 읽는다.
        if full_frame:
            image = cv2.imread(imgname).astype(np.float32)
        # OpenCV의 0~255 픽셀 값을 렌더링 합성에 사용할 0~1 범위로 정규화한다.
        image = image / 255.0
        h, w = image.shape[:2]
        # 입력 이미지의 크기와 동일한 off-screen 렌더링 버퍼를 만든다.
        renderer = pyrender.OffscreenRenderer(
            viewport_height=h,
            viewport_width=w,
        )
        # 입력 카메라 이동 벡터를 복사하고 x축 부호를 렌더러 좌표계에 맞춘다.
        camera_translation = cam_t.copy()
        camera_translation[0] *= -1.0
        # mesh의 표면 색상과 반사 특성을 정의하는 PBR 재질을 만든다.
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode="OPAQUE",
            baseColorFactor=(
                mesh_base_color[2],
                mesh_base_color[1],
                mesh_base_color[0],
                1.0,
            ),  # Swap RGB to BGR for pyrender
        )
        # 정점(vertices)과 삼각형 연결정보(faces)를 이용해 trimesh mesh를 생성한다.
        mesh = trimesh.Trimesh(vertices.copy(), self.faces.copy())
        # side_view이면 y축을 기준으로 mesh를 회전한다.
        if side_view:
            rot = trimesh.transformations.rotation_matrix(
                np.radians(rot_angle), [0, 1, 0]
            )
            mesh.apply_transform(rot)
        # top_view이면 x축을 기준으로 mesh를 회전한다.
        elif top_view:
            rot = trimesh.transformations.rotation_matrix(
                np.radians(rot_angle), [1, 0, 0]
            )
            mesh.apply_transform(rot)
        # trimesh와 pyrender 사이의 좌표계 방향 차이를 맞추기 위해 x축으로 180도 회전한다.
        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)
        # trimesh 객체를 pyrender가 렌더링할 수 있는 Mesh 객체로 변환한다.
        mesh = pyrender.Mesh.from_trimesh(mesh, material=material)
        # 배경색과 약한 ambient light를 가진 렌더링 장면(scene)을 생성한다.
        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3)
        )
        scene.add(mesh, "mesh")
        # 카메라의 4x4 pose를 만들고 앞에서 계산한 translation을 적용한다.
        camera_pose = np.eye(4)
        camera_pose[:3, 3] = camera_translation
        # 광학 중심이 별도로 주어지지 않으면 이미지 중앙을 principal point로 사용한다.
        if camera_center is None:
            camera_center = [image.shape[1] / 2.0, image.shape[0] / 2.0]
        # 초점거리(fx, fy)와 주점(cx, cy)을 이용해 pinhole 카메라를 생성한다.
        camera = pyrender.IntrinsicsCamera(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )
        scene.add(camera, pose=camera_pose)
        # mesh를 균일하게 비추기 위한 Raymond directional lights를 만든다.
        light_nodes = create_raymond_lights()
        # 옵션이 켜진 경우 세 방향 조명에 서로 다른 RGB 계열 색을 부여한다.
        if tri_color_lights:
            colors = [
                np.array([1, 0.2, 0.3]),
                np.array([0.2, 1, 0.2]),
                np.array([0.2, 0.2, 1]),
            ]
            for ln, color in zip(light_nodes, colors):
                ln.light.color = color
                ln.light.intensity = 2.0
        # 생성한 조명 노드들을 scene에 추가한다.
        for node in light_nodes:
            scene.add_node(node)
        # scene을 RGBA 형식으로 실제 렌더링한다. depth 결과는 여기서는 사용하지 않는다.
        color, _rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        # 렌더링된 8-bit 색상값을 0~1 float 범위로 변환한다.
        color = color.astype(np.float32) / 255.0
        # GPU/OpenGL 렌더링 리소스를 명시적으로 해제한다.
        renderer.delete()
        # RGBA 자체가 필요한 경우 원본 이미지와 합성하지 않고 바로 반환한다.
        if return_rgba:
            return color
        # alpha 채널을 mesh가 존재하는 영역의 마스크로 사용한다.
        valid_mask = (color[:, :, -1])[:, :, np.newaxis]
        # alpha blending으로 mesh 영역은 렌더 결과를, 나머지는 원본 이미지를 유지한다.
        output_img = color[:, :, :3] * valid_mask + (1 - valid_mask) * image
        output_img = output_img.astype(np.float32)
        return output_img
    # 정점 좌표를 camera translation과 결합해 렌더링용 trimesh 객체로 변환한다.
    def vertices_to_trimesh(
        self,
        vertices,
        camera_translation,
        mesh_base_color=(1.0, 1.0, 0.9),
        rot_axis=[1, 0, 0],
        rot_angle=0,
    ):
        # material = pyrender.MetallicRoughnessMaterial(
        #     metallicFactor=0.0,
        #     alphaMode='OPAQUE',
        #     baseColorFactor=(*mesh_base_color, 1.0))
        # 모든 정점에 동일한 RGBA 색상을 부여한다.
        vertex_colors = np.array([(*mesh_base_color, 1.0)] * vertices.shape[0])
        # 정점에 카메라 이동값을 더한 뒤 face 정보와 함께 trimesh를 만든다.
        mesh = trimesh.Trimesh(
            vertices.copy() + camera_translation,
            self.faces.copy(),
            vertex_colors=vertex_colors,
        )
        # mesh = trimesh.Trimesh(vertices.copy(), self.faces.copy())
        # 요청된 축과 각도만큼 mesh를 추가 회전한다.
        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), rot_axis)
        mesh.apply_transform(rot)
        # 렌더러 좌표계에 맞추기 위해 마지막으로 x축 180도 회전을 적용한다.
        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)
        return mesh
    # 단일 사람/단일 mesh를 투명 배경 RGBA 이미지로 렌더링한다.
    def render_rgba(
        self,
        vertices: np.array,
        cam_t=None,
        rot=None,
        rot_axis=[1, 0, 0],
        rot_angle=0,
        camera_z=3,
        # camera_translation: np.array,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        render_res=[256, 256],
    ):
        # 지정한 출력 해상도로 off-screen renderer를 생성한다.
        renderer = pyrender.OffscreenRenderer(
            viewport_width=render_res[0], viewport_height=render_res[1], point_size=1.0
        )
        # material = pyrender.MetallicRoughnessMaterial(
        #     metallicFactor=0.0,
        #     alphaMode='OPAQUE',
        #     baseColorFactor=(*mesh_base_color, 1.0))
        # cam_t가 있으면 그 값을 사용하고, 없으면 focal length와 출력 크기로 기본 z 거리를 계산한다.
        if cam_t is not None:
            camera_translation = cam_t.copy()
            # camera_translation[0] *= -1.
        else:
            camera_translation = np.array(
                [0, 0, camera_z * self.focal_length / render_res[1]]
            )
        # 입력 정점을 렌더링 가능한 trimesh로 변환한다.
        mesh = self.vertices_to_trimesh(
            vertices, camera_translation, mesh_base_color, rot_axis, rot_angle
        )
        mesh = pyrender.Mesh.from_trimesh(mesh)
        # mesh = pyrender.Mesh.from_trimesh(mesh, material=material)
        # RGBA 렌더링을 위한 scene을 만들고 mesh를 추가한다.
        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3)
        )
        scene.add(mesh, "mesh")
        # 이 함수에서는 카메라 pose 자체는 기본 단위행렬로 둔다.
        camera_pose = np.eye(4)
        # camera_pose[:3, 3] = camera_translation
        # 출력 영상 중심을 카메라의 principal point로 설정한다.
        camera_center = [render_res[0] / 2.0, render_res[1] / 2.0]
        camera = pyrender.IntrinsicsCamera(
            fx=self.focal_length,
            fy=self.focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )
        # 카메라 노드를 scene에 등록한 뒤 point light와 directional light를 추가한다.
        # Create camera node and add it to pyRender scene
        camera_node = pyrender.Node(camera=camera, matrix=camera_pose)
        scene.add_node(camera_node)
        self.add_point_lighting(scene, camera_node)
        self.add_lighting(scene, camera_node)
        # 추가로 Raymond lighting도 scene에 배치한다.
        light_nodes = create_raymond_lights()
        for node in light_nodes:
            scene.add_node(node)
        # 최종 scene을 RGBA로 렌더링하고 0~1 범위 float 이미지로 변환한다.
        color, rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        renderer.delete()
        return color
    # 여러 사람의 mesh를 하나의 scene에 동시에 배치하여 RGBA 이미지로 렌더링한다.
    def render_rgba_multiple(
        self,
        vertices: List[np.array],
        cam_t: List[np.array],
        rot_axis=[1, 0, 0],
        rot_angle=0,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        render_res=[256, 256],
        focal_length=None,
    ):
        # 다중 mesh를 렌더링할 off-screen renderer를 생성한다.
        renderer = pyrender.OffscreenRenderer(
            viewport_width=render_res[0], viewport_height=render_res[1], point_size=1.0
        )
        # 서로 다른 사람의 mesh를 구분하기 위한 반복 색상 팔레트이다.
        MESH_COLORS = [
            [0.000, 0.447, 0.741],
            [0.850, 0.325, 0.098],
            [0.929, 0.694, 0.125],
            [0.494, 0.184, 0.556],
            [0.466, 0.674, 0.188],
            [0.301, 0.745, 0.933],
        ]
        # 각 사람의 vertices와 camera translation을 순회하며 pyrender Mesh 목록을 만든다.
        mesh_list = [
            pyrender.Mesh.from_trimesh(
                self.vertices_to_trimesh(
                    vvv,
                    ttt.copy(),
                    MESH_COLORS[n % len(MESH_COLORS)],
                    rot_axis,
                    rot_angle,
                )
            )
            for n, (vvv, ttt) in enumerate(zip(vertices, cam_t))
        ]
        # 하나의 scene을 만들고 생성된 모든 사람 mesh를 각각 추가한다.
        scene = pyrender.Scene(
            bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3)
        )
        for i, mesh in enumerate(mesh_list):
            scene.add(mesh, f"mesh_{i}")
        # 다중 mesh 렌더링에서도 카메라 pose는 기본 단위행렬을 사용한다.
        camera_pose = np.eye(4)
        # camera_pose[:3, 3] = camera_translation
        # 출력 해상도의 중앙을 카메라 principal point로 사용한다.
        camera_center = [render_res[0] / 2.0, render_res[1] / 2.0]
        # 함수 인자로 focal_length가 들어오면 우선 사용하고, 없으면 객체의 기본값을 사용한다.
        focal_length = focal_length if focal_length is not None else self.focal_length
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length,
            fy=focal_length,
            cx=camera_center[0],
            cy=camera_center[1],
            zfar=1e12,
        )
        # 카메라와 두 종류의 조명을 scene에 추가한다.
        # Create camera node and add it to pyRender scene
        camera_node = pyrender.Node(camera=camera, matrix=camera_pose)
        scene.add_node(camera_node)
        self.add_point_lighting(scene, camera_node)
        self.add_lighting(scene, camera_node)
        # Raymond directional lights도 추가해 mesh 표면의 입체감을 보강한다.
        light_nodes = create_raymond_lights()
        for node in light_nodes:
            scene.add_node(node)
        # 여러 mesh가 포함된 scene을 한 번에 RGBA 이미지로 렌더링한다.
        color, rend_depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        renderer.delete()
        return color
    # 카메라 주변 여러 위치에 방향성 조명(DirectionalLight)을 배치한다.
    def add_lighting(self, scene, cam_node, color=np.ones(3), intensity=1.0):
        # from phalp.visualize.py_renderer import get_light_poses
        # 기본 거리의 조명 pose들과 카메라 위치 자체의 pose를 함께 사용한다.
        light_poses = get_light_poses()
        light_poses.append(np.eye(4))
        # 현재 scene에서 카메라의 실제 pose를 가져온다.
        cam_pose = scene.get_pose(cam_node)
        # 카메라 pose를 기준으로 각 조명의 최종 월드 좌표 pose를 계산한다.
        for i, pose in enumerate(light_poses):
            matrix = cam_pose @ pose
            # 계산한 pose에 방향성 조명을 배치한다.
            node = pyrender.Node(
                name=f"light-{i:02d}",
                light=pyrender.DirectionalLight(color=color, intensity=intensity),
                matrix=matrix,
            )
            # 동일한 노드가 이미 존재하지 않을 때만 scene에 추가한다.
            if scene.has_node(node):
                continue
            scene.add_node(node)
    # 카메라 가까이에 여러 개의 점광원(PointLight)을 배치한다.
    def add_point_lighting(self, scene, cam_node, color=np.ones(3), intensity=1.0):
        # from phalp.visualize.py_renderer import get_light_poses
        # dist=0.5로 설정해 카메라에 가까운 위치의 조명 pose를 만든다.
        light_poses = get_light_poses(dist=0.5)
        light_poses.append(np.eye(4))
        # 카메라 pose를 기준으로 point light들의 최종 위치를 계산한다.
        cam_pose = scene.get_pose(cam_node)
        for i, pose in enumerate(light_poses):
            matrix = cam_pose @ pose
            # node = pyrender.Node(
            #     name=f"light-{i:02d}",
            #     light=pyrender.DirectionalLight(color=color, intensity=intensity),
            #     matrix=matrix,
            # )
            # 방향성 조명 대신 실제 위치를 갖는 PointLight 노드를 생성한다.
            node = pyrender.Node(
                name=f"plight-{i:02d}",
                light=pyrender.PointLight(color=color, intensity=intensity),
                matrix=matrix,
            )
            # 중복되지 않는 point light 노드만 scene에 추가한다.
            if scene.has_node(node):
                continue
            scene.add_node(node)