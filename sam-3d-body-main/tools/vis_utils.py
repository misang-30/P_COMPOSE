# Copyright (c) Meta Platforms, Inc. and affiliates.
# ruff: noqa

import numpy as np
import cv2

# 3D Mesh를 이미지 위에 렌더링하기 위한 Renderer
from sam_3d_body.visualization.renderer import Renderer

# 2D Keypoint를 Skeleton 형태로 시각화하기 위한 클래스
from sam_3d_body.visualization.skeleton_visualizer import SkeletonVisualizer

# MHR70 모델에서 사용하는 관절 구성 및 Skeleton 연결 정보
from sam_3d_body.metadata.mhr70 import pose_info as mhr70_pose_info


# Mesh를 렌더링할 때 사용할 색상
# RGB 기준 밝은 파란색
LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)


# --------------------------------------------------------------------------
# Skeleton Visualizer 초기화
# --------------------------------------------------------------------------

# 2D Skeleton을 그릴 Visualizer 생성
# line_width : 관절 사이를 연결하는 선의 두께
# radius     : Keypoint를 나타내는 원의 반지름
visualizer = SkeletonVisualizer(line_width=2, radius=5)

# MHR70 모델의 관절 구조 정보를 visualizer에 등록
# 어떤 관절끼리 연결할지 등의 정보가 포함되어 있음
visualizer.set_pose_meta(mhr70_pose_info)


# ==========================================================================
# visualize_sample
#
# 사람별로 결과를 각각 따로 시각화하는 함수
#
# 한 사람당 다음 네 이미지를 가로로 연결한다.
#
# 1. 원본 이미지
# 2. Skeleton + Bounding Box
# 3. 원본 영상 위 Mesh
# 4. Mesh Side View
#
# 출력:
#     사람 수만큼의 이미지가 들어있는 list
# ==========================================================================
def visualize_sample(img_cv2, outputs, faces):

    # Skeleton을 그릴 원본 이미지 복사본
    img_keypoints = img_cv2.copy()

    # Mesh를 그릴 원본 이미지 복사본
    img_mesh = img_cv2.copy()

    # 각 사람별 최종 시각화 이미지를 저장할 list
    rend_img = []


    # ----------------------------------------------------------------------
    # 검출된 사람 각각에 대해 시각화 수행
    # ----------------------------------------------------------------------
    for pid, person_output in enumerate(outputs):

        # ------------------------------------------------------------------
        # 2D Keypoint 시각화
        # ------------------------------------------------------------------

        # SAM 3D Body가 예측한 2D Keypoint
        #
        # 형태 예:
        # [
        #     [x1, y1],
        #     [x2, y2],
        #     ...
        # ]
        keypoints_2d = person_output["pred_keypoints_2d"]


        # SkeletonVisualizer가 사용할 수 있도록
        # 각 keypoint 뒤에 confidence 값 1을 추가
        #
        # 기존:
        # [x, y]
        #
        # 변경:
        # [x, y, 1]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))], axis=-1
        )
        # ------------------------------------------------------------------

        # img1 - [원본 이미지 복사본에 Skeleton을 그림]
        img1 = visualizer.draw_skeleton(
            img_keypoints.copy(),
            keypoints_2d
        )


        # ------------------------------------------------------------------
        # 사람 Bounding Box 표시
        # ------------------------------------------------------------------

        # bbox:
        # [x_min, y_min, x_max, y_max]
        #
        # 초록색 Bounding Box로 표시
        img1 = cv2.rectangle(
            img1,
            (int(person_output["bbox"][0]), int(person_output["bbox"][1])),
            (int(person_output["bbox"][2]), int(person_output["bbox"][3])),
            (0, 255, 0),
            2,
        )


        # ------------------------------------------------------------------
        # 왼손 Bounding Box 표시
        # ------------------------------------------------------------------

        # 왼손 Bounding Box 결과가 존재하는 경우만 그림
        if "lhand_bbox" in person_output:

            # OpenCV는 BGR 순서
            # (255, 0, 0) = 파란색
            img1 = cv2.rectangle(
                img1,
                (
                    int(person_output["lhand_bbox"][0]),
                    int(person_output["lhand_bbox"][1]),
                ),
                (
                    int(person_output["lhand_bbox"][2]),
                    int(person_output["lhand_bbox"][3]),
                ),
                (255, 0, 0),
                2,
            )


        # ------------------------------------------------------------------
        # 오른손 Bounding Box 표시
        # ------------------------------------------------------------------

        # 오른손 Bounding Box 결과가 존재하는 경우만 그림
        if "rhand_bbox" in person_output:

            # OpenCV 기준
            # (0, 0, 255) = 빨간색
            img1 = cv2.rectangle(
                img1,
                (
                    int(person_output["rhand_bbox"][0]),
                    int(person_output["rhand_bbox"][1]),
                ),
                (
                    int(person_output["rhand_bbox"][2]),
                    int(person_output["rhand_bbox"][3]),
                ),
                (0, 0, 255),
                2,
            )


        # ------------------------------------------------------------------
        # 3D Mesh Renderer 생성
        # ------------------------------------------------------------------

        # focal_length:
        # SAM 3D Body가 추정한 카메라 초점거리
        #
        # faces:
        # Mesh의 각 vertex를 어떤 삼각형으로 연결할지 나타내는 정보
        renderer = Renderer(
            focal_length=person_output["focal_length"],
            faces=faces
        )


        # ------------------------------------------------------------------
        # img2 - [원본 이미지 위에 3D Mesh 렌더링]
        # ------------------------------------------------------------------

        img2 = (
            renderer(

                # 사람의 3D Mesh Vertex 좌표
                person_output["pred_vertices"],

                # 카메라 기준 Mesh의 위치
                person_output["pred_cam_t"],

                # Mesh를 그릴 원본 이미지
                img_mesh.copy(),

                # Mesh 색상
                mesh_base_color=LIGHT_BLUE,

                # 렌더링 Scene의 배경색
                scene_bg_color=(1, 1, 1),
            )

            # Renderer의 출력은 0~1 범위이므로
            # OpenCV 이미지 범위인 0~255로 변환
            * 255
        )


        # ------------------------------------------------------------------
        # Side View용 흰색 이미지 생성
        # ------------------------------------------------------------------

        # 원본 영상 위에 올리는 것이 아니라
        # 흰색 배경 위에서 Mesh 자체를 보기 위함
        white_img = np.ones_like(img_cv2) * 255


        # ------------------------------------------------------------------
        # img3 - [Mesh Side View 렌더링]
        # ------------------------------------------------------------------

        img3 = (
            renderer(

                # 3D Mesh Vertex
                person_output["pred_vertices"],

                # Camera Translation
                person_output["pred_cam_t"],

                # 흰색 배경
                white_img,

                mesh_base_color=LIGHT_BLUE,
                scene_bg_color=(1, 1, 1),

                # Mesh를 옆 방향에서 보도록 회전
                side_view=True,
            )
            * 255
        )


        # ------------------------------------------------------------------
        # 최종 이미지 생성
        # ------------------------------------------------------------------

        # 다음 네 이미지를 가로 방향(axis=1)으로 연결
        #
        # ┌────────┬──────────────┬─────────────┬─────────────┐
        # │ 원본   │ Skeleton     │ Mesh Overlay│ Side View   │
        # └────────┴──────────────┴─────────────┴─────────────┘
        cur_img = np.concatenate(
            [img_cv2, img1, img2, img3],
            axis=1
        )


        # 현재 사람의 결과를 list에 저장
        rend_img.append(cur_img)


    # 사람별 시각화 결과 반환
    return rend_img



# ==========================================================================
# visualize_sample_together
#
# 여러 사람을 하나의 이미지에 동시에 시각화하는 함수
#
# visualize_sample()과의 차이:
#
# visualize_sample()
#     → 사람별로 각각 따로 결과 생성
#
# visualize_sample_together()
#     → 모든 사람을 하나의 Scene에 함께 그림
#
# 최종 출력:
#
# 원본 | 전체 Skeleton | 전체 Mesh | 전체 Mesh Side View
# ==========================================================================
def visualize_sample_together(img_cv2, outputs, faces):

    # ----------------------------------------------------------------------
    # 렌더링용 이미지 준비
    # ----------------------------------------------------------------------

    # 모든 사람의 Skeleton을 함께 그릴 이미지
    img_keypoints = img_cv2.copy()

    # 모든 사람의 Mesh를 함께 그릴 이미지
    img_mesh = img_cv2.copy()


    # ----------------------------------------------------------------------
    # 사람들을 깊이(depth) 순서대로 정렬
    # ----------------------------------------------------------------------

    # pred_cam_t:
    # [tx, ty, tz]
    #
    # 여기서 z값은 카메라로부터의 깊이를 나타냄
    #
    # 모든 사람의 pred_cam_t를 stack 한 후
    # 세 번째 값(z)만 가져옴
    all_depths = np.stack(
        [tmp['pred_cam_t'] for tmp in outputs],
        axis=0
    )[:, 2]


    # 깊이가 큰 사람부터 작은 사람 순으로 정렬
    #
    # np.argsort(-all_depths)
    #
    # 즉:
    # 카메라에서 먼 사람
    #       ↓
    # 카메라에서 가까운 사람
    #
    # 순서
    outputs_sorted = [
        outputs[idx]
        for idx in np.argsort(-all_depths)
    ]


    # ----------------------------------------------------------------------
    # 모든 사람의 Skeleton을 한 이미지에 그림
    # ----------------------------------------------------------------------

    for pid, person_output in enumerate(outputs_sorted):

        # 해당 사람의 2D Keypoint
        keypoints_2d = person_output["pred_keypoints_2d"]


        # [x, y] 형태의 Keypoint에
        # confidence 값 1 추가
        #
        # [x, y]
        #    ↓
        # [x, y, 1]
        keypoints_2d = np.concatenate(
            [keypoints_2d, np.ones((keypoints_2d.shape[0], 1))],
            axis=-1
        )


        # 기존 img_keypoints 위에 Skeleton을 누적해서 그림
        img_keypoints = visualizer.draw_skeleton(
            img_keypoints,
            keypoints_2d
        )


    # ----------------------------------------------------------------------
    # 모든 사람의 Mesh를 하나의 Super Mesh로 합침
    # ----------------------------------------------------------------------

    # 모든 사람의 vertex를 저장
    all_pred_vertices = []

    # 모든 사람의 face를 저장
    all_faces = []


    for pid, person_output in enumerate(outputs_sorted):

        # --------------------------------------------------------------
        # 각 사람의 vertex를 Camera Translation만큼 이동
        # --------------------------------------------------------------
        #
        # pred_vertices:
        # 사람 자체의 3D 형상
        #
        # pred_cam_t:
        # 카메라 기준 그 사람의 위치
        #
        # 두 값을 합쳐 실제 Scene 안의 위치로 이동
        all_pred_vertices.append(
            person_output["pred_vertices"]
            + person_output["pred_cam_t"]
        )


        # --------------------------------------------------------------
        # Face Index 보정
        # --------------------------------------------------------------
        #
        # 각각의 사람은 동일한 face index를 사용하지만
        # 모든 vertex를 하나로 합치면 index가 겹치게 됨
        #
        # 따라서 각 사람마다 vertex 개수만큼
        # face index를 증가시켜야 함
        #
        # 예:
        #
        # 사람 0:
        # vertex 0 ~ 18438
        #
        # 사람 1:
        # vertex 18439 ~ 36877
        #
        all_faces.append(
            faces
            + len(person_output["pred_vertices"]) * pid
        )


    # 모든 사람의 vertex를 하나의 배열로 합침
    all_pred_vertices = np.concatenate(
        all_pred_vertices,
        axis=0
    )


    # 모든 사람의 face를 하나의 배열로 합침
    all_faces = np.concatenate(
        all_faces,
        axis=0
    )


    # ----------------------------------------------------------------------
    # Fake Camera Translation 계산
    # ----------------------------------------------------------------------

    # 가장 가까운 두 사람의 vertex 범위를 이용해서
    # 전체 Mesh의 중심점을 대략적으로 계산
    #
    # MHR Mesh의 vertex 개수가 사람 한 명당 18439개이므로
    # 마지막 두 사람:
    #
    # -2 * 18439:
    #
    # 부분을 사용
    fake_pred_cam_t = (
        np.max(
            all_pred_vertices[-2*18439:],
            axis=0
        )
        +
        np.min(
            all_pred_vertices[-2*18439:],
            axis=0
        )
    ) / 2


    # Mesh 전체를 fake camera translation 기준으로
    # 다시 원점 근처로 이동
    all_pred_vertices = (
        all_pred_vertices
        - fake_pred_cam_t
    )


    # ----------------------------------------------------------------------
    # Front View 렌더링
    # ----------------------------------------------------------------------

    # 모든 사람을 하나로 합친 face 정보를 사용하여
    # Renderer 생성
    #
    # person_output은 위 반복문의 마지막 사람을 가리킴
    renderer = Renderer(
        focal_length=person_output["focal_length"],
        faces=all_faces
    )


    # 모든 사람의 Mesh를 원본 영상 위에 렌더링
    img_mesh = (
        renderer(

            # 모든 사람의 vertex가 합쳐진 Super Mesh
            all_pred_vertices,

            # 전체 Mesh를 대표하는 fake camera translation
            fake_pred_cam_t,

            # 원본 이미지
            img_mesh,

            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1, 1, 1),
        )
        * 255
    )


    # ----------------------------------------------------------------------
    # Side View 렌더링
    # ----------------------------------------------------------------------

    # Side View의 배경으로 사용할 흰 이미지 생성
    white_img = np.ones_like(img_cv2) * 255


    # 전체 Mesh를 옆에서 본 모습으로 렌더링
    img_mesh_side = (
        renderer(

            all_pred_vertices,
            fake_pred_cam_t,

            # Side View는 원본 영상 대신 흰 배경 사용
            white_img,

            mesh_base_color=LIGHT_BLUE,
            scene_bg_color=(1, 1, 1),

            # Side View 활성화
            side_view=True,
        )
        * 255
    )


    # ----------------------------------------------------------------------
    # 최종 결과 생성
    # ----------------------------------------------------------------------

    # 다음 네 이미지를 가로로 연결
    #
    # ┌─────────┬────────────────┬───────────────┬───────────────┐
    # │ Original│ All Skeletons  │ All Meshes    │ Mesh Side View│
    # └─────────┴────────────────┴───────────────┴───────────────┘
    cur_img = np.concatenate(
        [
            img_cv2,
            img_keypoints,
            img_mesh,
            img_mesh_side
        ],
        axis=1
    )


    # 여러 사람이 함께 표시된 하나의 이미지 반환
    return cur_img