# Copyright (c) Meta Platforms, Inc. and affiliates.
# ruff: noqa

"""
SkeletonVisualizer
==================

SAM 3D Body의 pose/keypoint 결과를 OpenCV 이미지 위에 시각화하기 위한 클래스.

주요 기능
---------
1. set_pose_meta()
   - pose metadata에서 keypoint 색상, skeleton 연결 정보 등을 가져온다.

2. draw_skeleton()
   - 일반적인 pose prediction / GT keypoint를 이미지 위에 그린다.
   - 입력 keypoints 형식: B x N x 3
     마지막 차원의 의미: [x, y, score]

3. draw_skeleton_analysis()
   - 정량 평가 등의 분석용으로 사용한다.
   - 입력 keypoints 형식: B x N x 4
     마지막 차원의 의미: [x, y, score, correct]
   - correct 값에 따라 keypoint 색상을 초록/빨강으로 표시한다.
"""

from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

# draw_text:
#   이미지 위에 keypoint index 등의 문자열을 그리는 유틸 함수
#
# parse_pose_metainfo:
#   pose config의 keypoint_info / skeleton_info 등을
#   실제 시각화에 사용하기 편한 형태로 변환하는 함수
from .utils import draw_text, parse_pose_metainfo


class SkeletonVisualizer:
    """
    2D keypoint와 skeleton을 이미지에 그리는 시각화 클래스.

    이 클래스 자체가 pose를 추론하는 것은 아니다.
    SAM 3D Body 등의 모델에서 이미 계산된 keypoint 결과를 받아
    OpenCV를 이용해 이미지 위에 점과 선을 그리는 역할만 한다.
    """

    def __init__(
        self,
        bbox_color: Optional[Union[str, Tuple[int]]] = "green", # bbox 색상
        kpt_color: Optional[Union[str, Tuple[Tuple[int]]]] = "red", # keypoint 색상
        link_color: Optional[Union[str, Tuple[Tuple[int]]]] = None, # skeleton link 색상
        text_color: Optional[Union[str, Tuple[int]]] = (255, 255, 255), # text 색상
        line_width: Union[int, float] = 1, # skeleton 선 두께
        radius: Union[int, float] = 3, # keypoint를 원으로 표시할 때 반지름
        alpha: float = 1.0, # keypoint의 투명도에 사용되는 값. 1.0이면 완전 불투명.
        show_keypoint_weight: bool = False, #keypoint confidence score를 반영할지 여부
    ):
        # Bounding Box를 그릴 때 사용할 색상.
        # 현재 이 파일의 두 함수에서는 직접 사용하지 않지만,
        # visualizer 설정값으로 보관한다.
        self.bbox_color = bbox_color

        # 각 keypoint(관절 점)의 색상.
        #
        # 예:
        #   "red"
        # 또는
        #   [[255, 0, 0], [0, 255, 0], ...]
        #
        # pose metadata를 설정하면 관절별 색상 배열로 덮어쓸 수 있다.
        self.kpt_color = kpt_color

        # skeleton link(관절 사이의 선)의 색상.
        # pose metadata의 skeleton_link_colors로 대체될 수 있다.
        self.link_color = link_color

        # skeleton 선 두께
        self.line_width = line_width

        # 텍스트 색상
        self.text_color = text_color

        # keypoint를 원으로 표시할 때 반지름
        self.radius = radius

        # keypoint의 투명도에 사용되는 값.
        # 1.0이면 완전 불투명.
        self.alpha = alpha

        # True일 경우 keypoint score에 따라
        # 투명도를 낮추기 위한 옵션.
        self.show_keypoint_weight = show_keypoint_weight

        # ---------------------------------------------------------
        # Pose metadata
        # ---------------------------------------------------------
        # 예:
        #   keypoint 이름
        #   keypoint별 색상
        #   skeleton 연결 구조
        #   skeleton link별 색상
        #
        # set_pose_meta()가 호출되기 전에는 비어 있다.
        self.pose_meta = {}

        # skeleton 연결 구조.
        #
        # 예:
        # [
        #     (left_shoulder_idx, left_elbow_idx),
        #     (left_elbow_idx, left_wrist_idx),
        #     ...
        # ]
        self.skeleton = None

    def set_pose_meta(self, pose_meta: Dict):
        """
        pose metadata를 Visualizer에 등록한다.

        이전에 본 mhr70 설정 파일의
        keypoint_info / skeleton_info 등이 여기로 들어올 수 있다.

        parse_pose_metainfo()를 통해 원본 config를
        시각화에 적합한 형태로 변환한다.
        """

        # pose config를 파싱한다.
        parsed_meta = parse_pose_metainfo(pose_meta)

        # 파싱된 전체 meta 정보를 복사해서 저장.
        self.pose_meta = parsed_meta.copy()

        # 아래 get()은 metadata에 해당 설정이 있으면 그것을 사용하고,
        # 없으면 기존 self.xxx 설정을 그대로 유지한다.
        self.bbox_color = parsed_meta.get("bbox_color", self.bbox_color)

        # 관절마다 사용할 색상
        self.kpt_color = parsed_meta.get("keypoint_colors", self.kpt_color)

        # skeleton 연결선마다 사용할 색상
        self.link_color = parsed_meta.get(
            "skeleton_link_colors",
            self.link_color,
        )

        # skeleton의 실제 관절 연결 index 정보
        self.skeleton = parsed_meta.get(
            "skeleton_links",
            self.skeleton,
        )

    def draw_skeleton(
        self,
        image: np.ndarray,
        keypoints: np.ndarray,
        kpt_thr: float = 0.3,
        show_kpt_idx: bool = False,
    ):
        """
        일반적인 keypoint + skeleton을 이미지에 그린다.

        Parameters
        ----------
        image : np.ndarray
            skeleton을 그릴 원본 이미지.

        keypoints : np.ndarray
            기본 형식은 B x N x 3.

            B = 사람 수(batch/person)
            N = keypoint 개수

            각 keypoint:
                [x, y, score]

            예:
                keypoints[0, 5]
                -> 첫 번째 사람의 5번 관절
                -> [x, y, confidence]

        kpt_thr : float
            confidence score가 이 값보다 작은 keypoint는
            화면에 그리지 않는다.

        show_kpt_idx : bool
            True이면 각 keypoint 옆에 index 번호를 표시한다.

        Returns
        -------
        np.ndarray
            keypoint와 skeleton이 그려진 이미지.
        """

        # 원본 image 자체를 수정하지 않기 위해 copy한다.
        image = image.copy()

        # 이미지 크기.
        # OpenCV image shape = (height, width, channel)
        img_h, img_w, _ = image.shape

        # ---------------------------------------------------------
        # 입력 shape 통일
        # ---------------------------------------------------------
        #
        # 한 사람만 들어오는 경우:
        #     N x 3
        #
        # 여러 사람이 들어오는 경우:
        #     B x N x 3
        #
        # 아래 코드는 N x 3 입력을
        # 1 x N x 3으로 변경해서 이후 코드를 동일하게 처리하게 한다.
        if len(keypoints.shape) == 2:
            keypoints = keypoints[None, :, :]

        # =========================================================
        # 사람별 반복
        # =========================================================
        for cur_keypoints in keypoints:

            # 마지막 값(score)을 제외한 좌표 부분.
            #
            # cur_keypoints:
            #     N x 3 = [x, y, score]
            #
            # kpts:
            #     N x 2 = [x, y]
            kpts = cur_keypoints[:, :-1]

            # 각 keypoint의 confidence score.
            #
            # shape:
            #     N
            score = cur_keypoints[:, -1]

            # -----------------------------------------------------
            # Keypoint 색상 결정
            # -----------------------------------------------------

            # kpt_color가 "red" 같은 단일 문자열이거나 None이면
            # 모든 keypoint에 같은 색상을 사용한다.
            if self.kpt_color is None or isinstance(self.kpt_color, str):
                kpt_color = [self.kpt_color] * len(kpts)

            # 관절 개수와 동일한 길이의 색상 배열이면
            # 각 관절별 색상을 그대로 사용한다.
            elif len(self.kpt_color) == len(kpts):
                kpt_color = self.kpt_color

            # 관절 수와 색상 수가 다르면
            # 어떤 색을 어떤 관절에 매칭해야 하는지 알 수 없으므로 에러.
            else:
                raise ValueError(
                    f"the length of kpt_color "
                    f"({len(self.kpt_color)}) does not matches "
                    f"that of keypoints ({len(kpts)})"
                )

            # =====================================================
            # Skeleton link 그리기
            # =====================================================
            #
            # skeleton:
            #   어떤 두 keypoint를 연결할 것인지 나타낸다.
            #
            # 예:
            #   (left_shoulder, left_elbow)
            #   (left_elbow, left_wrist)
            #
            # skeleton과 link_color가 둘 다 존재할 때만 선을 그린다.
            if self.skeleton is not None and self.link_color is not None:

                # link 색상이 단일 문자열이면
                # 모든 skeleton link에 같은 색상을 사용한다.
                #
                # 참고:
                # 바깥 if에서 이미 self.link_color is not None을 검사하므로
                # 여기의 `self.link_color is None` 조건은 사실상 중복이다.
                if self.link_color is None or isinstance(self.link_color, str):
                    link_color = [self.link_color] * len(self.skeleton)

                # skeleton link 개수와 색상 개수가 동일하면 그대로 사용.
                elif len(self.link_color) == len(self.skeleton):
                    link_color = self.link_color

                else:
                    raise ValueError(
                        f"the length of link_color "
                        f"({len(self.link_color)}) does not matches "
                        f"that of skeleton ({len(self.skeleton)})"
                    )

                # -------------------------------------------------
                # Skeleton의 각 bone/link를 하나씩 그림
                # -------------------------------------------------
                for sk_id, sk in enumerate(self.skeleton):

                    # sk[0], sk[1]은 서로 연결할 keypoint index.
                    #
                    # 예:
                    # sk = (5, 7)
                    #
                    # 5 = left shoulder
                    # 7 = left elbow
                    #
                    # pos1, pos2는 OpenCV가 사용할 (x, y) 정수 좌표.
                    pos1 = (
                        int(kpts[sk[0], 0]),
                        int(kpts[sk[0], 1]),
                    )

                    pos2 = (
                        int(kpts[sk[1], 0]),
                        int(kpts[sk[1], 1]),
                    )

                    # -------------------------------------------------
                    # 이 link를 그리면 안 되는 조건 검사
                    # -------------------------------------------------
                    #
                    # 1. 두 관절 중 하나라도 이미지 밖에 존재
                    # 2. 두 관절 중 하나라도 confidence가 threshold보다 낮음
                    # 3. 해당 link 색상이 None
                    #
                    # 위 조건 중 하나라도 만족하면 선을 그리지 않는다.
                    if (
                        pos1[0] <= 0
                        or pos1[0] >= img_w
                        or pos1[1] <= 0
                        or pos1[1] >= img_h
                        or pos2[0] <= 0
                        or pos2[0] >= img_w
                        or pos2[1] <= 0
                        or pos2[1] >= img_h
                        or score[sk[0]] < kpt_thr
                        or score[sk[1]] < kpt_thr
                        or link_color[sk_id] is None
                    ):
                        continue

                    # 현재 skeleton link의 색상.
                    color = link_color[sk_id]

                    # numpy/list 형태의 RGB(BGR) 값이면
                    # OpenCV가 받기 편한 tuple(int, int, int)로 변환.
                    if not isinstance(color, str):
                        color = tuple(int(c) for c in color)

                    # 기본 alpha 값.
                    transparency = self.alpha

                    # 각 link를 구성하는 두 keypoint의 평균 confidence를 이용해
                    # transparency를 조절하려는 부분.
                    if self.show_keypoint_weight:
                        transparency *= max(
                            0,
                            min(
                                1,
                                0.5
                                * (
                                    score[sk[0]]
                                    + score[sk[1]]
                                ),
                            ),
                        )

                    # [주의]
                    # 위에서 transparency를 계산하지만,
                    # 현재 원본 코드의 cv2.line()에는 alpha blending이 없다.
                    #
                    # 즉 현재 상태에서는 skeleton "선"의 투명도에
                    # transparency 값이 실제로 사용되지 않는다.
                    image = cv2.line(
                        image,
                        pos1,
                        pos2,
                        color,
                        thickness=self.line_width,
                    )

            # =====================================================
            # 각 Keypoint를 점(circle)으로 그리기
            # =====================================================
            for kid, kpt in enumerate(kpts):

                # confidence가 threshold보다 낮거나
                # 해당 관절의 색상이 None이면 그리지 않는다.
                if score[kid] < kpt_thr or kpt_color[kid] is None:
                    continue

                color = kpt_color[kid]

                # 색상이 list / numpy array라면 tuple로 변환.
                if not isinstance(color, str):
                    color = tuple(int(c) for c in color)

                # 기본 투명도
                transparency = self.alpha

                # confidence 값에 따라
                # 관절 점의 투명도를 조절.
                if self.show_keypoint_weight:
                    transparency *= max(
                        0,
                        min(1, score[kid]),
                    )

                # -------------------------------------------------
                # 완전 불투명한 경우
                # -------------------------------------------------
                if transparency == 1.0:
                    image = cv2.circle(
                        image,
                        (int(kpt[0]), int(kpt[1])),
                        int(self.radius),
                        color,
                        -1,  # -1 = 내부를 채운 원
                    )

                # -------------------------------------------------
                # 반투명으로 그리려는 경우
                # -------------------------------------------------
                else:
                    # 원본 코드 그대로 유지.
                    #
                    # [주의]
                    # `temp = image = ...` 때문에
                    # temp와 image가 모두 원이 이미 그려진 결과를 가리킨다.
                    #
                    # 따라서 아래 addWeighted()가 의도한
                    # "원본 image + overlay temp" alpha blending과
                    # 다르게 작동할 가능성이 있다.
                    #
                    # 일반적으로 의도한 코드라면:
                    #
                    #     temp = cv2.circle(image.copy(), ...)
                    #     image = cv2.addWeighted(
                    #         image,
                    #         1 - transparency,
                    #         temp,
                    #         transparency,
                    #         0,
                    #     )
                    #
                    # 형태가 된다.
                    temp = image = cv2.circle(
                        image.copy(),
                        (int(kpt[0]), int(kpt[1])),
                        int(self.radius),
                        color,
                        -1,
                    )

                    image = cv2.addWeighted(
                        image,
                        1 - transparency,
                        temp,
                        transparency,
                        0,
                    )

                # -------------------------------------------------
                # Keypoint index 표시
                # -------------------------------------------------
                if show_kpt_idx:
                    # 숫자가 점과 겹치지 않도록
                    # 약간 오른쪽/위쪽으로 위치를 이동.
                    #
                    # [주의]
                    # kpt는 kpts의 view일 수 있으므로
                    # 이 연산이 원래 좌표 배열 자체를 수정할 가능성이 있다.
                    kpt[0] += self.radius
                    kpt[1] -= self.radius

                    image = draw_text(
                        image,
                        str(kid),
                        kpt,
                        image_size=(img_w, img_h),
                        color=color,
                        font_size=self.radius * 3,
                        vertical_alignment="bottom",
                        horizontal_alignment="center",
                    )

        # 모든 사람의 skeleton을 그린 최종 이미지 반환.
        return image

    def draw_skeleton_analysis(
        self,
        image: np.ndarray,
        keypoints: np.ndarray,
        kpt_thr: float = 0.3,
        show_kpt_idx: bool = False,
    ):
        """
        정량 평가/분석용 keypoint 시각화 함수.

        draw_skeleton()과 기본적인 동작은 거의 같다.

        차이점
        ------
        keypoints의 마지막 값에 `correct` 정보가 추가되어 있다.

        입력 형식:
            B x N x 4

        각 keypoint:
            [x, y, score, correct]

        correct:
            True / 1  -> 올바른 예측
            False / 0 -> 잘못된 예측

        이 값에 따라 각 keypoint의 색상을:
            correct == True  -> [0, 255, 0]
            correct == False -> [0, 0, 255]

        로 정한다.

        참고:
        OpenCV는 일반적으로 BGR 순서를 사용하므로
        [0, 255, 0]은 초록,
        [0, 0, 255]는 빨강으로 표시된다.
        """

        # 입력 원본 보존
        image = image.copy()

        img_h, img_w, _ = image.shape

        # 한 명의 N x 4 입력이면
        # 1 x N x 4 형태로 batch dimension 추가.
        if len(keypoints.shape) == 2:
            keypoints = keypoints[None, :, :]

        # =========================================================
        # 사람별 반복
        # =========================================================
        for cur_keypoints in keypoints:

            # cur_keypoints의 마지막 두 값:
            #
            # [..., score, correct]
            #
            # 따라서 좌표는 앞의 두 값만 가져온다.
            kpts = cur_keypoints[:, :-2]

            # confidence score
            score = cur_keypoints[:, -2]

            # 예측이 맞았는지 여부
            correct = cur_keypoints[:, -1]

            # -----------------------------------------------------
            # 분석용 keypoint 색상 생성
            # -----------------------------------------------------
            #
            # correct=True  -> 초록
            # correct=False -> 빨강
            #
            # OpenCV 기준 BGR 색상.
            kpt_color = [
                [0, 255, 0] if correct[kid] else [0, 0, 255]
                for kid in range(len(kpts))
            ]

            kpt_color = np.array(
                kpt_color,
                dtype=np.uint8,
            )

            # =====================================================
            # Skeleton link 그리기
            # =====================================================
            #
            # 아래 과정은 draw_skeleton()과 거의 동일하다.
            if self.skeleton is not None and self.link_color is not None:

                if self.link_color is None or isinstance(
                    self.link_color,
                    str,
                ):
                    link_color = (
                        [self.link_color]
                        * len(self.skeleton)
                    )

                elif len(self.link_color) == len(self.skeleton):
                    link_color = self.link_color

                else:
                    raise ValueError(
                        f"the length of link_color "
                        f"({len(self.link_color)}) does not matches "
                        f"that of skeleton ({len(self.skeleton)})"
                    )

                # skeleton을 구성하는 모든 link 반복.
                for sk_id, sk in enumerate(self.skeleton):

                    pos1 = (
                        int(kpts[sk[0], 0]),
                        int(kpts[sk[0], 1]),
                    )

                    pos2 = (
                        int(kpts[sk[1], 0]),
                        int(kpts[sk[1], 1]),
                    )

                    # 화면 밖 좌표 / 낮은 confidence / color 없음
                    # 중 하나에 해당하면 해당 bone은 생략.
                    if (
                        pos1[0] <= 0
                        or pos1[0] >= img_w
                        or pos1[1] <= 0
                        or pos1[1] >= img_h
                        or pos2[0] <= 0
                        or pos2[0] >= img_w
                        or pos2[1] <= 0
                        or pos2[1] >= img_h
                        or score[sk[0]] < kpt_thr
                        or score[sk[1]] < kpt_thr
                        or link_color[sk_id] is None
                    ):
                        continue

                    color = link_color[sk_id]

                    if not isinstance(color, str):
                        color = tuple(
                            int(c)
                            for c in color
                        )

                    transparency = self.alpha

                    if self.show_keypoint_weight:
                        transparency *= max(
                            0,
                            min(
                                1,
                                0.5
                                * (
                                    score[sk[0]]
                                    + score[sk[1]]
                                ),
                            ),
                        )

                    # [주의]
                    # draw_skeleton()과 동일하게
                    # transparency 값은 계산되지만
                    # 아래 cv2.line()에서는 직접 사용되지 않는다.
                    image = cv2.line(
                        image,
                        pos1,
                        pos2,
                        color,
                        thickness=self.line_width,
                    )

            # =====================================================
            # 분석 결과 keypoint 그리기
            # =====================================================
            for kid, kpt in enumerate(kpts):

                # confidence가 너무 낮으면 표시하지 않는다.
                if (
                    score[kid] < kpt_thr
                    or kpt_color[kid] is None
                ):
                    continue

                # 이 함수에서는 correct 값으로 이미 색상을 생성했음.
                #
                # correct:
                #   True  -> green
                #   False -> red
                color = kpt_color[kid]

                if not isinstance(color, str):
                    color = tuple(
                        int(c)
                        for c in color
                    )

                transparency = self.alpha

                # confidence를 투명도에 반영.
                if self.show_keypoint_weight:
                    transparency *= max(
                        0,
                        min(1, score[kid]),
                    )

                # 완전 불투명
                if transparency == 1.0:
                    image = cv2.circle(
                        image,
                        (int(kpt[0]), int(kpt[1])),
                        int(self.radius),
                        color,
                        -1,
                    )

                # 반투명
                else:
                    # 원본 코드 유지.
                    #
                    # draw_skeleton()에서와 마찬가지로
                    # `temp = image = ...` 부분은
                    # alpha blending 의도와 다를 가능성이 있다.
                    temp = image = cv2.circle(
                        image.copy(),
                        (int(kpt[0]), int(kpt[1])),
                        int(self.radius),
                        color,
                        -1,
                    )

                    image = cv2.addWeighted(
                        image,
                        1 - transparency,
                        temp,
                        transparency,
                        0,
                    )

                # keypoint의 index 번호를 표시하는 옵션.
                if show_kpt_idx:
                    # text가 점을 가리지 않도록 약간 이동.
                    kpt[0] += self.radius
                    kpt[1] -= self.radius

                    image = draw_text(
                        image,
                        str(kid),
                        kpt,
                        image_size=(img_w, img_h),
                        color=color,
                        font_size=self.radius * 3,
                        vertical_alignment="bottom",
                        horizontal_alignment="center",
                    )

        return image
