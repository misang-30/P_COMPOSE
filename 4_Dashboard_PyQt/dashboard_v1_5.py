
""" 분석 시작 클릭시 자세한 동작 순서
0. 영상 불러오기 버튼 클릭시 영상경로 및 영상 이름 가져온다.(영상이름은 selfClimb.mp4, 영상경로는 /home/jshin/COMPOSE/_Compose_SAM/input/영상이름 이다..)

1. 분석시작 클릭시 홀드맵이 잘보이는 프레임을 골라주세요 라고 창 띄우면서 아래 명령어 수행 

python holdMap_Frame_extractor_cli.py \
  --input 영상경로 \
  --output /home/jshin/COMPOSE/_Compose_SAM/output/영상이름/holdmap 

2. 위 명령어 종료 후, 사용할 홀더를 전부 골라주세요 라고 창띄우면서 아래 프로그램 호출 
 python hold_multi_extractor.py \
    --image ~/COMPOSE/_Compose_SAM/output/영상이름/holdmap/map_frame.png \
    --output ~/COMPOSE/_Compose_SAM/output/영상이름/holdmap 

3. 클라이머를 드래그 하여 선택해주세요. 창을 띄우고 아래 프로그램을 호출한다.
python sam2_person_tracker.py \
  --video 영상경로 \
  --output /home/jshin/COMPOSE/_Compose_SAM/output/영상이름/ \
  --chunk-size 400 \
  --frame-step 1 

4.클라이머의 자세를 추정합니다. 창을 띄우고 아래 프로그램을 호출한다.

python noDetect_video_demo.py \
    --sequence_dir /home/jshin/COMPOSE/_Compose_SAM/output/selfClimb \
    --video /home/jshin/COMPOSE/_Compose_SAM/input/selfClimb.mp4 \
    --checkpoint_path /home/jshin/COMPOSE/_Compose_SAM/sam-3d-body-main/checkpoints/sam-3d-body-dinov3/model.ckpt \
    --mhr_path /home/jshin/COMPOSE/_Compose_SAM/sam-3d-body-main/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt \
    --frame_stride 6 \
    --overwrite

"""

"""
COMPOSE Dashboard v1.5
======================

v1.4 추가 사항
--------------
1. 영상 불러오기 시 영상 경로 / 영상 이름 저장

2. 분석 시작 시 다음 프로그램을 순차적으로 실행

   Step 1.
   holdMap_Frame_extractor_cli.py

   Step 2.
   hold_multi_extractor.py

   Step 3.
   sam2_person_tracker.py

   Step 4.
   noDetection_video_demo.py

   Step 5. [11/18 추가]
   2_Hold_Usage/_2_Learned/learned_contact.py (손발-홀드 접촉 판정, gbdt + P2)
   -> output/<영상>/hold_usage/hold_usage_prediction_learned.json 을 타임라인·접촉 상태·Contact Overlay 에 연결

3. 각 단계는 이전 단계가 완전히 종료된 후에만 실행

4. 기존 "주요 프레임" 창을 삭제하고
   현재 분석 상황을 표시하는 Terminal 창으로 변경

5. SAM 3D Body 자세 추정 단계에서는 Loading Dialog 표시

6. 모든 분석 완료 후
   "분석이 완료되었습니다." 메시지 표시
7. [11/18 수정] 분석 단계를 객체로 분리 (같은 폴더 analysis_pipeline.py)
   - 단계 = Stage 클래스 (실행 명령은 그대로), 실행 = AnalysisRunner, 시작 전 단계 선택 창 = AnalysisPlanDialog
   - 결과 파일로 단계별 완료 여부 판단 -> 이어 하기 / 특정 단계만 다시 실행
   - 단계가 끝나면 결과를 바로 연결 (홀드맵, 자세 좌표, 접촉). 자세는 더 이상 [좌표 폴더 불러오기]를 누르지 않아도 된다
   - 단계 안내 창에 조작 키 표시, 정상 종료인데 결과 파일이 없으면 실패로 처리

v1.5 추가 사항
--------------
- physical_hold_usage의 상대 지지율, 홀드별 지지 히트맵, 지지 다각형 안정성 proxy 표시
- 기존 v1.4 및 분석 파이프라인 파일은 변경하지 않는다.
"""


# ============================================================
# 0. Import
# ============================================================

import sys
import csv
import json
import math

from collections import OrderedDict
from bisect import bisect_left, bisect_right   # [11/18 수정] bisect_right 추가 (접촉 이벤트 찾기)
from pathlib import Path


from PyQt6.QtCore import (
    Qt,
    QUrl,
    QRectF,
    QPointF,
    QThread,
    QProcess,
    pyqtSignal,
)

from PyQt6.QtGui import (
    QImageReader,   # [11/18 추가] 기준 프레임 크기만 읽기
    QPainter,
    QColor,
    QImage,
    QPen,
)

from PyQt6.QtMultimedia import (
    QMediaPlayer,
    QAudioOutput,
    QVideoSink,
)

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QSlider,
    QFileDialog,
    QCheckBox,
    QTabWidget,
    QScrollArea,
    QComboBox,
    QDoubleSpinBox,
    QMessageBox,
    QSizePolicy,
    QPlainTextEdit,
    QProgressDialog,
    QProxyStyle,   # [11/18 추가] 재생 바 클릭 위치로 이동
    QStyle,        # [11/18 추가]
)


# ============================================================
# 1. UI Style
# ============================================================

STYLE = """
QWidget {
    color:#dce5ef;
    font-family:'Malgun Gothic';
    font-size:13px;
}

QWidget#root {
    background:#10161e;
}

QFrame#panel {
    background:#1a222c;
    border:1px solid #293440;
    border-radius:8px;
}

QLabel {
    background:transparent;
    border:none;
}

QLabel#brand {
    font-size:21px;
    font-weight:bold;
    color:#f0f5fa;
}

QLabel#heading {
    font-weight:bold;
    font-size:14px;
}

QLabel#muted {
    color:#94a5b7;
}

QLabel#badge {
    background:#25364c;
    color:#b6d6ff;
    border-radius:6px;
    padding:5px 9px;
}

QPushButton {
    background:#26313f;
    border:1px solid #3a4859;
    padding:9px 13px;
    border-radius:5px;
}

QPushButton:hover {
    background:#35455a;
}

QPushButton:pressed {
    background:#203044;
}

QPushButton#primary {
    background:#2c7bef;
    border-color:#2c7bef;
    color:white;
}

QPushButton:disabled {
    color:#718093;
    background:#202a35;
    border-color:#2e3946;
}

QCheckBox {
    spacing:9px;
    padding:0px;
    min-height:28px;
}

QCheckBox:disabled {
    color:#8493a5;
}

QCheckBox::indicator {
    width:16px;
    height:16px;
    border:1px solid #546577;
    border-radius:3px;
    background:#17202b;
}

QCheckBox::indicator:checked {
    background:#2c7bef;
    border:2px solid #9bd9ff;
}

QComboBox {
    background:#26313f;
    border:1px solid #3a4859;
    border-radius:4px;
    padding:5px 8px;
    min-width:65px;
}

QComboBox QAbstractItemView {
    background:#26313f;
    color:#dce5ef;
    selection-background-color:#2c7bef;
}

QTabWidget::pane {
    border:none;
    background:#1a222c;
}

QTabBar::tab {
    background:#232e3b;
    color:#9dafc2;
    padding:10px 12px;
}

QTabBar::tab:selected {
    background:#2c7bef;
    color:white;
}

QSlider::groove:horizontal {
    height:6px;
    background:#354151;
    border-radius:3px;
}

QSlider::sub-page:horizontal {
    background:#2c7bef;
    border-radius:3px;
}

QSlider::handle:horizontal {
    background:#5b9cff;
    width:14px;
    margin:-4px 0;
    border-radius:7px;
}

QSlider:disabled::sub-page:horizontal {
    background:#354151;
}


/* 분석 Terminal */

QPlainTextEdit#analysisTerminal {
    background:#080d12;
    color:#b9e6c8;
    border:1px solid #2e3946;
    border-radius:4px;
    padding:8px;

    font-family:
        'D2Coding',
        'Consolas',
        'DejaVu Sans Mono',
        monospace;

    font-size:12px;
}


/* [11/18 추가] 대화상자(파일 선택, 알림 창): Fusion 기본 밝은 바탕 위에 밝은 글자가 겹쳐 안 보이던 문제 */

QDialog,
QMessageBox {
    background:#1a222c;
}

QFileDialog QListView,
QFileDialog QTreeView,
QFileDialog QLineEdit,
QFileDialog QComboBox {
    background:#10161e;
    color:#dce5ef;
    border:1px solid #3a4859;
    selection-background-color:#2c7bef;
    selection-color:white;
}

QHeaderView {
    background:#26313f;
}

QHeaderView::section {
    background:#26313f;
    color:#dce5ef;
    border:none;
    padding:4px 6px;
}

QFileDialog QToolButton {
    background:#26313f;
    border:1px solid #3a4859;
    border-radius:4px;
}
"""


# ============================================================
# 2. 공통 UI Helper
# ============================================================

def text(value, name=None):

    widget = QLabel(value)

    widget.setTextFormat(
        Qt.TextFormat.PlainText
    )

    if name:
        widget.setObjectName(name)

    return widget


def panel(title):

    frame = QFrame()

    frame.setObjectName(
        'panel'
    )

    layout = QVBoxLayout(
        frame
    )

    layout.setContentsMargins(
        12,
        12,
        12,
        12
    )

    layout.setSpacing(
        10
    )

    layout.addWidget(
        text(
            title,
            'heading'
        )
    )

    return frame, layout


def timestamp(ms):

    seconds = (
        max(
            0,
            int(ms)
        )
        // 1000
    )

    hours, remainder = divmod(
        seconds,
        3600
    )

    minutes, seconds = divmod(
        remainder,
        60
    )

    return (
        f'{hours:02}:'
        if hours
        else ''
    ) + (
        f'{minutes:02}:'
        f'{seconds:02}'
    )


# ============================================================
# 3. MHR70 Skeleton 연결 정보
# ============================================================

BONES = [

    (0, 1),
    (0, 2),

    (1, 3),
    (2, 4),

    (5, 6),

    (5, 7),
    (7, 62),

    (6, 8),
    (8, 41),

    (5, 9),
    (6, 10),

    (9, 10),

    (9, 11),
    (11, 13),

    (10, 12),
    (12, 14),

    (13, 15),
    (13, 16),
    (13, 17),

    (14, 18),
    (14, 19),
    (14, 20),
]


# ============================================================
# 4. Project Path
# ============================================================

# 이 dashboard 파일이
#
# _Compose_SAM/
# └── 4_Dashboard_PyQt/
#     └── dashboard_v1_4.py
#
# 위치에 있다고 가정한다.

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


# [11/18 추가] 분석 단계 객체 (같은 폴더의 analysis_pipeline.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_pipeline import (                       # noqa: E402
    AnalysisContext,
    AnalysisRunner,
    AnalysisPlanDialog,
    default_stages,
    plan_problems,
    ReferenceVideoWindow,      # [11/18 추가] 홀드 선택 중 왼쪽 참고 영상
    split_screen,
    hold_pair_layout,
)


# ============================================================
# 5. 신체 지표 계산 모듈
# ============================================================

METRICS_DIR = (
    PROJECT_ROOT
    / '3_Motion_Algorithm'
    / 'climbing_feedback_math'
)


MODULE_CANDIDATES = (

    METRICS_DIR
    / 'climbing_feedback_math'
    / 'climbing_metrics.py',

    METRICS_DIR
    / 'climbing_metrics.py',
)


METRICS_MODULE_PATH = next(

    (
        path

        for path
        in MODULE_CANDIDATES

        if path.is_file()
    ),

    None
)


METRICS_LOAD_ERROR = ''

compute_frame = None

# v1.5: 접촉 기반 신체 분석 모듈은 별도 파일로만 추가한다.
PHYSICAL_MODULE_PATH = PROJECT_ROOT / '3_Motion_Algorithm' / 'physical_hold_usage' / 'physical_hold_usage.py'
PHYSICAL_LOAD_ERROR = ''
physical_usage = None
if PHYSICAL_MODULE_PATH.is_file():
    try:
        import importlib.util
        physical_spec = importlib.util.spec_from_file_location('compose_physical_hold_usage', PHYSICAL_MODULE_PATH)
        physical_usage = importlib.util.module_from_spec(physical_spec)
        sys.modules[physical_spec.name] = physical_usage
        physical_spec.loader.exec_module(physical_usage)
    except Exception as exc:
        PHYSICAL_LOAD_ERROR = f'접촉 기반 신체 모듈 로드 실패: {exc}'
else:
    PHYSICAL_LOAD_ERROR = 'physical_hold_usage.py가 없습니다.'


if METRICS_MODULE_PATH is None:

    METRICS_LOAD_ERROR = (

        'climbing_metrics.py가 없습니다. '

        '이 UI 파일을 프로젝트의 '

        '4_Dashboard_PyQt 폴더에 넣고 '

        '3_Motion_Algorithm 폴더를 유지하세요.'
    )


else:

    try:

        import importlib.util


        spec = (
            importlib.util.spec_from_file_location(

                'compose_climbing_metrics',

                METRICS_MODULE_PATH
            )
        )


        metrics_module = (
            importlib.util.module_from_spec(
                spec
            )
        )


        sys.modules[
            spec.name
        ] = metrics_module


        spec.loader.exec_module(
            metrics_module
        )


        compute_frame = (
            metrics_module.compute_frame
        )


    except Exception as exc:

        METRICS_LOAD_ERROR = (

            f'수식 모듈 로드 실패: '
            f'{exc}'
        )


# ============================================================
# 6. 오른쪽 분석 값
# ============================================================

METRIC_ROWS = {

    '관절 각도': [

        (
            '왼쪽 팔꿈치 각도',
            'left_elbow_deg'
        ),

        (
            '오른쪽 팔꿈치 각도',
            'right_elbow_deg'
        ),

        (
            '왼쪽 어깨-몸통 각도',
            'left_shoulder_deg'
        ),

        (
            '오른쪽 어깨-몸통 각도',
            'right_shoulder_deg'
        ),

        (
            '왼쪽 무릎 각도',
            'left_knee_deg'
        ),

        (
            '오른쪽 무릎 각도',
            'right_knee_deg'
        ),
    ],


    '신체 분석': [

        (
            '왼팔 뻗음 비율',
            'left_arm_extension_pct'
        ),

        (
            '오른팔 뻗음 비율',
            'right_arm_extension_pct'
        ),

        (
            '양팔 평균 뻗음 비율',
            'arm_extension_mean_pct'
        ),

        (
            '몸통 기울기 (오른쪽 +)',
            'body_lean_signed_deg'
        ),

        (
            '몸통 기울기 크기',
            'body_lean_abs_deg'
        ),
    ],


    '이동 분석': [],
}


# [11/17 추가, 아스트라 검토] 관절 지표(몸통 기울기 제외)의 계산 기준 요약 문구
def joint_basis_note(result):

    counts = result.get('basis_counts') or {}

    n3 = counts.get('3D', 0)

    n2 = counts.get('2D', 0)

    if n3 and not n2:

        return f'관절 각도 3D ({n3}개) · 몸통 기울기 2D · '

    if n3 and n2:

        return f'관절 각도 3D {n3}개 + 2D 대체 {n2}개 · 몸통 기울기 2D · '

    return '2D 투영값 · '


def calculate_metrics(points, points3d=None):   # [11/17 수정] points3d 추가

    if compute_frame is None:

        raise RuntimeError(
            METRICS_LOAD_ERROR
        )


    xy = [

        points.get(i)

        for i
        in range(70)
    ]


    return compute_frame(

        xy,

        layout='mhr70',

        coordinate_space='pixel',

        y_axis='down',

        confidence=None,

        # [11/17 추가] keypoint_3d 가 있으면 관절 각도·팔 뻗음은 3D 로 계산 (몸통 기울기는 2D)
        points3d=(
            [points3d.get(i) for i in range(70)]
            if points3d else None
        )
    )


# ============================================================
# 7. PoseData
# ============================================================

class PoseData:

    def __init__(
        self,
        meta,
        samples
    ):

        self.meta = meta

        self.samples = sorted(
            samples
        )

        self.times = [

            item[0]

            for item
            in self.samples
        ]


        self.tolerance = (

            float(
                meta['frame_stride']
            )

            / float(
                meta['source_fps']
            )

            / 2

            + 1e-6
        )


    def nearest(
        self,
        seconds
    ):

        if (
            not self.times
            or
            seconds is None
        ):

            return None


        i = bisect_left(

            self.times,

            seconds
        )


        candidates = [

            j

            for j
            in (
                i - 1,
                i
            )

            if (
                0
                <= j
                < len(
                    self.times
                )
            )
        ]


        j = min(

            candidates,

            key=lambda k:

                abs(
                    self.times[k]
                    - seconds
                )
        )


        if (

            abs(
                self.times[j]
                - seconds
            )

            <= self.tolerance
        ):

            return self.samples[j]


        return None


# ============================================================
# 8. SAM3D Body 분석 결과 로더
# ============================================================

def load_pose_data(
    folder,
    cancelled=lambda: False
):

    folder = Path(
        folder
    )


    if (
        folder.name
        == 'coordinates'
    ):

        folder = (
            folder.parent
        )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    with (

        folder
        / 'metadata.json'

    ).open(

        encoding='utf-8-sig'

    ) as stream:

        meta = json.load(
            stream
        )


    fps = float(
        meta['source_fps']
    )


    stride = int(
        meta['frame_stride']
    )


    if (

        not math.isfinite(
            fps
        )

        or fps <= 0

        or stride <= 0
    ):

        raise ValueError(

            'metadata의 FPS 또는 '
            'frame_stride가 올바르지 않습니다.'
        )


    # --------------------------------------------------------
    # Coordinate CSV
    # --------------------------------------------------------

    files = sorted(

        (
            folder
            / 'coordinates'
        ).glob(
            'frame_*.csv'
        )
    )


    if not files:

        raise ValueError(

            'coordinates 폴더에 '
            'frame_*.csv가 없습니다.'
        )


    samples = []

    samples3d = {}   # [11/17 추가] {표본 시각: {사람: {관절 번호: (x, y, z)}}}

    seen = set()

    point_count = 0


    for path in files:


        if cancelled():

            return None


        frame_index = int(

            path.stem
            .split('_')[-1]
        )


        sample_time = (

            frame_index
            / fps
        )


        people = {}

        people3d = {}   # [11/17 추가]


        with path.open(

            encoding='utf-8-sig',

            newline=''

        ) as stream:


            reader = csv.DictReader(
                stream
            )


            needed = {

                'data_type',

                'person_index',

                'point_index',

                'x',

                'y',

                'frame_index',

                'timestamp_s'
            }


            if not needed.issubset(

                reader.fieldnames
                or []

            ):

                raise ValueError(

                    f'{path.name}: '
                    f'CSV 열 형식이 다릅니다.'
                )


            for row in reader:


                # [11/17 추가] keypoint_3d 는 관절 각도 계산용으로 따로 모은다 (화면 그리기는 2D 그대로)
                if (
                    row['data_type']
                    == 'keypoint_3d'
                ):

                    # [11/17 수정, 아스트라 검토] 2D 행과 같은 검사: 프레임 번호·시간 불일치와 중복 관절은 파일 오류로 본다.
                    #   값 형식 오류도 2D 처럼 예외로 올린다 (전에는 조용히 건너뛰었다)
                    t3 = float(
                        row['timestamp_s']
                    )

                    if (
                        not math.isfinite(t3)
                        or abs(t3 - sample_time) > 0.5 / fps
                        or int(row['frame_index']) != frame_index
                    ):

                        raise ValueError(
                            f'{path.name}: '
                            f'프레임 번호와 시간이 '
                            f'일치하지 않습니다. (keypoint_3d)'
                        )

                    i3 = int(row['point_index'])

                    xyz3 = tuple(
                        float(row[c])
                        for c in ('x', 'y', 'z')
                    )

                    if (
                        0 <= i3 < 70
                        and all(math.isfinite(v) for v in xyz3)
                    ):

                        p3d = people3d.setdefault(
                            int(row['person_index']), {}
                        )

                        if i3 in p3d:

                            raise ValueError(
                                f'{path.name}: '
                                f'keypoint_3d 관절 번호 {i3} 중복'
                            )

                        p3d[i3] = xyz3

                    continue


                if (
                    row['data_type']
                    != 'keypoint_2d'
                ):

                    continue


                index = int(
                    row['point_index']
                )


                person = int(
                    row['person_index']
                )


                t = float(
                    row['timestamp_s']
                )


                if (

                    not math.isfinite(
                        t
                    )

                    or

                    abs(
                        t
                        - sample_time
                    )
                    > 0.5 / fps

                    or

                    int(
                        row['frame_index']
                    )
                    != frame_index
                ):

                    raise ValueError(

                        f'{path.name}: '
                        f'프레임 번호와 시간이 '
                        f'일치하지 않습니다.'
                    )


                xy = (

                    float(
                        row['x']
                    ),

                    float(
                        row['y']
                    )
                )


                if (

                    0 <= index < 70

                    and

                    all(

                        math.isfinite(
                            value
                        )

                        for value
                        in xy
                    )
                ):


                    points = (
                        people.setdefault(
                            person,
                            {}
                        )
                    )


                    if index in points:

                        raise ValueError(

                            f'{path.name}: '
                            f'중복 관절 좌표가 있습니다.'
                        )


                    points[
                        index
                    ] = xy


                    point_count += 1


        if sample_time in seen:

            raise ValueError(

                '중복된 프레임 시각이 있습니다.'
            )


        seen.add(
            sample_time
        )


        samples.append(

            (
                sample_time,
                people
            )
        )

        samples3d[sample_time] = people3d   # [11/17 추가]


    if not point_count:

        raise ValueError(

            '유효한 keypoint_2d '
            '좌표가 없습니다.'
        )


    data = PoseData(

        meta,

        samples
    )


    data.source_folder = (
        folder
    )

    data.points3d = samples3d   # [11/17 추가] update_metrics 에서 표본 시각으로 찾는다


    return data


# ============================================================
# 9. Pose Loader Thread
# ============================================================

class PoseLoader(QThread):

    loaded = pyqtSignal(
        object
    )

    failed = pyqtSignal(
        str
    )


    def __init__(
        self,
        folder,
        parent=None
    ):

        super().__init__(
            parent
        )

        self.folder = folder


    def run(self):

        try:

            result = load_pose_data(

                self.folder,

                self.isInterruptionRequested
            )


            if result is not None:

                self.loaded.emit(
                    result
                )


        except Exception as exc:

            self.failed.emit(
                str(exc)
            )


# ============================================================
# 10. VideoCanvas
# ============================================================

class VideoCanvas(QWidget):

    def __init__(
        self,
        analysis=False
    ):

        super().__init__()


        self.analysis = analysis


        self.show_skeleton = False

        self.show_mesh = False

        self.show_holdmap = False


        self.holdmap_image = QImage()

        self.holdmap_note = (
            '홀드맵 미연결'
        )


        self.mesh_image = QImage()

        self.mesh_note = (
            '메시 미연결'
        )


        self.people = {}


        self.overlay_note = (
            "좌표 데이터 미연결"
        )


        # [11/18 추가] Contact Overlay: 지금 접촉 중인 홀드 박스 (x1, y1, x2, y2, 손발 이름, 색)
        self.show_contact = False

        self.contact_boxes = []

        self.contact_note = '접촉 미연결'


        self.image = QImage()


        self.setMinimumSize(
            160,
            210
        )


        self.setSizePolicy(

            QSizePolicy.Policy.Expanding,

            QSizePolicy.Policy.Expanding
        )


    def set_image(
        self,
        image
    ):

        self.image = image

        self.update()


    def paintEvent(
        self,
        event
    ):

        painter = QPainter(
            self
        )


        painter.fillRect(

            self.rect(),

            QColor(
                '#0b1118'
            )
        )


        # --------------------------------------------------------
        # Video가 없는 경우
        # --------------------------------------------------------

        if self.image.isNull():

            painter.setPen(

                QColor(
                    '#92a4b8'
                )
            )


            if self.analysis:

                message = (

                    '분석 영상 표시 영역\n'

                    '영상 선택 후 '
                    '원본 프레임 표시'
                )

            else:

                message = (

                    '영상 불러오기를 눌러\n'

                    '클라이밍 영상을 선택하세요'
                )


            painter.drawText(

                self.rect(),

                Qt.AlignmentFlag.AlignCenter,

                message
            )


            return


        # --------------------------------------------------------
        # Video
        # --------------------------------------------------------

        size = (

            self.image
            .size()
            .scaled(

                self.size(),

                Qt.AspectRatioMode.KeepAspectRatio
            )
        )


        target = QRectF(

            (
                self.width()
                - size.width()
            )
            / 2,

            (
                self.height()
                - size.height()
            )
            / 2,

            size.width(),

            size.height()
        )


        painter.setRenderHint(

            QPainter.RenderHint.SmoothPixmapTransform
        )


        painter.drawImage(

            target,

            self.image
        )


        # --------------------------------------------------------
        # Analysis Overlay
        # --------------------------------------------------------

        if self.analysis:


            # ----------------------------------------------------
            # Hold Map
            # ----------------------------------------------------

            if (

                self.show_holdmap

                and

                not self.holdmap_image.isNull()
            ):

                painter.drawImage(

                    target,

                    self.holdmap_image
                )


            # ----------------------------------------------------
            # Mesh
            # ----------------------------------------------------

            if (

                self.show_mesh

                and

                not self.mesh_image.isNull()
            ):

                painter.drawImage(

                    target,

                    self.mesh_image
                )


            # ----------------------------------------------------
            # Skeleton
            # ----------------------------------------------------

            if self.show_skeleton:


                painter.save()


                painter.setClipRect(
                    target
                )


                painter.setRenderHint(

                    QPainter.RenderHint.Antialiasing
                )


                sx = (

                    target.width()

                    / self.image.width()
                )


                sy = (

                    target.height()

                    / self.image.height()
                )


                def mapped(point):

                    return QPointF(

                        target.left()
                        + point[0]
                        * sx,

                        target.top()
                        + point[1]
                        * sy
                    )


                for points in (

                    self.people.values()

                ):


                    painter.setPen(

                        QPen(

                            QColor(
                                '#42e5d0'
                            ),

                            2.5
                        )
                    )


                    for (
                        a,
                        b
                    ) in BONES:


                        if (

                            a in points

                            and

                            b in points
                        ):

                            painter.drawLine(

                                mapped(
                                    points[a]
                                ),

                                mapped(
                                    points[b]
                                )
                            )


                    painter.setPen(

                        QPen(

                            QColor(
                                '#13212c'
                            ),

                            1
                        )
                    )


                    painter.setBrush(

                        QColor(
                            '#ffcf66'
                        )
                    )


                    joints = {

                        joint

                        for bone
                        in BONES

                        for joint
                        in bone
                    }


                    for index in joints:


                        if index in points:

                            painter.drawEllipse(

                                mapped(
                                    points[index]
                                ),

                                3.5,

                                3.5
                            )


                painter.restore()


            # ----------------------------------------------------
            # [11/18 추가] Contact: 접촉 중인 홀드에 테두리와 손발 이름
            # ----------------------------------------------------

            if self.show_contact and self.contact_boxes:

                painter.save()

                painter.setClipRect(target)

                painter.setRenderHint(QPainter.RenderHint.Antialiasing)

                sx = target.width() / self.image.width()

                sy = target.height() / self.image.height()

                for (x1, y1, x2, y2, label, color) in self.contact_boxes:

                    box = QRectF(target.left() + x1 * sx, target.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy).adjusted(-4, -4, 4, 4)

                    painter.setPen(QPen(QColor(color), 2.5))

                    painter.setBrush(Qt.BrushStyle.NoBrush)

                    painter.drawRoundedRect(box, 4, 4)

                    tag_width = painter.fontMetrics().horizontalAdvance(label) + 10

                    tag = QRectF(box.left(), box.top() - 17, tag_width, 16)

                    painter.fillRect(tag, QColor(color))

                    painter.setPen(QColor('#0b1118'))

                    painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)

                painter.restore()


            # ----------------------------------------------------
            # 상태
            # ----------------------------------------------------

            if self.show_skeleton:

                note = (
                    self.overlay_note
                )

            else:

                note = (
                    '스켈레톤 표시 꺼짐'
                )


            if self.show_holdmap:

                note += (

                    ' · '
                    + self.holdmap_note
                )


            if self.show_mesh:

                note += (

                    ' · '
                    + self.mesh_note
                )


            # [11/18 추가]
            if self.show_contact:

                note += (' · ' + self.contact_note)


            width = min(

                self.width()
                - 20,

                painter
                .fontMetrics()
                .horizontalAdvance(
                    note
                )
                + 16
            )


            painter.fillRect(

                10,
                10,
                width,
                28,

                QColor(
                    13,
                    24,
                    38,
                    220
                )
            )


            painter.setPen(

                QColor(
                    '#dce5ef'
                )
            )


            painter.drawText(

                QRectF(

                    18,
                    10,
                    width - 16,
                    28
                ),

                Qt.AlignmentFlag.AlignVCenter,

                painter
                .fontMetrics()
                .elidedText(

                    note,

                    Qt.TextElideMode.ElideRight,

                    int(
                        width - 16
                    )
                )
            )


# ============================================================
# [11/18 추가] 접촉 판정 결과 읽기
#   2_Hold_Usage/_2_Learned/learned_contact.py 출력 (hold_usage_prediction_learned.json).
#   없으면 기준선 출력(hold_usage_prediction.json)을 읽는다. 두 파일은 events 구조가 같다.
# ============================================================

CONTACT_LIMBS = ('LH', 'RH', 'LF', 'RF')

CONTACT_FILES = ('hold_usage_prediction_learned.json', 'hold_usage_prediction.json')

CONTACT_COLORS = {'hand': '#42e5d0', 'foot': '#ffb454'}


def find_contact_file(output_dir):
    """output/<영상> -> 접촉 결과 파일 경로 (학습 판정 우선) 또는 None"""
    if output_dir is None:
        return None
    folder = Path(output_dir) / 'hold_usage'
    for name in CONTACT_FILES:
        path = folder / name
        if path.is_file():
            return path
    return None


def load_contact_data(path):
    """접촉 결과 json -> dict(fps, n_frames, method, events{limb: [(start_frame, end_frame, hold_id)]}, starts{limb: [...]})"""
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    fps = float(d.get('fps') or 0)
    if fps <= 0:
        raise ValueError('fps 가 없습니다')
    events = {limb: [] for limb in CONTACT_LIMBS}
    for e in d.get('events', []):
        limb = str(e.get('limb', '')).upper()
        if limb not in events:
            continue
        start, end = int(e['start_frame']), int(e['end_frame'])
        if end < start:
            continue
        events[limb].append((start, end, str(e.get('hold_id'))))
    for limb in events:
        events[limb].sort()
    return dict(path=Path(path), fps=fps, n_frames=int(d.get('frame_count') or 0), method=str(d.get('method', '')),
                pose_stride=d.get('pose_frame_stride'), events=events,
                starts={limb: [x[0] for x in v] for limb, v in events.items()})


def contact_at(data, seconds):
    """재생 시각(초) -> {limb: (hold_id, 시작 초, 끝 초) 또는 None}"""
    frame = int(round(seconds * data['fps']))
    out = {}
    for limb in CONTACT_LIMBS:
        i = bisect_right(data['starts'][limb], frame) - 1
        hit = None
        if i >= 0:
            start, end, hold_id = data['events'][limb][i]
            if start <= frame <= end:
                hit = (hold_id, start / data['fps'], (end + 1) / data['fps'])
        out[limb] = hit
    return out


def load_hold_boxes(holdmap_json):
    """hold_map.json -> {hold_id: (x1, y1, x2, y2)} (원본 영상 픽셀)"""
    try:
        with open(holdmap_json, encoding='utf-8') as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    boxes = {}
    for h in d.get('holds', []):
        try:
            x1, y1, x2, y2 = [float(v) for v in h['bbox'][:4]]
        except (KeyError, TypeError, ValueError):
            continue
        boxes[str(h.get('id'))] = (x1, y1, x2, y2)
    return boxes


# ============================================================
# 11. Contact Timeline
# ============================================================

# [11/18 추가] 재생 바를 클릭하면 한 칸씩이 아니라 클릭한 위치로 바로 이동
class JumpSliderStyle(QProxyStyle):

    def styleHint(self, hint, option=None, widget=None, returnData=None):

        if hint == QStyle.StyleHint.SH_Slider_AbsoluteSetButtons:

            return Qt.MouseButton.LeftButton.value

        return super().styleHint(hint, option, widget, returnData)


class ContactTimeline(QWidget):

    # [11/18 추가] 타임라인을 클릭·드래그하면 그 시각(ms)으로 이동 요청
    seek_requested = pyqtSignal(int)


    def __init__(self):

        super().__init__()


        self.duration = 0

        self.position = 0


        # [11/18 추가] 접촉 이벤트 {limb: [(start_frame, end_frame, hold_id)]}, 결과 fps
        self.events = {}

        self.fps = 0.0


        self.setMinimumHeight(
            135
        )


        # [11/18 추가] 클릭 이동 안내
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.setToolTip('클릭하거나 드래그하면 그 위치로 영상이 이동합니다.')


    # [11/18 추가] 클릭한 x 좌표 -> 영상 시각(ms). paintEvent 와 같은 좌우 여백(left 72, right 18)
    def x_to_ms(self, x):

        left = 72

        right = max(73, self.width() - 18)

        ratio = min(1.0, max(0.0, (x - left) / (right - left)))

        return int(round(ratio * self.duration))


    # [11/18 추가]
    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton and self.duration > 0:

            self.seek_requested.emit(self.x_to_ms(event.position().x()))


    # [11/18 추가]
    def mouseMoveEvent(self, event):

        if (event.buttons() & Qt.MouseButton.LeftButton) and self.duration > 0:

            self.seek_requested.emit(self.x_to_ms(event.position().x()))


    # [11/18 추가]
    def set_contacts(self, events, fps):

        self.events = events or {}

        self.fps = float(fps or 0)

        self.update()


    def paintEvent(
        self,
        event
    ):

        painter = QPainter(
            self
        )


        painter.fillRect(

            self.rect(),

            QColor(
                '#141c26'
            )
        )


        left = 72


        right = max(

            73,

            self.width()
            - 18
        )


        for (
            row,
            name
        ) in enumerate(

            (
                'LH 왼손',
                'RH 오른손',
                'LF 왼발',
                'RF 오른발'
            )
        ):


            y = (

                17
                + row
                * 25
            )


            painter.setPen(

                QColor(
                    '#a1b0c1'
                )
            )


            painter.drawText(

                6,

                y + 5,

                name
            )


            painter.setPen(

                QColor(
                    '#2d3948'
                )
            )


            painter.drawLine(

                left,

                y,

                right,

                y
            )


        # [11/18 추가] 접촉 이벤트 막대: 손 = 청록, 발 = 주황, 막대 안 글자 = 홀드 ID
        total = self.duration / 1000 if self.duration > 0 else 0

        if self.events and self.fps > 0 and total > 0:

            painter.save()

            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            for row, limb in enumerate(CONTACT_LIMBS):

                y = 17 + row * 25

                color = QColor(CONTACT_COLORS['hand' if limb[1] == 'H' else 'foot'])

                for (start, end, hold_id) in self.events.get(limb, []):

                    x1 = left + (right - left) * min(1.0, start / self.fps / total)

                    x2 = left + (right - left) * min(1.0, (end + 1) / self.fps / total)

                    if x2 <= x1:
                        continue

                    bar = QRectF(x1, y - 7, max(2.0, x2 - x1 - 1), 14)

                    painter.setPen(Qt.PenStyle.NoPen)

                    painter.setBrush(color)

                    painter.drawRoundedRect(bar, 3, 3)

                    if bar.width() >= painter.fontMetrics().horizontalAdvance(hold_id) + 6:

                        painter.setPen(QColor('#0b1118'))

                        painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, hold_id)

            painter.restore()


        painter.setPen(

            QColor(
                '#94a5b7'
            )
        )


        painter.drawText(

            left,

            126,

            '00:00'
        )


        painter.drawText(

            QRectF(

                right - 75,

                111,

                75,

                22
            ),

            Qt.AlignmentFlag.AlignRight,

            timestamp(
                self.duration
            )
        )


        if self.duration > 0:


            x = int(

                left

                + (
                    right
                    - left
                )

                * min(

                    1,

                    max(

                        0,

                        self.position
                        / self.duration
                    )
                )
            )


            painter.setPen(

                QColor(
                    '#5c9fff'
                )
            )


            painter.drawLine(

                x,

                4,

                x,

                104
            )


# ============================================================
# 12. Dashboard
# ============================================================

class UpperLowerHeatmap(QWidget):
    """좁은 분석 패널에서도 읽히는 상체/하체 시간대 요약."""
    ROWS = (('upper', '상체', '#e95b76'), ('lower', '하체', '#4fc486'))
    def __init__(self, parent=None):
        super().__init__(parent); self.values = {}; self.setFixedHeight(92)
    def set_values(self, upper, lower):
        self.values = {'upper': upper or [], 'lower': lower or []}; self.update()
    @staticmethod
    def _compact(values, columns=12):
        """24개 분석 bin을 UI에서는 12개로 묶어 글자/셀 겹침을 피한다."""
        if not values: return []
        step = len(values) / columns; result = []
        for index in range(columns):
            begin, end = round(index * step), round((index + 1) * step)
            chunk = values[begin:max(begin + 1, end)]
            result.append(sum(chunk) / len(chunk))
        return result
    def paintEvent(self, event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w,h=self.width(),self.height(); left, top, right=39, 22, 43
        plot_w=max(10, w-left-right)
        p.setPen(QColor('#8295aa')); p.drawText(left,14,'처음'); p.drawText(left+plot_w-18,14,'끝')
        row_h=29
        for r,(key,label,color) in enumerate(self.ROWS):
            y=top+r*row_h; p.setPen(QColor('#dce5ef')); p.drawText(3,y+18,label)
            vals=self._compact(self.values.get(key,[])); n=max(1,len(vals)); cw=plot_w/n
            base=QColor(color)
            for i,value in enumerate(vals):
                strength=max(0.18,min(1.0,float(value)/100.0)); shade=QColor(base); shade.setAlphaF(strength)
                p.setPen(Qt.PenStyle.NoPen); p.setBrush(shade)
                p.drawRoundedRect(QRectF(left+i*cw+1,y,cw-2,row_h-6),2,2)
            raw=self.values.get(key,[]); mean=sum(raw)/len(raw) if raw else 0.0
            p.setPen(QColor(color)); p.drawText(left+plot_w+5,y+18,f'{mean:.0f}%')


class Dashboard(QMainWindow):

    def __init__(self):

        super().__init__()


        # --------------------------------------------------------
        # Window
        # --------------------------------------------------------

        self.setWindowTitle(

            'COMPOSE | 클라이밍 영상 분석'
        )


        self.resize(

            1360,

            820
        )


        self.setMinimumSize(

            1020,

            700
        )


        # --------------------------------------------------------
        # Viewer 상태
        # --------------------------------------------------------

        self.frame_timestamp_ms = None


        self.pose_data = None


        self.mesh_folder = None

        self.holdmap_path = None


        # [11/18 추가] 접촉 판정 결과
        self.contact_data = None

        self.hold_boxes = {}


        self.mesh_cache = (
            OrderedDict()
        )


        self.pose_loader = None


        self.close_pending = False


        self.was_playing = False


        self.seeking = False


        # --------------------------------------------------------
        # v1.4 분석 파이프라인 상태
        # --------------------------------------------------------

        self.video_path = None

        self.video_name = None

        self.video_stem = None


        # [11/18 수정] 분석 상태는 실행기(AnalysisRunner)가 가진다. analysis_running 은 아래 property
        self.analysis_runner = AnalysisRunner(self)

        self.analysis_runner.before_stage = self.confirm_analysis_stage

        self.analysis_runner.log.connect(self.append_analysis_log)

        self.analysis_runner.stage_started.connect(self.analysis_stage_started)

        self.analysis_runner.stage_finished.connect(self.analysis_stage_finished)

        self.analysis_runner.failed.connect(self.analysis_failed)

        self.analysis_runner.finished.connect(self.analysis_finished_successfully)

        self.analysis_runner.stopped.connect(self.analysis_stopped)


        self.loading_dialog = None


        # --------------------------------------------------------
        # Player
        # --------------------------------------------------------

        self.player = QMediaPlayer(
            self
        )


        self.audio = QAudioOutput(
            self
        )


        self.audio.setVolume(
            0.5
        )


        self.player.setAudioOutput(
            self.audio
        )


        self.sink = QVideoSink(
            self
        )


        self.player.setVideoSink(
            self.sink
        )


        # ========================================================
        # UI
        # ========================================================

        root = QWidget()

        root.setObjectName(
            'root'
        )


        self.setCentralWidget(
            root
        )


        outer = QVBoxLayout(
            root
        )


        outer.setContentsMargins(

            16,
            14,
            16,
            12
        )


        outer.setSpacing(
            12
        )


        # --------------------------------------------------------
        # Header
        # --------------------------------------------------------

        header = QHBoxLayout()


        header.addWidget(

            text(
                'COMPOSE',
                'brand'
            )
        )


        header.addWidget(

            text(
                '클라이밍 영상 분석 시스템',
                'muted'
            )
        )


        header.addStretch()


        header.addWidget(

            text(

                'Mesh + Skeleton + 수식 모듈',

                'badge'
            )
        )


        outer.addLayout(
            header
        )


        # ========================================================
        # Toolbar
        # ========================================================

        toolbar = QHBoxLayout()


        # 영상 불러오기
        self.open_button = QPushButton(

            '영상 불러오기'
        )


        self.open_button.setObjectName(

            'primary'
        )


        toolbar.addWidget(

            self.open_button
        )


        # 좌표 불러오기
        self.pose_button = QPushButton(

            '좌표 폴더 불러오기'
        )


        self.pose_button.setEnabled(

            False
        )


        toolbar.addWidget(

            self.pose_button
        )


        # 분석 시작
        self.analysis_button = QPushButton(

            '분석 시작'
        )


        self.analysis_button.setEnabled(

            False
        )


        toolbar.addWidget(

            self.analysis_button
        )


        # 분석 중지
        self.stop_analysis_button = QPushButton(

            '분석 중지'
        )


        self.stop_analysis_button.setEnabled(

            False
        )


        toolbar.addWidget(

            self.stop_analysis_button
        )


        # 결과 내보내기
        self.export_button = QPushButton(

            '결과 내보내기'
        )


        self.export_button.setEnabled(

            False
        )


        self.export_button.setToolTip(

            '결과 내보내기는 '
            '아직 연결되지 않았습니다.'
        )


        toolbar.addWidget(

            self.export_button
        )


        toolbar.addStretch()


        help_button = QPushButton(

            '도움말'
        )


        help_button.clicked.connect(

            self.show_help
        )


        toolbar.addWidget(

            help_button
        )


        outer.addLayout(
            toolbar
        )


        # ========================================================
        # Body
        # ========================================================

        body = QHBoxLayout()


        body.setSpacing(
            12
        )


        left = QVBoxLayout()


        left.setSpacing(
            12
        )


        # ========================================================
        # Video
        # ========================================================

        videos = QHBoxLayout()


        videos.setSpacing(
            10
        )


        self.original = VideoCanvas()


        self.overlay = VideoCanvas(

            analysis=True
        )


        for (
            title,
            canvas
        ) in (

            (
                '원본 영상',
                self.original
            ),

            (
                '분석 영상 · Overlay View',
                self.overlay
            ),
        ):


            box, layout = panel(
                title
            )


            layout.addWidget(

                canvas,

                1
            )


            videos.addWidget(

                box,

                1
            )


        left.addLayout(

            videos,

            1
        )


        # ========================================================
        # Video Control
        # ========================================================

        controls = QHBoxLayout()


        self.begin_button = QPushButton(

            '처음'
        )


        self.play_button = QPushButton(

            '재생'
        )


        self.slider = QSlider(

            Qt.Orientation.Horizontal
        )


        # [11/18 추가] 재생 바 클릭 위치로 바로 이동
        self.slider.setStyle(JumpSliderStyle(self.slider.style()))


        self.slider.setRange(

            0,

            0
        )


        self.clock = text(

            '00:00 / 00:00',

            'muted'
        )


        self.speed = QComboBox()


        self.speed.addItems(

            [
                '0.5x',
                '1.0x',
                '1.5x',
                '2.0x'
            ]
        )


        self.speed.setCurrentIndex(
            1
        )


        self.mute = QPushButton(

            '음소거'
        )


        self.mute.setCheckable(

            True
        )


        for widget in (

            self.begin_button,

            self.play_button,

            self.slider,

            self.clock,

            self.speed,

            self.mute

        ):


            controls.addWidget(

                widget,

                (
                    1
                    if widget
                    is self.slider

                    else 0
                )
            )


        self.play_button.setEnabled(

            False
        )


        self.begin_button.setEnabled(

            False
        )


        self.slider.setEnabled(

            False
        )


        left.addLayout(
            controls
        )


        # ========================================================
        # Bottom
        #
        # Timeline + Terminal
        # ========================================================

        bottom = QHBoxLayout()


        # --------------------------------------------------------
        # Contact Timeline
        # --------------------------------------------------------

        (
            timeline_box,
            timeline_layout

        ) = panel(

            '접촉 이벤트 타임라인'
        )


        self.timeline = ContactTimeline()


        timeline_layout.addWidget(

            self.timeline
        )


        # [11/18 수정] 안내 문구를 저장해 접촉 결과 연결 시 바꾼다
        self.timeline_note = text(

            '접촉 데이터 없음 · '
            '파란 선은 영상 재생 위치',

            'muted'
        )

        timeline_layout.addWidget(

            self.timeline_note
        )


        bottom.addWidget(

            timeline_box,

            3
        )


        # --------------------------------------------------------
        # Analysis Terminal
        # --------------------------------------------------------

        (
            terminal_box,
            terminal_layout

        ) = panel(

            '현재 분석 상황 · Terminal'
        )


        self.analysis_terminal = (
            QPlainTextEdit()
        )


        self.analysis_terminal.setObjectName(

            'analysisTerminal'
        )


        self.analysis_terminal.setReadOnly(

            True
        )


        self.analysis_terminal.setMinimumHeight(

            150
        )


        self.analysis_terminal.setPlainText(

            '[COMPOSE] 분석 대기 중\n'

            '영상을 불러온 뒤 '
            '"분석 시작"을 눌러주세요.'
        )


        terminal_layout.addWidget(

            self.analysis_terminal,

            1
        )


        bottom.addWidget(

            terminal_box,

            2
        )


        left.addLayout(
            bottom
        )


        body.addLayout(

            left,

            1
        )


        # ========================================================
        # Right Side
        # ========================================================

        side = QWidget()


        side.setFixedWidth(
            306
        )


        side_layout = QVBoxLayout(
            side
        )


        side_layout.setContentsMargins(

            0,
            0,
            0,
            0
        )


        side_layout.setSpacing(
            12
        )


        # --------------------------------------------------------
        # Overlay Options
        # --------------------------------------------------------

        (
            options_box,
            options_layout

        ) = panel(

            '표시 옵션 · Overlay Options'
        )


        option_names = (

            '3D Mesh · 신체 메시',

            '2D Skeleton · 스켈레톤',

            'Hold Map · 홀드 맵',

            'Contact · 접촉 추정',

            'Trajectory · 이동 궤적',

            '분석 값 · 관절 각도 등'
        )


        for title in option_names:


            check = QCheckBox(
                title
            )


            check.setEnabled(
                False
            )


            check.setToolTip(

                '해당 분석 데이터가 '
                '연결되면 활성화됩니다.'
            )


            if title.startswith(
                '3D Mesh'
            ):


                self.mesh_check = check


                check.toggled.connect(

                    self.toggle_mesh
                )


                check.setToolTip(

                    '저장된 투명 메시 PNG를 '
                    '원본 시점에 겹칩니다.'
                )


            if title.startswith(
                '2D Skeleton'
            ):


                self.skeleton_check = check


                check.toggled.connect(

                    self.toggle_skeleton
                )


            if title.startswith(
                'Hold Map'
            ):


                self.holdmap_check = check


                check.toggled.connect(

                    self.toggle_holdmap
                )


                check.setToolTip(

                    'output/<영상이름>/holdmap/'
                    'segmentation_layer.png를 '
                    '분석 영상에 겹칩니다.'
                )


            # [11/18 추가] Contact: 접촉 판정 결과가 있으면 활성화
            if title.startswith(
                'Contact'
            ):

                self.contact_check = check

                check.toggled.connect(

                    self.toggle_contact
                )

                check.setToolTip(

                    'output/<영상이름>/hold_usage/'
                    'hold_usage_prediction_learned.json의 '
                    '접촉 홀드를 분석 영상에 표시합니다.'
                )


            options_layout.addWidget(
                check
            )


        options_layout.addWidget(

            text(

                '분석 결과 연결 후 '
                '홀드맵·메시·스켈레톤 활성화',

                'muted'
            )
        )


        side_layout.addWidget(
            options_box
        )


        # --------------------------------------------------------
        # Contact Status
        # --------------------------------------------------------

        (
            contacts_box,
            contacts_layout

        ) = panel(

            '현재 접촉 추정 상태'
        )


        grid = QGridLayout()


        # [11/18 추가] 손발별 라벨을 저장해 재생 위치에 따라 바꾼다
        self.contact_hold_labels = {}

        self.contact_state_labels = {}


        for (
            row,
            title
        ) in enumerate(

            (
                '왼손 (LH)',
                '오른손 (RH)',
                '왼발 (LF)',
                '오른발 (RF)'
            )
        ):


            grid.addWidget(

                text(title),

                row,

                0
            )


            # [11/18 수정] 라벨 저장
            hold_label = text('—', 'muted')

            state_label = text('분석 전', 'muted')

            self.contact_hold_labels[CONTACT_LIMBS[row]] = hold_label

            self.contact_state_labels[CONTACT_LIMBS[row]] = state_label


            grid.addWidget(

                hold_label,

                row,

                1
            )


            grid.addWidget(

                state_label,   # [11/18 수정]

                row,

                2
            )


        contacts_layout.addLayout(
            grid
        )


        side_layout.addWidget(
            contacts_box
        )


        # --------------------------------------------------------
        # Metrics
        # --------------------------------------------------------

        (
            values_box,
            values_layout

        ) = panel(

            '분석 값'
        )


        self.tabs = QTabWidget()


        self.metric_labels = {}


        self.metric_notes = []


        for (
            name,
            rows
        ) in METRIC_ROWS.items():


            page = QWidget()


            page_layout = QVBoxLayout(
                page
            )


            for (
                title,
                key
            ) in rows:


                line = QHBoxLayout()


                title_label = text(
                    title
                )


                title_label.setWordWrap(
                    True
                )


                line.addWidget(

                    title_label,

                    1
                )


                value_label = text(

                    '—',

                    'muted'
                )


                self.metric_labels[
                    key
                ] = value_label


                line.addWidget(
                    value_label
                )


                page_layout.addLayout(
                    line
                )

            # v1.5: 포즈 표본 간의 변화량. 힘/기술 판정이 아니라 재생 중 복기용 이동 지표다.
            if name == '이동 분석':
                self.motion_labels = {}
                for title, key in (
                    ('상승 속도 (화면 위 +)', 'ascent_px_s'),
                    ('COM 이동 속도 (화면)', 'com_speed_px_s'),
                    ('COM 이동 속도 (3D)', 'com_speed_3d_s'),
                    ('왼손 / 오른손 속도', 'hand_speed_px_s'),
                    ('왼발 / 오른발 속도', 'foot_speed_px_s'),
                    ('직전 표본 이후 접촉 전환', 'contact_changes'),
                    ('손 / 발 좌우 지지 차이', 'support_asymmetry'),
                    ('접촉 전환 · 분당', 'transition_rate'),
                    ('COM 저속 구간 비율', 'still_ratio'),
                    ('최장 저속 구간', 'longest_still_s'),
                ):
                    line = QHBoxLayout(); line.addWidget(text(title), 1)
                    value = text('—', 'muted'); self.motion_labels[key] = value
                    line.addWidget(value); page_layout.addLayout(line)


            page_layout.addStretch()


            if rows or name == '이동 분석':

                note = text(

                    ('이동 지표 · 포즈 표본 간 변화량 · 좌표를 불러오세요.' if name == '이동 분석' else
                     '신체 지표 모듈 · 좌표를 불러오세요.'),

                    'muted'
                )

            else:

                note = text(

                    '이동 지표는 현재 '
                    '수식 모듈에 없습니다.',

                    'muted'
                )


            note.setWordWrap(
                True
            )


            if rows and name != '이동 분석':

                self.metric_notes.append(
                    note
                )


            page_layout.addWidget(
                note
            )


            self.tabs.addTab(page, {'신체 분석': '신체', '이동 분석': '이동'}.get(name, name))


        # v1.5: 현재 시점의 접촉 기반 신체 지표. 힘 센서 값이 아닌 상대 proxy임을 UI에 고정한다.
        physical_page = QWidget()
        physical_layout = QVBoxLayout(physical_page)
        self.physical_labels = {}
        mass_line = QHBoxLayout(); mass_line.addWidget(text('참조 체중', None), 1)
        self.body_mass_spin = QDoubleSpinBox(); self.body_mass_spin.setRange(30.0, 200.0); self.body_mass_spin.setDecimals(1)
        self.body_mass_spin.setSingleStep(0.5); self.body_mass_spin.setSuffix(' kg'); self.body_mass_spin.setValue(70.0)
        self.body_mass_spin.setToolTip('현재 상대 앵커 필요도는 체중으로 정규화하므로 비율에 영향을 주지 않습니다.')
        self.body_mass_spin.valueChanged.connect(self.body_mass_changed); mass_line.addWidget(self.body_mass_spin)
        physical_layout.addLayout(mass_line)
        for title, key in (
            ('손 앵커 필요도', 'hand_support_pct'),
            ('발 앵커 필요도', 'foot_support_pct'),
            ('왼손 / 오른손', 'hands'),
            ('왼발 / 오른발', 'feet'),
            ('지지점 수', 'contact_count'),
            ('COM 지지 다각형 내부', 'inside'),
            ('가장 가까운 변까지', 'margin'),
        ):
            line = QHBoxLayout(); line.addWidget(text(title), 1)
            value = text('—', 'muted'); self.physical_labels[key] = value
            line.addWidget(value); physical_layout.addLayout(line)
        self.physical_note = text('접촉 확정 앵커와 COM의 2D 정적 평형 기반 상대 필요도입니다. 실제 힘/안전 판정이 아닙니다.', 'muted')
        self.physical_note.setWordWrap(True); physical_layout.addWidget(self.physical_note); physical_layout.addStretch()
        self.tabs.addTab(physical_page, '접촉')

        # 분석 패널 높이가 작아도 모든 고상체 의존 구간을 볼 수 있도록 탭 내부만 세로 스크롤한다.
        heatmap_content = QWidget(); heatmap_layout = QVBoxLayout(heatmap_content)
        heatmap_layout.setContentsMargins(10, 10, 10, 10); heatmap_layout.setSpacing(7)
        heatmap_title = text('상체·하체 앵커 필요도', 'heading'); heatmap_layout.addWidget(heatmap_title)
        self.physical_heatmap_widget = UpperLowerHeatmap(); heatmap_layout.addWidget(self.physical_heatmap_widget)
        self.physical_heatmap = text('색이 진할수록 해당 시간대의 상대 균형 기여도가 큽니다.', 'muted')
        self.physical_heatmap.setWordWrap(True); heatmap_layout.addWidget(self.physical_heatmap)
        heatmap_layout.addWidget(text('상체 의존 구간', 'heading'))
        self.upper_interval_layout = QVBoxLayout(); self.upper_interval_layout.setSpacing(4); heatmap_layout.addLayout(self.upper_interval_layout)
        heatmap_note = text('접촉 확정 앵커만 사용한 2D 정적 평형 추정치입니다.', 'muted')
        heatmap_note.setWordWrap(True); heatmap_layout.addWidget(heatmap_note); heatmap_layout.addStretch()
        heatmap_page = QScrollArea(); heatmap_page.setWidgetResizable(True)
        heatmap_page.setFrameShape(QFrame.Shape.NoFrame)
        heatmap_page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        heatmap_page.setWidget(heatmap_content)
        self.tabs.addTab(heatmap_page, '의존')


        if compute_frame is not None:

            module_note = text(

                '수식 모듈 연결 완료',

                'muted'
            )

        else:

            module_note = text(

                '수식 모듈 연결 실패',

                'muted'
            )


        module_note.setToolTip(

            str(
                METRICS_MODULE_PATH
            )

            if compute_frame is not None

            else METRICS_LOAD_ERROR
        )


        values_layout.addWidget(
            module_note
        )


        values_layout.addWidget(
            self.tabs
        )


        side_layout.addWidget(

            values_box,

            1
        )


        body.addWidget(
            side
        )


        outer.addLayout(

            body,

            1
        )


        # --------------------------------------------------------
        # Status
        # --------------------------------------------------------

        self.status = text(

            '영상을 선택하세요.',

            'muted'
        )


        self.status.setWordWrap(
            True
        )


        outer.addWidget(
            self.status
        )


        # ========================================================
        # Signal
        # ========================================================

        self.pose_button.clicked.connect(

            self.open_pose_folder
        )


        self.open_button.clicked.connect(

            self.open_video
        )


        self.analysis_button.clicked.connect(

            self.start_analysis
        )


        self.stop_analysis_button.clicked.connect(

            self.stop_analysis
        )


        self.play_button.clicked.connect(

            self.toggle_play
        )


        self.begin_button.clicked.connect(

            lambda:

            self.player.setPosition(
                0
            )
        )


        self.speed.currentTextChanged.connect(

            lambda value:

            self.player.setPlaybackRate(

                float(
                    value[:-1]
                )
            )
        )


        self.mute.toggled.connect(

            self.audio.setMuted
        )


        self.mute.toggled.connect(

            lambda muted:

            self.mute.setText(

                '소리 켜기'

                if muted

                else '음소거'
            )
        )


        self.slider.sliderPressed.connect(

            self.begin_seek
        )


        self.slider.sliderReleased.connect(

            self.end_seek
        )


        self.slider.sliderMoved.connect(

            self.preview_position
        )


        self.slider.valueChanged.connect(

            self.slider_changed
        )


        # [11/18 추가] 타임라인 클릭 -> 영상 이동
        self.timeline.seek_requested.connect(

            self.seek_from_timeline
        )


        self.player.positionChanged.connect(

            self.position_changed
        )


        self.player.durationChanged.connect(

            self.duration_changed
        )


        self.player.seekableChanged.connect(

            self.set_seekable
        )


        self.player.playbackStateChanged.connect(

            self.playback_changed
        )


        self.player.mediaStatusChanged.connect(

            self.media_status_changed
        )


        self.player.errorOccurred.connect(

            self.media_error
        )


        self.sink.videoFrameChanged.connect(

            self.receive_frame
        )


    # ========================================================
    # 13. Analysis Terminal
    # ========================================================

    def append_analysis_log(
        self,
        message
    ):

        if message is None:

            return


        message = (

            str(message)

            .replace(
                '\r\n',
                '\n'
            )

            .replace(
                '\r',
                '\n'
            )
        )


        if not message:

            return


        cursor = (

            self.analysis_terminal
            .textCursor()
        )


        cursor.movePosition(

            cursor.MoveOperation.End
        )


        cursor.insertText(
            message
        )


        if not message.endswith(
            '\n'
        ):

            cursor.insertText(
                '\n'
            )


        self.analysis_terminal.setTextCursor(

            cursor
        )


        self.analysis_terminal.ensureCursorVisible()


    # ========================================================
    # 14. Script 경로 찾기
    # ========================================================

    def resolve_script(
        self,
        *relative_candidates
    ):

        for relative in relative_candidates:


            path = (

                PROJECT_ROOT

                / relative
            )


            if path.is_file():

                return path


        return (

            PROJECT_ROOT

            / relative_candidates[0]
        )


    # ========================================================
    # 15. 분석 Pipeline 생성
    # ========================================================

    def build_analysis_stages(self):
        """[11/18 수정] 단계 객체 목록. 실행 명령은 v1.4 와 같다 (analysis_pipeline.py 의 각 Stage 클래스)"""

        if self.video_path is None:

            return []

        # [11/18 수정] 홀드 창 위치는 그 단계 직전(confirm_analysis_stage)에 기준 프레임 크기를 보고 정한다
        return default_stages()


    # [11/18 추가] 화면 가운데 80% 영역을 (참고 영상 1/3, 홀드 창 2/3) 으로 나눔
    def stage_window_layout(self, fill=0.8):

        screen = self.screen() or QApplication.primaryScreen()

        g = screen.availableGeometry()

        w, h = int(g.width() * fill), int(g.height() * fill)

        return split_screen(g.x() + (g.width() - w) // 2, g.y() + (g.height() - h) // 2, w, h)


    # [11/18 추가]
    def show_reference_video(self):

        self.close_reference_video()

        ref_area = getattr(self, 'reference_area', None) or self.stage_window_layout()[0]

        self.reference_window = ReferenceVideoWindow(self.video_path, ref_area, self)      # [11/18 수정] 제목 표시줄 있음 (끌어 옮길 수 있게)

        self.reference_window.start()


    # [11/18 추가]
    def close_reference_video(self):

        win = getattr(self, 'reference_window', None)

        self.reference_window = None

        if win is not None:

            win.close()

            win.deleteLater()


    # [11/18 추가]
    def analysis_context(self):

        if self.video_path is None:

            return None

        return AnalysisContext(PROJECT_ROOT, Path(self.video_path).resolve())


    # [11/18 추가] 분석 상태 = 실행기 상태
    @property
    def analysis_running(self):

        return self.analysis_runner.running


    # ========================================================
    # 16. 분석 시작
    # ========================================================

    def start_analysis(self):
        """[11/18 수정] 단계 선택 창 -> 고른 단계만 실행기로 실행"""

        if self.analysis_running:

            return

        if not self.video_path:

            QMessageBox.warning(self, '분석 시작', '먼저 영상을 불러와주세요.')

            return


        ctx = self.analysis_context()

        stages = self.build_analysis_stages()

        dialog = AnalysisPlanDialog(ctx, stages, self)

        if dialog.exec() != AnalysisPlanDialog.DialogCode.Accepted:

            return

        chosen = dialog.selected_stages()

        problems = plan_problems(ctx, stages, [s.key for s in chosen])

        if problems or not chosen:

            QMessageBox.critical(self, '분석 파일 확인', '\n'.join(problems) or '실행할 단계가 없습니다.')

            return


        self.player.pause()

        self.analysis_button.setEnabled(False)

        self.stop_analysis_button.setEnabled(True)

        self.open_button.setEnabled(False)

        self.pose_button.setEnabled(False)


        self.analysis_terminal.clear()

        self.append_analysis_log('========================================')

        self.append_analysis_log('COMPOSE Analysis Pipeline v1.4')

        self.append_analysis_log('========================================')

        self.append_analysis_log(f'Video  : {self.video_path}')

        self.append_analysis_log(f'Output : {ctx.output_dir}')

        self.append_analysis_log('Stages : ' + ', '.join(s.title for s in chosen))

        self.append_analysis_log('')

        self.status.setText(f'분석 시작 · {chosen[0].title} 준비 중')

        self.analysis_runner.start(ctx, chosen)


    # [11/18 추가] 단계 시작 직전 안내 (조작 키 포함). False 를 돌려주면 실행기가 멈춘다
    def confirm_analysis_stage(self, stage, index, total):

        QMessageBox.information(self, f'{index + 1}/{total} {stage.title}', stage.guide_text())

        # [11/18 추가] 홀드 단계: 기준 프레임 크기로 두 창을 틈 없이 붙일 위치 계산 (참고 영상 | 홀드 창)
        if getattr(stage, 'reference_video', False):

            self.reference_area, stage.window_geometry = self.hold_pair_geometry()

        return self.analysis_running


    # [11/18 추가]
    def hold_pair_geometry(self):

        g = (self.screen() or QApplication.primaryScreen()).availableGeometry()

        size = QImageReader(str(self.analysis_runner.ctx.holdmap_dir / 'map_frame.png')).size()

        img_w, img_h = (size.width(), size.height()) if size.isValid() else (1920, 1080)

        return hold_pair_layout(g.x(), g.y(), g.width(), g.height(), img_w, img_h)


    # [11/18 추가]
    def analysis_stage_started(self, index, total, stage):

        self.status.setText(f'분석 중 · {index + 1}/{total} {stage.title}')

        if getattr(stage, 'reference_video', False):

            self.show_reference_video()

        if stage.loading:

            self.show_pose_loading_dialog()


    # [11/18 추가] 단계가 끝나면 그 결과를 바로 화면에 연결
    def analysis_stage_finished(self, index, total, stage):

        if getattr(stage, 'reference_video', False):

            self.close_reference_video()

        if stage.loading:

            self.close_pose_loading_dialog()

        if stage.loads == 'holdmap':

            self.load_holdmap_layer(auto_enable=True)

        elif stage.loads == 'pose':

            self.load_pose_folder(str(self.analysis_runner.ctx.output_dir))

        elif stage.loads == 'contact':

            self.load_contact_layer(auto_enable=True)


    # ========================================================
    # 17~21. [11/18 수정] 단계 실행·출력 읽기·종료 처리는 analysis_pipeline.AnalysisRunner 로 옮겼다
    # ========================================================


    # ========================================================
    # 22. Pose Loading Dialog
    # ========================================================

    def show_pose_loading_dialog(self):


        self.close_pose_loading_dialog()


        self.loading_dialog = QProgressDialog(

            '클라이머의 자세를 '
            '추정하는 중입니다.\n\n'

            '분석 진행 상황은 '
            '하단 Terminal에서 '
            '확인할 수 있습니다.',

            '',

            0,

            0,

            self
        )


        self.loading_dialog.setWindowTitle(

            'COMPOSE · 자세 추정'
        )


        self.loading_dialog.setCancelButton(

            None
        )


        self.loading_dialog.setWindowModality(

            Qt.WindowModality.ApplicationModal
        )


        self.loading_dialog.setMinimumDuration(

            0
        )


        self.loading_dialog.setAutoClose(

            False
        )


        self.loading_dialog.setAutoReset(

            False
        )


        self.loading_dialog.show()


    def close_pose_loading_dialog(self):


        if self.loading_dialog is None:

            return


        self.loading_dialog.close()


        self.loading_dialog.deleteLater()


        self.loading_dialog = None


    # ========================================================
    # 23. 모든 분석 완료
    # ========================================================

    def analysis_finished_successfully(self):
        """[11/18 수정] 실행기 finished 신호"""

        self.close_pose_loading_dialog()

        self.close_reference_video()

        self.restore_analysis_buttons()

        self.append_analysis_log('')

        self.append_analysis_log('========================================')

        self.append_analysis_log('[SUCCESS] 선택한 분석 단계가 모두 완료되었습니다.')

        self.append_analysis_log('========================================')

        self.status.setText('분석 완료 · 선택한 단계가 정상 종료되었습니다.')

        QMessageBox.information(self, '분석 완료', '분석이 완료되었습니다.')


    # [11/18 추가] 분석이 끝나거나 멈춘 뒤 버튼 상태 (자세 읽는 중이면 그쪽이 끝날 때 다시 켠다)
    def restore_analysis_buttons(self):

        loading = self.pose_loader is not None and self.pose_loader.isRunning()

        self.analysis_button.setEnabled(self.video_path is not None)

        self.stop_analysis_button.setEnabled(False)

        if not loading:

            self.open_button.setEnabled(True)

            self.pose_button.setEnabled(self.play_button.isEnabled())


    # ========================================================
    # 24. 분석 실패
    # ========================================================

    def analysis_failed(
        self,
        message
    ):
        """[11/18 수정] 실행기 failed 신호 (프로세스 정리는 실행기가 했다)"""

        self.close_pose_loading_dialog()

        self.close_reference_video()

        self.restore_analysis_buttons()

        self.append_analysis_log('')

        self.append_analysis_log('[ERROR] ' + message)

        self.status.setText('분석 실패 · Terminal 로그를 확인하세요.')

        QMessageBox.critical(self, '분석 실패', message)


    # ========================================================
    # 25. 분석 중지
    # ========================================================

    def stop_analysis(self):
        """[11/18 수정] 확인 후 실행기 중지 -> analysis_stopped"""

        if not self.analysis_running:

            return

        answer = QMessageBox.question(
            self, '분석 중지', '현재 분석을 중지하시겠습니까?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)

        if answer != QMessageBox.StandardButton.Yes:

            return

        self.append_analysis_log('')

        self.append_analysis_log('[STOP] 사용자가 분석 중지를 요청했습니다.')

        self.analysis_runner.stop()


    # [11/18 추가] 실행기 stopped 신호 (중지 버튼, 또는 안내 창 이후 중지)
    def analysis_stopped(self):

        self.close_pose_loading_dialog()

        self.close_reference_video()

        self.restore_analysis_buttons()

        self.status.setText('분석이 중지되었습니다.')


    # ========================================================
    # 26. Hold Map
    # ========================================================

    def toggle_holdmap(
        self,
        checked
    ):

        self.overlay.show_holdmap = (
            checked
        )

        self.overlay.update()


    def load_holdmap_layer(
        self,
        auto_enable=False
    ):

        # 영상이 아직 선택되지 않은 경우
        if not self.video_stem:

            self.holdmap_path = None

            self.overlay.holdmap_image = (
                QImage()
            )

            self.overlay.holdmap_note = (
                '홀드맵 미연결'
            )

            self.holdmap_check.setChecked(
                False
            )

            self.holdmap_check.setEnabled(
                False
            )

            self.overlay.update()

            return False


        holdmap_path = (

            PROJECT_ROOT

            / 'output'

            / self.video_stem

            / 'holdmap'

            / 'segmentation_layer.png'
        )


        self.holdmap_path = holdmap_path


        if not holdmap_path.is_file():

            self.overlay.holdmap_image = (
                QImage()
            )

            self.overlay.holdmap_note = (
                '홀드맵 파일 없음'
            )

            self.holdmap_check.setChecked(
                False
            )

            self.holdmap_check.setEnabled(
                False
            )

            self.overlay.update()

            return False


        image = QImage(
            str(
                holdmap_path
            )
        )


        if image.isNull():

            self.overlay.holdmap_image = (
                QImage()
            )

            self.overlay.holdmap_note = (
                '홀드맵 로드 실패'
            )

            self.holdmap_check.setChecked(
                False
            )

            self.holdmap_check.setEnabled(
                False
            )

            self.overlay.update()

            return False


        self.overlay.holdmap_image = image

        self.overlay.holdmap_note = (
            'Hold Map'
        )

        self.holdmap_check.setEnabled(
            True
        )


        if auto_enable:

            self.holdmap_check.setChecked(
                True
            )


        self.append_analysis_log(

            f'[HOLDMAP] '
            f'{holdmap_path}'
        )


        self.overlay.update()

        return True


    # ========================================================
    # 27. Mesh
    # ========================================================

    # ========================================================
    # [11/18 추가] Contact Layer
    # ========================================================

    def toggle_contact(self, checked):

        self.overlay.show_contact = checked

        self.refresh_contact()

        self.overlay.update()


    def clear_contact_layer(self, note='접촉 미연결'):

        self.contact_data = None

        self.hold_boxes = {}

        self.timeline.set_contacts({}, 0)

        self.timeline_note.setText('접촉 데이터 없음 · 파란 선은 영상 재생 위치')

        self.overlay.contact_boxes = []

        self.overlay.contact_note = note

        self.contact_check.setChecked(False)

        self.contact_check.setEnabled(False)

        for limb in CONTACT_LIMBS:

            self.contact_hold_labels[limb].setText('—')

            self.contact_hold_labels[limb].setStyleSheet('')

            self.contact_state_labels[limb].setText('분석 전')

        self.overlay.update()


    def load_contact_layer(self, output_dir=None, auto_enable=False):
        """output/<영상>/hold_usage/hold_usage_prediction_learned.json (없으면 기준선 결과)을 연결"""

        if output_dir is None:

            if not self.video_stem:

                self.clear_contact_layer()

                return False

            output_dir = PROJECT_ROOT / 'output' / self.video_stem

        path = find_contact_file(output_dir)

        if path is None:

            self.clear_contact_layer('접촉 결과 없음')

            return False

        try:

            data = load_contact_data(path)

        except (OSError, ValueError, KeyError, TypeError) as error:

            self.clear_contact_layer('접촉 결과 읽기 실패')

            self.append_analysis_log(f'[CONTACT] 읽기 실패: {path} ({error})')

            return False

        self.contact_data = data

        self.hold_boxes = load_hold_boxes(Path(output_dir) / 'holdmap' / 'hold_map.json')

        self.timeline.set_contacts(data['events'], data['fps'])

        kind = '학습 판정' if 'learned' in data['method'] else '기준선 판정'

        count = sum(len(v) for v in data['events'].values())

        self.timeline_note.setText(f'접촉 이벤트 {count}개 ({kind}) · 파란 선은 영상 재생 위치')

        self.overlay.contact_note = f'접촉 {kind}'

        self.contact_check.setEnabled(True)

        if auto_enable:

            self.contact_check.setChecked(True)

        self.append_analysis_log(f'[CONTACT] {path}')

        # v1.5: 표본별 지지 결과와 홀드별 평균 지지 히트맵을 새 결과 파일로 만든다.
        self.refresh_physical_heatmap(output_dir)

        # 접촉 JSON만 먼저 읽은 경우에도 같은 output 폴더의 3D 좌표를 자동 연결한다.
        # 이전에는 분석 JSON은 생성되지만 Dashboard.pose_data가 비어 현재 시점 값이 '—'로 남았다.
        pose_root = Path(output_dir)
        pose_ready = (pose_root / 'metadata.json').is_file() and (pose_root / 'coordinates').is_dir()
        loaded_root = getattr(getattr(self, 'pose_data', None), 'source_folder', None)
        loader_busy = self.pose_loader is not None and self.pose_loader.isRunning()
        if pose_ready and not loader_busy and (loaded_root is None or Path(loaded_root) != pose_root):
            self.append_analysis_log(f'[PHYSICAL] 좌표 자동 연결: {pose_root}')
            self.load_pose_folder(str(pose_root))

        self.refresh_contact()

        self.overlay.update()

        return True


    def refresh_physical_heatmap(self, output_dir):
        if physical_usage is None or not hasattr(self, 'physical_heatmap'):
            return
        try:
            self.physical_output_dir = Path(output_dir)
            result = physical_usage.analyze_output(output_dir, body_mass_kg=self.body_mass_spin.value())
            self.physical_feedback_summary = result.get('feedback_summary', {})
            target = Path(output_dir) / 'physical_hold_usage' / 'physical_hold_usage.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            heatmap = result.get('upper_lower_heatmap', {})
            upper, lower = heatmap.get('upper_values', []), heatmap.get('lower_values', [])
            while self.upper_interval_layout.count():
                item = self.upper_interval_layout.takeAt(0)
                if item.widget(): item.widget().deleteLater()
            if upper or lower:
                self.physical_heatmap_widget.set_values(upper, lower)
                self.physical_heatmap.setText('각 셀은 24개 시간 구간의 평균 앵커 필요도입니다. 오른쪽 숫자는 영상 전체 평균입니다.')
                intervals = heatmap.get('high_upper_dependence_intervals', [])
                if intervals:
                    for interval in intervals:
                        button = QPushButton(f"{timestamp(interval['start_s']*1000)}–{timestamp(interval['end_s']*1000)}   상체 {interval['upper_mean_pct']:.0f}%")
                        button.setFixedHeight(27)
                        button.setCursor(Qt.CursorShape.PointingHandCursor)
                        button.setStyleSheet('text-align:left; padding:3px 8px; color:#f1d8de; background:#352934; border:1px solid #744657; border-radius:4px;')
                        button.setToolTip('누르면 이 구간의 시작 시점으로 이동합니다.')
                        button.clicked.connect(lambda checked=False, sec=interval['start_s']: self.jump_to_seconds(sec))
                        self.upper_interval_layout.addWidget(button)
                else:
                    self.upper_interval_layout.addWidget(text('상체 의존도 65% 이상이 1초 이상 이어진 구간이 없습니다.', 'muted'))
            else:
                self.physical_heatmap_widget.set_values([], [])
                self.physical_heatmap.setText('상체/하체 의존도: 유효 접촉/3D 지지 표본 없음')
            self.append_analysis_log(f'[PHYSICAL] {target}')
        except Exception as error:
            self.physical_heatmap_widget.set_values([], [])
            self.physical_heatmap.setText('상체/하체 의존도 계산 실패')
            self.append_analysis_log(f'[PHYSICAL] 계산 실패: {error}')


    def jump_to_seconds(self, seconds):
        self.player.setPosition(max(0, int(seconds * 1000)))


    def body_mass_changed(self, value):
        """기준 체중 변경 시 현재 분석 결과를 즉시 같은 좌표·접촉 데이터로 다시 계산한다."""
        output_dir = getattr(self, 'physical_output_dir', None)
        if output_dir is not None:
            self.refresh_physical_heatmap(output_dir)
        self.refresh_pose()


    def refresh_contact(self):
        """재생 위치의 손발별 접촉 상태 -> 오른쪽 패널, Contact Overlay"""

        if self.contact_data is None:

            self.overlay.contact_boxes = []

            return

        if self.frame_timestamp_ms is None:

            now = {limb: None for limb in CONTACT_LIMBS}

        else:

            now = contact_at(self.contact_data, self.frame_timestamp_ms / 1000)

        groups = {}

        for limb in CONTACT_LIMBS:

            hit = now[limb]

            hold_label = self.contact_hold_labels[limb]

            state_label = self.contact_state_labels[limb]

            if hit is None:

                hold_label.setText('—')

                hold_label.setStyleSheet('')

                state_label.setText('비접촉')

                continue

            hold_id, start, end = hit

            color = CONTACT_COLORS['hand' if limb[1] == 'H' else 'foot']

            hold_label.setText(f'홀드 {hold_id}')

            hold_label.setStyleSheet(f'color: {color};')

            state_label.setText(f'접촉 중 · {timestamp(start * 1000)}~{timestamp(end * 1000)}')

            if hold_id in self.hold_boxes:

                groups.setdefault(hold_id, []).append(limb)

        self.overlay.contact_boxes = [

            (*self.hold_boxes[hold_id], '·'.join(limbs), CONTACT_COLORS['hand' if any(l[1] == 'H' for l in limbs) else 'foot'])

            for hold_id, limbs in groups.items()
        ]


    def toggle_mesh(
        self,
        checked
    ):


        self.overlay.show_mesh = (

            checked
        )


        self.refresh_pose()


    def refresh_mesh(
        self,
        sample
    ):


        self.overlay.mesh_image = (

            QImage()
        )


        self.overlay.mesh_note = (

            '해당 시점 메시 없음'
        )


        if (

            not self.overlay.show_mesh

            or

            self.mesh_folder is None

            or

            sample is None
        ):

            return


        frame_index = round(

            sample[0]

            * float(

                self.pose_data
                .meta[
                    'source_fps'
                ]
            )
        )


        if frame_index in self.mesh_cache:


            image = (

                self.mesh_cache.pop(
                    frame_index
                )
            )


        else:


            image = QImage(

                str(

                    self.mesh_folder

                    / (
                        f'frame_'
                        f'{frame_index:06d}.png'
                    )
                )
            )


        self.mesh_cache[
            frame_index
        ] = image


        while (

            len(
                self.mesh_cache
            )

            > 12
        ):


            self.mesh_cache.popitem(

                last=False
            )


        if image.isNull():

            return


        if (

            image.size()

            != self.overlay.image.size()
        ):


            self.overlay.mesh_note = (

                '메시와 영상 크기 불일치'
            )


            return


        self.overlay.mesh_image = image


        self.overlay.mesh_note = (

            f'메시 '
            f'{sample[0]:.2f}s'
        )


    # ========================================================
    # 27. Skeleton
    # ========================================================

    def toggle_skeleton(
        self,
        checked
    ):


        self.overlay.show_skeleton = (

            checked
        )


        self.refresh_pose()


    # ========================================================
    # 28. Pose Refresh
    # ========================================================

    def refresh_pose(self):


        sample = None


        if (

            self.pose_data is not None

            and

            self.frame_timestamp_ms
            is not None
        ):


            sample = (

                self.pose_data.nearest(

                    self.frame_timestamp_ms
                    / 1000
                )
            )


        if sample is not None:


            self.overlay.people = (

                sample[1]
            )


        else:


            self.overlay.people = {}


        if (

            sample is not None

            and

            sample[1]
        ):


            self.overlay.overlay_note = (

                f'2D 추정 · '

                f'좌표 '
                f'{sample[0]:.2f}s · '

                f'{len(sample[1])}명'
            )


        else:


            self.overlay.overlay_note = (

                '이 시점의 좌표 없음'
            )


        self.update_metrics(
            sample
        )

        self.update_physical_usage(
            sample
        )

        self.update_motion_analysis(
            sample
        )


        self.refresh_mesh(
            sample
        )


        # [11/18 추가]
        self.refresh_contact()


        self.overlay.update()


    # ========================================================
    # 29. Physical hold usage (v1.5)
    # ========================================================

    def update_physical_usage(self, sample):
        """현재 pose 표본과 접촉 이벤트에서 상대 지지/안정성 proxy를 표시한다."""
        if not hasattr(self, 'physical_labels'): return
        for label in self.physical_labels.values(): label.setText('—')
        if physical_usage is None:
            self.physical_note.setText(PHYSICAL_LOAD_ERROR); return
        if sample is None or len(sample[1]) != 1 or self.contact_data is None:
            self.physical_note.setText('3D 좌표와 접촉 이벤트를 모두 불러오면 계산합니다.'); return
        person_id, points2d = next(iter(sample[1].items()))
        points3d = (getattr(self.pose_data, 'points3d', {}) or {}).get(sample[0], {}).get(person_id, {})
        active = contact_at(self.contact_data, sample[0])
        contacts = {limb: {'hold_id': hit[0], 'score': 1.0} for limb, hit in active.items() if hit is not None}
        centers = {hid: ((box[0]+box[2])/2, (box[1]+box[3])/2) for hid, box in self.hold_boxes.items()}
        try:
            result = physical_usage.compute_frame(int(round(sample[0]*self.contact_data['fps'])), points2d, points3d, contacts, centers,
                                                  body_mass_kg=self.body_mass_spin.value())
        except Exception as exc:
            self.physical_note.setText(f'접촉 기반 신체 계산 오류: {exc}'); return
        support, stability = result['support_pct'], result['stability']
        self.physical_labels['hand_support_pct'].setText(f"{result['hand_support_pct']:.1f}%")
        self.physical_labels['foot_support_pct'].setText(f"{result['foot_support_pct']:.1f}%")
        self.physical_labels['hands'].setText(f"{support.get('LH',0):.1f}% / {support.get('RH',0):.1f}%")
        self.physical_labels['feet'].setText(f"{support.get('LF',0):.1f}% / {support.get('RF',0):.1f}%")
        self.physical_labels['contact_count'].setText(str(stability['contact_count']))
        self.physical_labels['inside'].setText('내부' if stability['com_inside_polygon'] else '외부/계산 불가')
        margin=stability['edge_margin_px']; self.physical_labels['margin'].setText('—' if margin is None else f'{margin:.1f}px')
        residual=result.get('equilibrium_residual')
        quality='평형 해 계산 완료' if residual is not None and residual < 1e-4 else '평형 해 근사'
        self.physical_note.setText(f"2D 정적 평형 최소-노름 앵커 배분 · {quality} · 접촉 신뢰도는 힘 계산에서 제외 · 안정성은 2D 홀드 중심/COM 다각형 기준")

    def update_motion_analysis(self, sample):
        """인접 pose 표본 간 이동량. 화면 2D와 monocular 3D 값은 각각 따로 표기한다."""
        if not hasattr(self, 'motion_labels'): return
        for label in self.motion_labels.values(): label.setText('—')
        if sample is None or len(sample[1]) != 1 or self.pose_data is None: return
        i = bisect_left(self.pose_data.times, sample[0])
        if i <= 0 or i >= len(self.pose_data.samples) or self.pose_data.samples[i][0] != sample[0]: return
        previous = self.pose_data.samples[i - 1]; dt = sample[0] - previous[0]
        if dt <= 0 or dt > 1.0 or len(previous[1]) != 1: return
        pid, now2 = next(iter(sample[1].items())); old2 = previous[1].get(pid)
        if old2 is None: return
        now3 = (getattr(self.pose_data, 'points3d', {}) or {}).get(sample[0], {}).get(pid, {})
        old3 = (getattr(self.pose_data, 'points3d', {}) or {}).get(previous[0], {}).get(pid, {})
        def centre(points, ids):
            pts = [points[x] for x in ids if x in points]
            return tuple(sum(p[d] for p in pts) / len(pts) for d in range(len(pts[0]))) if pts else None
        def speed(a, b):
            return None if a is None or b is None or len(a) != len(b) else math.sqrt(sum((a[d]-b[d])**2 for d in range(len(a)))) / dt
        c2, p2 = centre(now2, (5,6,9,10)), centre(old2, (5,6,9,10))
        c3, p3 = centre(now3, (5,6,9,10)), centre(old3, (5,6,9,10))
        s2, s3 = speed(c2,p2), speed(c3,p3)
        ascent = ((p2[1]-c2[1])/dt) if c2 is not None and p2 is not None else None
        hands, feet = (speed(now2.get(62),old2.get(62)),speed(now2.get(41),old2.get(41))), (speed(now2.get(13),old2.get(13)),speed(now2.get(14),old2.get(14)))
        self.motion_labels['ascent_px_s'].setText('—' if ascent is None else f'{ascent:.1f}px/s')
        self.motion_labels['com_speed_px_s'].setText('—' if s2 is None else f'{s2:.1f}px/s')
        self.motion_labels['com_speed_3d_s'].setText('—' if s3 is None else f'{s3:.3f}u/s')
        self.motion_labels['hand_speed_px_s'].setText('—' if None in hands else f'{hands[0]:.1f} / {hands[1]:.1f}px/s')
        self.motion_labels['foot_speed_px_s'].setText('—' if None in feet else f'{feet[0]:.1f} / {feet[1]:.1f}px/s')
        if self.contact_data is not None:
            a,b=contact_at(self.contact_data,previous[0]),contact_at(self.contact_data,sample[0])
            self.motion_labels['contact_changes'].setText(f"{sum(a[x] != b[x] for x in CONTACT_LIMBS)}개 사지")
        summary = getattr(self, 'physical_feedback_summary', {})
        asym = summary.get('asymmetry', {}); transitions = summary.get('contact_transitions', {}); still = summary.get('stillness', {})
        if asym:
            self.motion_labels['support_asymmetry'].setText(f"손 {asym.get('hand_left_right_gap_pct',0):.1f}% / 발 {asym.get('foot_left_right_gap_pct',0):.1f}%")
        if transitions:
            self.motion_labels['transition_rate'].setText(f"{transitions.get('total',0)}회 · {transitions.get('per_min',0):.1f}/분")
        if still:
            ratio=still.get('still_ratio'); longest=still.get('longest_still_s')
            self.motion_labels['still_ratio'].setText('—' if ratio is None else f'{ratio*100:.1f}%')
            self.motion_labels['longest_still_s'].setText('—' if longest is None else f'{longest:.1f}s')

    # ========================================================
    # 30. Metrics
    # ========================================================

    def update_metrics(
        self,
        sample
    ):


        for label in (

            self.metric_labels.values()

        ):


            label.setText(
                '—'
            )


            label.setToolTip(
                ''
            )


        if compute_frame is None:


            note = (

                METRICS_LOAD_ERROR
            )


        elif (

            sample is None

            or

            not sample[1]
        ):


            note = (

                '신체 지표 모듈 · '   # [11/17 수정]
                '이 시점의 좌표 없음'
            )


        elif (

            len(
                sample[1]
            )

            != 1
        ):


            note = (

                '여러 인물 검출 · '
                '대상 지정 필요'
            )


        else:


            person_id, points = next(   # [11/17 수정] _ -> person_id (3D 좌표 찾기용)

                iter(
                    sample[1].items()
                )
            )

            # [11/17 추가] 같은 표본 시각·같은 사람의 keypoint_3d (없으면 None -> 2D 로 계산)
            points3d = (
                getattr(self.pose_data, 'points3d', {}) or {}
            ).get(sample[0], {}).get(person_id)


            try:


                result = (

                    calculate_metrics(
                        points,
                        points3d
                    )
                )


                valid = 0


                for (
                    key,
                    label
                ) in (

                    self.metric_labels.items()

                ):


                    metric = (

                        result[
                            'metrics'
                        ].get(

                            key,

                            {

                                'value':
                                    None,

                                'unit':
                                    'deg',

                                'reasons':
                                    [
                                        'module_update_required'
                                    ],

                                'warnings':
                                    []
                            }
                        )
                    )


                    value = (

                        metric[
                            'value'
                        ]
                    )


                    suffix = (

                        '°'

                        if (
                            metric[
                                'unit'
                            ]
                            == 'deg'
                        )

                        else '%'
                    )


                    label.setText(

                        '판정 불가'

                        if value is None

                        else (

                            f'{value:.1f}'
                            f'{suffix}'
                        )
                    )


                    valid += (

                        value is not None
                    )


                    label.setToolTip(

                        ' / '.join(

                            metric.get(
                                'reasons',
                                []
                            )

                            +

                            metric.get(
                                'warnings',
                                []
                            )
                        )
                    )


                note = (

                    # [11/17 수정, 아스트라 검토] 계산 기준 표시를 지표마다 실제로 쓴 기준(basis)으로 센다.
                    #   전에는 3D 입력이 있기만 하면 '관절 각도 3D' 로 표시해, 일부가 2D 로 대체돼도 3D 로 보였다
                    joint_basis_note(result)
                    +
                    f'표본 '
                    f'{sample[0]:.2f}s\n'

                    f'계산 가능 '
                    f'{valid}'
                    f'/'
                    f'{len(self.metric_labels)}'
                )


            except Exception as exc:


                for label in (

                    self.metric_labels.values()

                ):


                    label.setText(

                        '판정 불가'
                    )


                note = (

                    f'수식 모듈 계산 오류: '
                    f'{exc}'
                )


        for label in (

            self.metric_notes

        ):


            label.setText(
                note
            )


    # ========================================================
    # 30. Pose Folder
    # ========================================================

    def open_pose_folder(self):


        start = (

            Path(

                self.player
                .source()
                .toLocalFile()
            )

            .parent
            .parent

            / 'output'
        )


        folder = (

            QFileDialog
            .getExistingDirectory(

                self,

                (
                    'metadata.json과 '
                    'coordinates가 있는 '
                    '폴더 선택'
                ),

                str(
                    start
                )
            )
        )


        if not folder:

            return


        self.load_pose_folder(folder)


    # [11/18 추가] 좌표 폴더 읽기 (파일 창 없이). 분석에서 자세 단계가 끝나면 바로 이 함수로 연결한다
    def load_pose_folder(self, folder):

        if self.pose_loader is not None and self.pose_loader.isRunning():

            return

        self.player.pause()


        self.pose_button.setEnabled(

            False
        )


        self.open_button.setEnabled(

            False
        )


        self.status.setText(

            '좌표 읽는 중…'
        )


        self.pose_loader = PoseLoader(

            folder,

            self
        )


        self.pose_loader.loaded.connect(

            self.pose_loaded
        )


        self.pose_loader.failed.connect(

            self.pose_failed
        )


        self.pose_loader.finished.connect(

            self.pose_loading_finished
        )


        self.pose_loader.start()


    def pose_loading_finished(self):

        # [11/18 수정] 분석이 아직 돌고 있으면 버튼은 분석 쪽에서 켠다
        if not self.analysis_running:

            self.open_button.setEnabled(True)

            self.pose_button.setEnabled(self.play_button.isEnabled())


        if self.close_pending:

            self.close()


    def pose_failed(
        self,
        message
    ):


        self.status.setText(

            '좌표 읽기 실패'
        )


        QMessageBox.warning(

            self,

            '좌표 폴더 확인',

            message
        )


    def pose_loaded(
        self,
        data
    ):


        if self.close_pending:

            return


        actual = (

            Path(

                self.player
                .source()
                .toLocalFile()
            )

            .name
        )


        expected = (

            str(

                data.meta.get(
                    'video',
                    ''
                )
            )

            .replace(
                '\\',
                '/'
            )

            .split(
                '/'
            )[-1]
        )


        if (

            not expected

            or

            actual.casefold()

            != expected.casefold()
        ):


            self.pose_failed(

                '영상 이름이 다릅니다.\n'

                f'좌표의 원본 영상: '
                f'{expected}\n'

                f'선택한 영상: '
                f'{actual}'
            )


            return


        if (

            'total_frames'
            in data.meta

            and

            self.player.duration()
            > 0
        ):


            duration = (

                float(

                    data.meta[
                        'total_frames'
                    ]
                )

                /

                float(

                    data.meta[
                        'source_fps'
                    ]
                )
            )


            if (

                abs(

                    duration

                    - self.player.duration()
                    / 1000
                )

                >

                max(

                    0.5,

                    2

                    /

                    float(

                        data.meta[
                            'source_fps'
                        ]
                    )
                )
            ):


                self.pose_failed(

                    '영상 길이가 '
                    '좌표 metadata와 다릅니다.'
                )


                return


        self.pose_data = data


        self.mesh_cache.clear()


        self.mesh_folder = (

            getattr(

                data,

                'source_folder',

                Path('.')
            )

            / 'mesh_rgba'
        )


        has_mesh = (

            self.mesh_folder.is_dir()

            and

            any(

                self.mesh_folder.glob(
                    'frame_*.png'
                )
            )
        )


        self.mesh_check.setEnabled(

            has_mesh
        )


        self.mesh_check.setChecked(

            has_mesh
        )


        self.skeleton_check.setEnabled(

            True
        )


        self.skeleton_check.setChecked(

            True
        )


        # [11/18 추가] 좌표 폴더에 접촉 판정 결과가 있으면 연결
        source = getattr(data, 'source_folder', None)

        if find_contact_file(source) is not None:

            self.load_contact_layer(source, auto_enable=True)


        self.refresh_pose()


        self.status.setText(

            f'좌표 '
            f'{len(data.samples)}개 '
            f'시점 연결'
        )


    # ========================================================
    # 31. Help
    # ========================================================

    def show_help(self):


        QMessageBox.information(

            self,

            '사용 방법',

            '1. 원본 영상을 불러옵니다.\n'

            '2. 분석 시작을 누릅니다.\n\n'

            '분석 순서\n'

            '1) Hold Map Frame 선택\n'

            '2) Hold 선택\n'

            '3) Climber Tracking\n'

            '4) SAM 3D Body\n\n'

            '각 단계는 이전 단계가 '
            '완전히 종료된 후 실행됩니다.'
        )


    # ========================================================
    # 32. Video Open
    # ========================================================

    def open_video(self):


        path, _ = (

            QFileDialog.getOpenFileName(

                self,

                '클라이밍 영상 선택',

                '',

                (
                    '영상 파일 '
                    '(*.mp4 *.mov *.avi *.mkv *.webm);;'
                    '모든 파일 (*)'
                )
            )
        )


        if not path:

            return


        # ----------------------------------------------------
        # 분석 파이프라인용 Video 정보
        # ----------------------------------------------------

        selected_path = (

            Path(
                path
            )

            .resolve()
        )


        self.video_path = (

            str(
                selected_path
            )
        )


        self.video_name = (

            selected_path.name
        )


        self.video_stem = (

            selected_path.stem
        )


        self.analysis_button.setEnabled(

            True
        )


        self.append_analysis_log(
            ''
        )


        self.append_analysis_log(

            f'[VIDEO] '
            f'{self.video_name}'
        )


        self.append_analysis_log(

            f'[PATH]  '
            f'{self.video_path}'
        )


        # ----------------------------------------------------
        # 기존 Viewer 초기화
        # ----------------------------------------------------

        self.player.stop()


        self.pose_data = None


        self.mesh_folder = None

        self.holdmap_path = None


        self.mesh_cache.clear()


        self.mesh_check.setChecked(

            False
        )


        self.mesh_check.setEnabled(

            False
        )


        self.overlay.mesh_image = (

            QImage()
        )


        self.holdmap_check.setChecked(

            False
        )


        self.holdmap_check.setEnabled(

            False
        )


        self.overlay.show_holdmap = False


        self.overlay.holdmap_image = (

            QImage()
        )


        self.overlay.holdmap_note = (

            '홀드맵 미연결'
        )


        self.skeleton_check.setChecked(

            False
        )


        self.skeleton_check.setEnabled(

            False
        )


        self.overlay.people = {}


        self.overlay.overlay_note = (

            '좌표 데이터 미연결'
        )


        self.pose_button.setEnabled(

            False
        )


        self.player.setSource(

            QUrl()
        )


        self.original.set_image(

            QImage()
        )


        self.overlay.set_image(

            QImage()
        )


        self.frame_timestamp_ms = None


        self.update_metrics(

            None
        )


        self.play_button.setEnabled(

            False
        )


        self.set_seekable(

            False
        )


        self.duration_changed(

            0
        )


        self.status.setText(

            f'불러오는 중 · '
            f'{self.video_name}'
        )


        self.status.setToolTip(

            self.video_path
        )


        # ----------------------------------------------------
        # Video Player
        # ----------------------------------------------------

        self.player.setSource(

            QUrl.fromLocalFile(
                self.video_path
            )
        )


        # 이전 분석 결과가 이미 있다면 Hold Map을 바로 연결
        self.load_holdmap_layer(
            auto_enable=False
        )


        # [11/18 추가] 이전 접촉 판정 결과가 있으면 연결 (표시는 사용자가 켬)
        self.load_contact_layer(
            auto_enable=False
        )


        self.player.play()


    # ========================================================
    # 33. Video Frame
    # ========================================================

    def receive_frame(
        self,
        frame
    ):


        if not frame.isValid():

            return


        image = frame.toImage()


        if image.isNull():

            return


        if (

            frame.startTime()
            >= 0
        ):


            self.frame_timestamp_ms = (

                frame.startTime()

                / 1000
            )


        else:


            self.frame_timestamp_ms = None


        self.original.set_image(

            image
        )


        self.overlay.set_image(

            image
        )


        self.refresh_pose()


    # ========================================================
    # 34. Play
    # ========================================================

    def toggle_play(self):


        if (

            self.player.playbackState()

            == QMediaPlayer
            .PlaybackState
            .PlayingState
        ):


            self.player.pause()


        else:


            if (

                self.player.mediaStatus()

                == QMediaPlayer
                .MediaStatus
                .EndOfMedia
            ):


                self.player.setPosition(

                    0
                )


            self.player.play()


    def playback_changed(
        self,
        state
    ):


        if (

            state

            == QMediaPlayer
            .PlaybackState
            .PlayingState
        ):


            self.play_button.setText(

                '일시정지'
            )


        else:


            self.play_button.setText(

                '재생'
            )


    # ========================================================
    # 35. Seek
    # ========================================================

    # [11/18 추가] 타임라인 클릭 위치로 영상 이동 (재생 바를 움직인 것과 같은 경로)
    def seek_from_timeline(self, ms):

        if not self.slider.isEnabled():

            return

        ms = max(0, min(int(ms), self.slider.maximum()))

        self.slider.setValue(ms)          # valueChanged -> slider_changed -> player.setPosition

        self.preview_position(ms)


    def set_seekable(
        self,
        enabled
    ):


        self.slider.setEnabled(

            enabled
        )


        self.begin_button.setEnabled(

            enabled
        )


    def begin_seek(self):


        self.seeking = True


        self.was_playing = (

            self.player.playbackState()

            == QMediaPlayer
            .PlaybackState
            .PlayingState
        )


        self.player.pause()


    def end_seek(self):


        self.player.setPosition(

            self.slider.value()
        )


        self.seeking = False


        if self.was_playing:

            self.player.play()


    def slider_changed(
        self,
        value
    ):


        if (

            not self.seeking

            and

            self.player.isSeekable()
        ):


            self.player.setPosition(

                value
            )


    def preview_position(
        self,
        value
    ):


        self.clock.setText(

            f'{timestamp(value)} '
            f'/ '
            f'{timestamp(self.player.duration())}'
        )


        self.timeline.position = (

            value
        )


        self.timeline.update()


    def position_changed(
        self,
        value
    ):


        if self.seeking:

            return


        self.slider.blockSignals(

            True
        )


        self.slider.setValue(

            value
        )


        self.slider.blockSignals(

            False
        )


        self.preview_position(

            value
        )


    def duration_changed(
        self,
        value
    ):


        self.slider.blockSignals(

            True
        )


        self.slider.setRange(

            0,

            value
        )


        self.slider.blockSignals(

            False
        )


        self.timeline.duration = (

            value
        )


        if value:

            position = (

                self.player.position()
            )

        else:

            position = 0


        self.position_changed(

            position
        )


    # ========================================================
    # 36. Media Status
    # ========================================================

    def media_status_changed(
        self,
        status
    ):


        ready = (

            QMediaPlayer
            .MediaStatus
            .LoadedMedia,

            QMediaPlayer
            .MediaStatus
            .BufferingMedia,

            QMediaPlayer
            .MediaStatus
            .BufferedMedia,

            QMediaPlayer
            .MediaStatus
            .EndOfMedia,
        )


        if status in ready:


            self.play_button.setEnabled(

                True
            )


            if not self.analysis_running:


                self.analysis_button.setEnabled(

                    self.video_path
                    is not None
                )


            if (

                not self.analysis_running

                and

                (
                    self.pose_loader
                    is None

                    or

                    not self.pose_loader.isRunning()
                )
            ):


                self.pose_button.setEnabled(

                    True
                )


            self.set_seekable(

                self.player.isSeekable()
            )


            name = (

                Path(

                    self.player
                    .source()
                    .toLocalFile()

                ).name
            )


            if self.pose_data is None:


                self.status.setText(

                    f'{name} · '
                    f'분석 준비 완료'
                )


        elif (

            status

            == QMediaPlayer
            .MediaStatus
            .InvalidMedia
        ):


            self.play_button.setEnabled(

                False
            )


            self.set_seekable(

                False
            )


            self.pose_button.setEnabled(

                False
            )


            self.analysis_button.setEnabled(

                False
            )


    # ========================================================
    # 37. Media Error
    # ========================================================

    def media_error(
        self,
        error,
        message
    ):


        if (

            error

            == QMediaPlayer
            .Error
            .NoError
        ):

            return


        self.play_button.setEnabled(

            False
        )


        self.set_seekable(

            False
        )


        self.pose_button.setEnabled(

            False
        )


        self.analysis_button.setEnabled(

            False
        )


        self.status.setText(

            '영상 재생 오류'
        )


        QMessageBox.warning(

            self,

            '영상 재생 오류',

            (
                message

                or

                '영상을 재생할 수 없습니다.'
            )
        )


    # ========================================================
    # 38. Close
    # ========================================================

    def closeEvent(
        self,
        event
    ):


        # ----------------------------------------------------
        # Pose Loader
        # ----------------------------------------------------

        if (

            self.pose_loader
            is not None

            and

            self.pose_loader.isRunning()
        ):


            self.close_pending = True


            self.pose_loader.requestInterruption()


            event.ignore()


            return


        # ----------------------------------------------------
        # Loading
        # ----------------------------------------------------

        self.close_pose_loading_dialog()


        # ----------------------------------------------------
        # Analysis Process
        # ----------------------------------------------------

        # [11/18 수정] 실행 중인 분석 프로세스 정리
        self.analysis_runner.kill()

        self.close_reference_video()


        # ----------------------------------------------------
        # Video
        # ----------------------------------------------------

        self.player.stop()


        super().closeEvent(
            event
        )


# ============================================================
# 39. Main
# ============================================================

if __name__ == '__main__':


    app = QApplication(

        sys.argv
    )


    app.setStyle(

        'Fusion'
    )


    app.setStyleSheet(

        STYLE
    )


    window = Dashboard()


    # [11/18 수정] 화면 전체 크기는 너무 커서 원래 크기(1360x820)로 되돌림
    window.show()


    sys.exit(

        app.exec()
    )
