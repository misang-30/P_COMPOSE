# 비디오에서 홀드맵 추출에 사용할 프레임을 따로 저장하는 프로그램
""" 사용법
python holdMap_Frame_extractor.py \
  --input 영상위치 \
  --output /home/jshin/COMPOSE/_Compose_SAM/output/영상이름/holdmap 

  
python holdMap_Frame_extractor.py \
  --input p1_green \
  --output /home/jshin/COMPOSE/_Compose_SAM/output/TheWayUp/p1_green/holdmap 


input, output 인자 없어도 GUI에서 선택할 수 있다.

"""
import sys
import os
import argparse
import cv2

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QSpinBox,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QScrollArea,
    QMessageBox,
    QFrame,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap


# =========================================================
# 클릭 가능한 썸네일
# =========================================================
class ThumbnailWidget(QFrame):
    clicked = pyqtSignal(int)

    def __init__(self, frame_index, pixmap, timestamp, parent=None):
        super().__init__(parent)

        self.frame_index = frame_index

        self.setFrameShape(QFrame.Shape.Box)
        self.setLineWidth(1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_label.setPixmap(pixmap)

        info_label = QLabel(
            f"Frame {frame_index}\n{timestamp:.2f} sec"
        )
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(image_label)
        layout.addWidget(info_label)

        self.setStyleSheet("""
            ThumbnailWidget {
                border: 1px solid #777;
            }

            ThumbnailWidget:hover {
                border: 2px solid #3daee9;
            }
        """)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.frame_index)

        super().mousePressEvent(event)


# =========================================================
# Main Window
# =========================================================
class FrameExtractor(QMainWindow):

    def __init__(self, output_dir=None):
        super().__init__()

        self.setWindowTitle(
            "COMPOSE - HoldMap Reference Frame Extractor"
        )
        self.resize(1400, 900)

        # -------------------------------------------------
        # Video 관련 변수
        # -------------------------------------------------
        self.cap = None
        self.video_path = None

        self.total_frames = 0
        self.fps = 0.0
        self.video_width = 0
        self.video_height = 0

        self.current_frame = 0

        self.thumbnail_widgets = []

        # -------------------------------------------------
        # --output 인자
        # -------------------------------------------------
        self.output_dir = None

        if output_dir:
            self.output_dir = os.path.abspath(
                os.path.expanduser(output_dir)
            )

        self.init_ui()

        # 출력 폴더가 지정되어 있으면 미리 생성
        if self.output_dir:
            try:
                os.makedirs(
                    self.output_dir,
                    exist_ok=True
                )

            except OSError as e:
                QMessageBox.critical(
                    self,
                    "Output Error",
                    f"출력 디렉터리를 만들 수 없습니다.\n\n{e}"
                )

                self.output_dir = None


    # =====================================================
    # UI
    # =====================================================
    def init_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        # -------------------------------------------------
        # 상단
        # -------------------------------------------------
        top_layout = QHBoxLayout()

        self.btn_open = QPushButton("영상 열기")
        self.btn_open.clicked.connect(self.open_video)

        self.video_info = QLabel(
            "영상이 선택되지 않았습니다."
        )

        top_layout.addWidget(self.btn_open)
        top_layout.addWidget(self.video_info, 1)

        main_layout.addLayout(top_layout)

        # -------------------------------------------------
        # 중앙
        # -------------------------------------------------
        center_layout = QHBoxLayout()

        # =================================================
        # 왼쪽 : 썸네일 목록
        # =================================================
        left_layout = QVBoxLayout()

        control_layout = QHBoxLayout()

        control_layout.addWidget(
            QLabel("썸네일 간격")
        )

        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 100000)
        self.interval_spin.setValue(30)

        self.btn_refresh = QPushButton(
            "썸네일 다시 생성"
        )
        self.btn_refresh.clicked.connect(
            self.generate_thumbnails
        )

        control_layout.addWidget(
            self.interval_spin
        )
        control_layout.addWidget(
            QLabel("frames")
        )
        control_layout.addWidget(
            self.btn_refresh
        )

        left_layout.addLayout(
            control_layout
        )

        # -------------------------------------------------
        # 썸네일 Scroll Area
        # -------------------------------------------------
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)

        self.thumbnail_container = QWidget()

        self.thumbnail_grid = QGridLayout(
            self.thumbnail_container
        )

        self.thumbnail_grid.setAlignment(
            Qt.AlignmentFlag.AlignTop |
            Qt.AlignmentFlag.AlignLeft
        )

        self.scroll_area.setWidget(
            self.thumbnail_container
        )

        left_layout.addWidget(
            self.scroll_area
        )

        center_layout.addLayout(
            left_layout,
            3
        )

        # =================================================
        # 오른쪽 : Preview
        # =================================================
        right_layout = QVBoxLayout()

        self.preview_label = QLabel(
            "Frame Preview"
        )

        self.preview_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.preview_label.setMinimumSize(
            600,
            500
        )

        self.preview_label.setStyleSheet("""
            QLabel {
                background-color: #202020;
                color: white;
                border: 1px solid #555;
            }
        """)

        right_layout.addWidget(
            self.preview_label
        )

        # -------------------------------------------------
        # 현재 Frame 정보
        # -------------------------------------------------
        self.frame_info = QLabel(
            "Frame : -"
        )

        self.frame_info.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        right_layout.addWidget(
            self.frame_info
        )

        # -------------------------------------------------
        # Frame 직접 이동
        # -------------------------------------------------
        jump_layout = QHBoxLayout()

        jump_layout.addWidget(
            QLabel("Frame 번호")
        )

        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(0, 0)

        self.btn_jump = QPushButton(
            "이동"
        )
        self.btn_jump.clicked.connect(
            self.jump_to_frame
        )

        jump_layout.addWidget(
            self.frame_spin
        )
        jump_layout.addWidget(
            self.btn_jump
        )

        right_layout.addLayout(
            jump_layout
        )

        # -------------------------------------------------
        # 이전 / 다음 Frame
        # -------------------------------------------------
        nav_layout = QHBoxLayout()

        self.btn_prev = QPushButton(
            "← 이전 Frame"
        )

        self.btn_next = QPushButton(
            "다음 Frame →"
        )

        self.btn_prev.clicked.connect(
            self.previous_frame
        )

        self.btn_next.clicked.connect(
            self.next_frame
        )

        nav_layout.addWidget(
            self.btn_prev
        )
        nav_layout.addWidget(
            self.btn_next
        )

        right_layout.addLayout(
            nav_layout
        )

        # -------------------------------------------------
        # 저장
        # -------------------------------------------------
        self.btn_save = QPushButton(
            "현재 Frame 원본 해상도로 저장"
        )

        self.btn_save.clicked.connect(
            self.save_current_frame
        )

        right_layout.addWidget(
            self.btn_save
        )

        center_layout.addLayout(
            right_layout,
            2
        )

        main_layout.addLayout(
            center_layout
        )


    # =====================================================
    # Video Open
    # =====================================================
    def open_video(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "클라이밍 영상 선택",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.m4v);;All Files (*)"
        )

        if not file_path:
            return

        self.load_video(
            file_path
        )


    # =====================================================
    # Video Load
    #
    # GUI 선택 / --input 공통 사용
    # =====================================================
    def load_video(self, file_path):

        file_path = os.path.abspath(
            os.path.expanduser(file_path)
        )

        # -------------------------------------------------
        # 파일 존재 확인
        # -------------------------------------------------
        if not os.path.isfile(file_path):

            QMessageBox.critical(
                self,
                "Error",
                f"입력 영상을 찾을 수 없습니다.\n\n{file_path}"
            )

            return

        # 기존 VideoCapture 해제
        if self.cap is not None:
            self.cap.release()

        # -------------------------------------------------
        # Video Open
        # -------------------------------------------------
        self.cap = cv2.VideoCapture(
            file_path
        )

        if not self.cap.isOpened():

            QMessageBox.critical(
                self,
                "Error",
                f"영상을 열 수 없습니다.\n\n{file_path}"
            )

            self.cap = None
            return

        self.video_path = file_path

        # -------------------------------------------------
        # Video 정보
        # -------------------------------------------------
        self.total_frames = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        self.fps = self.cap.get(
            cv2.CAP_PROP_FPS
        )

        self.video_width = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        self.video_height = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        self.frame_spin.setRange(
            0,
            max(
                0,
                self.total_frames - 1
            )
        )

        video_name = os.path.basename(
            file_path
        )

        self.video_info.setText(
            f"{video_name}    |    "
            f"{self.video_width} × "
            f"{self.video_height}    |    "
            f"{self.fps:.2f} FPS    |    "
            f"{self.total_frames} frames"
        )

        # -------------------------------------------------
        # 기본적으로 약 100장의 썸네일 생성
        # -------------------------------------------------
        default_interval = max(
            1,
            self.total_frames // 100
        )

        self.interval_spin.setValue(
            default_interval
        )

        # 첫 Frame 표시
        self.show_frame(0)

        # Thumbnail 생성
        self.generate_thumbnails()


    # =====================================================
    # Thumbnail 생성
    # =====================================================
    def generate_thumbnails(self):

        if self.cap is None:
            return

        self.clear_thumbnails()

        interval = self.interval_spin.value()

        column_count = 4

        row = 0
        col = 0

        for frame_index in range(
            0,
            self.total_frames,
            interval
        ):

            self.cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            ret, frame = self.cap.read()

            if not ret:
                continue

            pixmap = self.cv_to_pixmap(
                frame,
                max_width=200,
                max_height=130
            )

            timestamp = (
                frame_index / self.fps
                if self.fps > 0
                else 0
            )

            thumbnail = ThumbnailWidget(
                frame_index,
                pixmap,
                timestamp
            )

            thumbnail.clicked.connect(
                self.thumbnail_clicked
            )

            self.thumbnail_grid.addWidget(
                thumbnail,
                row,
                col
            )

            self.thumbnail_widgets.append(
                thumbnail
            )

            col += 1

            if col >= column_count:
                col = 0
                row += 1

        # Preview 위치 복구
        self.cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            self.current_frame
        )


    # =====================================================
    # Thumbnail 삭제
    # =====================================================
    def clear_thumbnails(self):

        for widget in self.thumbnail_widgets:

            self.thumbnail_grid.removeWidget(
                widget
            )

            widget.deleteLater()

        self.thumbnail_widgets.clear()


    # =====================================================
    # Thumbnail 클릭
    # =====================================================
    def thumbnail_clicked(
        self,
        frame_index
    ):

        self.show_frame(
            frame_index
        )


    # =====================================================
    # Frame 표시
    # =====================================================
    def show_frame(
        self,
        frame_index
    ):

        if self.cap is None:
            return

        frame_index = max(
            0,
            min(
                frame_index,
                self.total_frames - 1
            )
        )

        self.cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        ret, frame = self.cap.read()

        if not ret:
            return

        self.current_frame = frame_index

        self.frame_spin.setValue(
            frame_index
        )

        timestamp = (
            frame_index / self.fps
            if self.fps > 0
            else 0
        )

        self.frame_info.setText(
            f"Frame : {frame_index}    |    "
            f"Time : {timestamp:.3f} sec    |    "
            f"Original : "
            f"{self.video_width} × "
            f"{self.video_height}"
        )

        pixmap = self.cv_to_pixmap(
            frame,
            max_width=
            self.preview_label.width() - 20,
            max_height=
            self.preview_label.height() - 20
        )

        self.preview_label.setPixmap(
            pixmap
        )


    # =====================================================
    # Frame 직접 이동
    # =====================================================
    def jump_to_frame(self):

        frame_index = self.frame_spin.value()

        self.show_frame(
            frame_index
        )


    # =====================================================
    # 이전 Frame
    # =====================================================
    def previous_frame(self):

        self.show_frame(
            self.current_frame - 1
        )


    # =====================================================
    # 다음 Frame
    # =====================================================
    def next_frame(self):

        self.show_frame(
            self.current_frame + 1
        )


    # =====================================================
    # 현재 Frame 원본 해상도로 저장
    # =====================================================
    def save_current_frame(self):

        if self.cap is None:

            QMessageBox.warning(
                self,
                "Warning",
                "먼저 영상을 열어주세요."
            )

            return

        # -------------------------------------------------
        # Video 이름
        # -------------------------------------------------
        video_name = os.path.splitext(
            os.path.basename(
                self.video_path
            )
        )[0]

        # -------------------------------------------------
        # --output 없을 때 사용할 기본 이름
        # -------------------------------------------------
        default_name = (
            f"{video_name}_frame_"
            f"{self.current_frame:06d}.png"
        )

        # =================================================
        # --output이 지정되어 있는 경우
        #
        # 항상 map_frame.png 저장
        # =================================================
        if self.output_dir:

            try:
                os.makedirs(
                    self.output_dir,
                    exist_ok=True
                )

            except OSError as e:

                QMessageBox.critical(
                    self,
                    "Output Error",
                    f"출력 디렉터리를 만들 수 없습니다.\n\n{e}"
                )

                return

            save_path = os.path.join(
                self.output_dir,
                "map_frame.png"
            )

        # =================================================
        # --output이 없는 경우
        #
        # 기존처럼 직접 저장 위치 선택
        # =================================================
        else:

            save_path, _ = QFileDialog.getSaveFileName(
                self,
                "Frame 저장",
                default_name,
                "PNG (*.png);;JPEG (*.jpg)"
            )

            if not save_path:
                return

        # -------------------------------------------------
        # 원본 Video에서 Frame 다시 읽기
        # -------------------------------------------------
        self.cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            self.current_frame
        )

        ret, frame = self.cap.read()

        if not ret:

            QMessageBox.critical(
                self,
                "Error",
                "Frame을 읽을 수 없습니다."
            )

            return

        # -------------------------------------------------
        # 원본 해상도 그대로 저장
        # -------------------------------------------------
        success = cv2.imwrite(
            save_path,
            frame
        )

        if not success:

            QMessageBox.critical(
                self,
                "Error",
                "이미지를 저장하지 못했습니다."
            )

            return

        # -------------------------------------------------
        # 저장 완료
        # -------------------------------------------------
        QMessageBox.information(
            self,
            "저장 완료",
            f"Frame {self.current_frame} 저장 완료\n\n"
            f"{self.video_width} × "
            f"{self.video_height}\n\n"
            f"{save_path}"
        )

        # -------------------------------------------------
        # 저장 완료 후 프로그램 종료
        # -------------------------------------------------
        self.close()


    # =====================================================
    # OpenCV Frame → QPixmap
    # =====================================================
    def cv_to_pixmap(
        self,
        frame,
        max_width,
        max_height
    ):

        # BGR → RGB
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        height, width, channel = rgb.shape

        bytes_per_line = (
            channel * width
        )

        qimage = QImage(
            rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(
            qimage
        )

        return pixmap.scaled(
            max_width,
            max_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )


    # =====================================================
    # 프로그램 종료
    # =====================================================
    def closeEvent(
        self,
        event
    ):

        if self.cap is not None:
            self.cap.release()

        event.accept()


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":

    # -----------------------------------------------------
    # Terminal Arguments
    # -----------------------------------------------------
    parser = argparse.ArgumentParser(
        description=(
            "COMPOSE HoldMap reference frame extractor"
        )
    )

    # -----------------------------------------------------
    # --input
    # -----------------------------------------------------
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help=(
            "입력 영상 경로. "
            "생략하면 GUI에서 영상을 선택합니다."
        )
    )

    # -----------------------------------------------------
    # --output
    # -----------------------------------------------------
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "map_frame.png를 저장할 출력 디렉터리. "
            "생략하면 GUI에서 저장 위치를 선택합니다."
        )
    )

    # Qt 자체 argument와 충돌하지 않도록
    args, qt_args = parser.parse_known_args()

    # -----------------------------------------------------
    # QApplication
    # -----------------------------------------------------
    app = QApplication(
        [sys.argv[0]] + qt_args
    )

    # -----------------------------------------------------
    # Window 생성
    # -----------------------------------------------------
    window = FrameExtractor(
        output_dir=args.output
    )

    window.show()

    # -----------------------------------------------------
    # --input이 있으면 자동으로 영상 로드
    #
    # 없으면 기존처럼 "영상 열기" 버튼 사용
    # -----------------------------------------------------
    if args.input:

        window.load_video(
            args.input
        )

    sys.exit(
        app.exec()
    )