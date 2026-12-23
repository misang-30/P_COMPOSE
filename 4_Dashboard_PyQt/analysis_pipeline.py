# -*- coding: utf-8 -*-
"""
[11/18 추가] (최강 / Claude) 분석 단계를 객체로 나눈 모듈. dashboard_v1_4.py 가 가져다 쓴다.

구성
----
AnalysisContext   : 영상 하나에 대한 경로 묶음 (영상, output/<영상>, holdmap 폴더 ...)
AnalysisStage     : 단계 하나 = 이름, 안내 문구, 조작 키, 실행 명령, 입력·결과 파일, 끝난 뒤 대시보드가 불러올 것
  FrameSelectStage / HoldMapStage / ClimberTrackStage / PoseStage / ContactStage
AnalysisRunner    : 고른 단계들을 순서대로 하나씩 QProcess 로 실행하고 신호로 알린다 (화면 코드 없음)
AnalysisPlanDialog: 분석 시작 전에 단계별 완료 여부를 보여 주고, 실행할 단계를 고르는 창

실행 명령(스크립트·인자)은 v1.4 build_analysis_stages 와 같다. 홀드 선택 단계(hold_multi_extractor.py)는 바꾸지 않았다.
새로 생긴 동작
  - 각 단계의 결과 파일로 완료 여부를 판단 -> 이어 하기, 특정 단계만 다시 실행
  - 단계가 정상 종료(exit 0)했는데 결과 파일이 없으면 실패로 처리 (예: 창을 저장하지 않고 닫음)
  - 앞 단계 결과가 없는데 뒤 단계만 고르면 실행 전에 알려 줌
  - 단계 안내 창에 그 프로그램의 조작 키를 같이 보여 줌
"""
import sys
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QObject, QProcess, pyqtSignal, Qt, QUrl
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, QPushButton, QGridLayout, QFrame, QWidget, QSlider,
)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget


# ============================================================
# 1. 영상 하나의 경로 묶음
# ============================================================
@dataclass(frozen=True)
class AnalysisContext:
    project_root: Path
    video_path: Path
    python: str = sys.executable

    @property
    def video_stem(self):
        return self.video_path.stem

    @property
    def output_dir(self):
        return self.project_root / 'output' / self.video_stem

    @property
    def holdmap_dir(self):
        return self.output_dir / 'holdmap'

    def resolve(self, *relative_candidates):
        """앞에서부터 있는 스크립트를 쓰고, 없으면 첫 후보 경로 (v1.4 resolve_script 와 같음)"""
        for relative in relative_candidates:
            path = self.project_root / relative
            if path.is_file():
                return path
        return self.project_root / relative_candidates[0]


# ============================================================
# 2. 단계
# ============================================================
class AnalysisStage:
    """단계 하나. 하위 클래스가 script / args / outputs 를 정한다"""
    key = ''
    title = ''
    guide = ''                 # 시작 전에 보여 줄 안내 (v1.4 message 와 같은 문구)
    controls = ()              # (키, 설명) 목록. 안내 창에 같이 표시
    interactive = False        # 사용자가 창에서 조작해야 하는 단계
    loading = False            # 오래 걸려 대기 창을 띄우는 단계
    loads = None               # 끝난 뒤 대시보드가 불러올 것: 'holdmap' | 'pose' | 'contact'

    def script(self, ctx):
        raise NotImplementedError

    def args(self, ctx):
        raise NotImplementedError

    def cwd(self, ctx):
        return self.script(ctx).parent

    def outputs(self, ctx):
        """이 단계가 끝났다는 증거가 되는 파일"""
        return []

    def inputs(self, ctx):
        """실행에 필요한 앞 단계 결과 (영상 자체는 제외)"""
        return []

    def required_files(self, ctx):
        """실행 전에 있어야 하는 프로그램·모델 파일"""
        return [self.script(ctx)]

    def is_done(self, ctx):
        outs = self.outputs(ctx)
        return bool(outs) and all(Path(p).is_file() for p in outs)

    def command(self, ctx):
        """QProcess.start(program, arguments) 에 넘길 값"""
        return ctx.python, [str(self.script(ctx))] + [str(a) for a in self.args(ctx)]

    def guide_text(self):
        lines = [self.guide]
        if self.controls:
            lines += ['', '[조작]'] + ['  %s : %s' % (k, v) for k, v in self.controls]
        return '\n'.join(lines)

    def __repr__(self):
        return '<%s %s>' % (type(self).__name__, self.key)


class FrameSelectStage(AnalysisStage):
    key = 'frame'
    title = 'Hold Map 기준 Frame 선택'
    guide = '홀드맵이 잘 보이는 프레임을 골라주세요.'
    controls = (('썸네일 클릭', '그 프레임 미리 보기'),
                ('Frame 번호', '번호 입력 후 [이동]'),
                ('이전/다음', '한 프레임씩 이동'),
                ('저장 버튼', '[현재 Frame 원본 해상도로 저장] -> 다음 단계로'))
    interactive = True

    def script(self, ctx):
        return ctx.resolve(Path('1_HoldMap') / 'holdMap_Frame_extractor_cli.py', Path('1_HoldMap') / 'holdMap_Frame_extractor.py')

    def args(self, ctx):
        return ['--input', ctx.video_path, '--output', ctx.holdmap_dir]

    def outputs(self, ctx):
        return [ctx.holdmap_dir / 'map_frame.png']


class HoldMapStage(AnalysisStage):
    key = 'holdmap'
    title = 'Hold 선택 및 Hold Map 생성'
    guide = '사용할 홀드를 전부 골라주세요.'
    controls = (('좌클릭', '새 홀드'), ('우클릭', '기존 홀드 선택'), ('1~9 / 0', '선택 홀드를 그룹 G01~G10 으로'),
                ('N', '새 그룹'), ('D', '선택 홀드 삭제'), ('U', '마지막 홀드 삭제'), ('R', '전체 초기화'),
                ('G', '그룹 표시 켜기/끄기'), ('S', '저장 -> 다음 단계로'), ('ESC', '저장하지 않고 종료'))
    interactive = True
    loads = 'holdmap'
    reference_video = True     # [11/18 추가] 이 단계 동안 왼쪽에 참고 영상 창을 띄운다 (대시보드가 처리)

    def __init__(self, window_geometry=None):
        # [11/18 추가] (x, y, w, h): 홀드 창을 이 영역에 맞춰 크게 띄운다. None 이면 기존과 같은 명령
        self.window_geometry = window_geometry

    def script(self, ctx):
        return ctx.resolve(Path('2_Hold_Usage') / 'hold_multi_extractor.py', Path('1_HoldMap') / 'hold_multi_extractor.py')

    def args(self, ctx):
        out = ['--image', ctx.holdmap_dir / 'map_frame.png', '--output', ctx.holdmap_dir]
        if self.window_geometry:
            out += ['--window-geometry', ','.join(str(int(v)) for v in self.window_geometry)]
        return out

    def inputs(self, ctx):
        return [ctx.holdmap_dir / 'map_frame.png']

    def outputs(self, ctx):
        return [ctx.holdmap_dir / 'hold_map.json']


class ClimberTrackStage(AnalysisStage):
    key = 'climber'
    title = 'Climber Tracking'
    guide = '클라이머를 드래그하여 선택해주세요.'
    controls = (('왼쪽 드래그', '클라이머 박스 지정'), ('ENTER', '추적 시작'), ('R', '다시 지정'), ('ESC', '취소'))
    interactive = True

    def script(self, ctx):
        return ctx.resolve(Path('5_Climber_Detector') / 'sam2_person_tracker.py')

    def args(self, ctx):
        return ['--video', ctx.video_path, '--output', ctx.output_dir, '--chunk-size', '400', '--frame-step', '1']

    def outputs(self, ctx):
        return [ctx.output_dir / 'climberBBox' / ('%s_bbox.json' % ctx.video_stem)]


class PoseStage(AnalysisStage):
    key = 'pose'
    title = 'SAM 3D Body 자세 추정'
    guide = '클라이머의 자세를 추정합니다.'
    loading = True
    loads = 'pose'
    frame_stride = 6           # v1.4 와 같은 값

    def _ckpt_dir(self, ctx):
        return ctx.project_root / 'sam-3d-body-main' / 'checkpoints' / 'sam-3d-body-dinov3'

    def script(self, ctx):
        return ctx.resolve(Path('sam-3d-body-main') / 'noDetect_video_demo.py')

    def args(self, ctx):
        d = self._ckpt_dir(ctx)
        return ['--sequence_dir', ctx.output_dir, '--video', ctx.video_path, '--checkpoint_path', d / 'model.ckpt',
                '--mhr_path', d / 'assets' / 'mhr_model.pt', '--frame_stride', str(self.frame_stride), '--overwrite']

    def required_files(self, ctx):
        d = self._ckpt_dir(ctx)
        return [self.script(ctx), d / 'model.ckpt', d / 'assets' / 'mhr_model.pt']

    def inputs(self, ctx):
        return ClimberTrackStage().outputs(ctx)

    def outputs(self, ctx):
        return [ctx.output_dir / 'metadata.json']


class ContactStage(AnalysisStage):
    key = 'contact'
    title = '손발-홀드 접촉 판정'
    guide = '손발과 홀드의 접촉을 판정합니다.'
    loads = 'contact'

    def script(self, ctx):
        return ctx.resolve(Path('2_Hold_Usage') / '_2_Learned' / 'learned_contact.py')

    def args(self, ctx):
        return ['--input', ctx.output_dir]

    def inputs(self, ctx):
        return HoldMapStage().outputs(ctx) + PoseStage().outputs(ctx)

    def outputs(self, ctx):
        return [ctx.output_dir / 'hold_usage' / 'hold_usage_prediction_learned.json']


def default_stages():
    """v1.4 와 같은 순서"""
    return [FrameSelectStage(), HoldMapStage(), ClimberTrackStage(), PoseStage(), ContactStage()]


def plan_problems(ctx, stages, selected):
    """고른 단계로 실행할 수 있는지 확인 -> 문제 문장 목록 (빈 목록이면 실행 가능)
    - 프로그램·모델 파일이 없는 단계
    - 앞 단계 결과가 필요한데, 그 결과가 없고 앞 단계도 고르지 않은 경우"""
    out = []
    chosen = [s for s in stages if s.key in selected]
    for s in chosen:
        for p in s.required_files(ctx):
            if not Path(p).is_file():
                out.append('[%s] 파일 없음: %s' % (s.title, p))
    for i, s in enumerate(stages):
        if s.key not in selected:
            continue
        for p in s.inputs(ctx):
            if Path(p).is_file():
                continue
            makers = [t for t in stages[:i] if t.key in selected and Path(p) in [Path(x) for x in t.outputs(ctx)]]
            if not makers:
                maker = next((t.title for t in stages if Path(p) in [Path(x) for x in t.outputs(ctx)]), '앞 단계')
                out.append('[%s] 필요한 결과가 없습니다: %s -> "%s" 단계도 선택하세요' % (s.title, Path(p).name, maker))
    return out


# ============================================================
# 3. 실행기 (화면 코드 없음)
# ============================================================
class AnalysisRunner(QObject):
    """단계 목록을 순서대로 하나씩 실행한다. 한 번에 프로세스 하나만 살아 있다.
    before_stage: 단계 시작 직전에 부르는 함수 (stage, index, total) -> bool. False 면 중지 (안내 창용)"""
    log = pyqtSignal(str)
    stage_started = pyqtSignal(int, int, object)       # 순번(0부터), 전체 수, 단계
    stage_finished = pyqtSignal(int, int, object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()
    stopped = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ctx = None
        self.stages = []
        self.index = 0
        self.process = None
        self.running = False
        self.before_stage = None

    # ---------------------------------------------------- 공개 함수
    def start(self, ctx, stages):
        if self.running:
            return False
        self.ctx, self.stages, self.index, self.running = ctx, list(stages), 0, True
        self._next()
        return True

    @property
    def current(self):
        return self.stages[self.index] if self.running and self.index < len(self.stages) else None

    def stop(self, wait_ms=1500):
        """사용자 중지: 실행 중인 프로세스를 끝내고 stopped 신호"""
        if not self.running:
            return
        self.running = False
        self._kill(wait_ms, gentle=True)
        self.stopped.emit()

    def kill(self):
        """창 닫기 등: 신호 없이 정리"""
        self.running = False
        self._kill(1000, gentle=True)

    # ---------------------------------------------------- 내부
    def _next(self):
        if not self.running:
            return
        if self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning:
            self.log.emit('[WAIT] 현재 분석 단계가 아직 종료되지 않았습니다.')
            return
        if self.index >= len(self.stages):
            self.running = False
            self.finished.emit()
            return
        stage, n = self.stages[self.index], len(self.stages)
        if self.before_stage is not None and not self.before_stage(stage, self.index, n):
            self.stop()
            return
        if not self.running:                             # 안내 창이 떠 있는 동안 중지된 경우
            return
        program, args = stage.command(self.ctx)
        self.log.emit('')
        self.log.emit('[%d/%d] %s' % (self.index + 1, n, stage.title))
        self.log.emit('$ ' + program + ' ' + ' '.join(args))
        self.log.emit('-' * 40)
        self.stage_started.emit(self.index, n, stage)
        p = QProcess(self)
        self.process = p
        p.setWorkingDirectory(str(stage.cwd(self.ctx)))
        p.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        p.readyReadStandardOutput.connect(self._read_out)
        p.readyReadStandardError.connect(self._read_err)
        p.finished.connect(lambda code, status, p=p: self._on_finished(p, code, status))
        p.errorOccurred.connect(lambda error, p=p: self._on_error(p, error))
        p.start(program, args)

    def _read(self, raw):
        data = bytes(raw).decode('utf-8', errors='replace')
        if data:
            self.log.emit(data)

    def _read_out(self):
        if self.process is not None:
            self._read(self.process.readAllStandardOutput())

    def _read_err(self):
        if self.process is not None:
            self._read(self.process.readAllStandardError())

    def _on_finished(self, p, exit_code, exit_status):
        if not self.running or p is not self.process:
            return
        self._read_out(); self._read_err()
        stage, n = self.stages[self.index], len(self.stages)
        self._drop_process()
        if exit_code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self._fail('%s 실행 실패\nExit code: %s' % (stage.title, exit_code))
            return
        missing = [str(p) for p in stage.outputs(self.ctx) if not Path(p).is_file()]
        if missing:
            self._fail('%s 단계가 끝났지만 결과 파일이 없습니다.\n(창에서 저장하지 않고 닫았을 수 있습니다)\n\n%s' % (stage.title, '\n'.join(missing)))
            return
        self.log.emit('[완료] ' + stage.title)
        self.stage_finished.emit(self.index, n, stage)
        self.index += 1
        self._next()

    def _on_error(self, p, error):
        if not self.running or p is not self.process:
            return
        if error == QProcess.ProcessError.Crashed:       # 비정상 종료는 finished 에서 처리된다
            return
        stage = self.current
        self._drop_process()
        self._fail('%s 실행 중 QProcess 오류가 발생했습니다.\n%s' % (stage.title if stage else '분석 프로그램', error))

    def _fail(self, message):
        self.running = False
        self.failed.emit(message)

    def _drop_process(self):
        p, self.process = self.process, None
        if p is not None:
            for sig in (p.readyReadStandardOutput, p.readyReadStandardError, p.finished, p.errorOccurred):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            p.deleteLater()

    def _kill(self, wait_ms, gentle):
        p = self.process
        if p is None:
            return
        for sig in (p.finished, p.errorOccurred):
            try:
                sig.disconnect()
            except Exception:
                pass
        if p.state() != QProcess.ProcessState.NotRunning:
            if gentle:
                p.terminate()
            if not p.waitForFinished(wait_ms):
                p.kill(); p.waitForFinished(500)
        self._drop_process()


# ============================================================
# 4. 실행할 단계 고르기 창
# ============================================================
class AnalysisPlanDialog(QDialog):
    """단계별 완료 여부를 보여 주고 실행할 단계를 고른다. 기본 선택 = 아직 결과가 없는 단계 (이어 하기)"""

    def __init__(self, ctx, stages, parent=None):
        super().__init__(parent)
        self.ctx, self.stages = ctx, stages
        self.setWindowTitle('분석 단계 선택')
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        head = QLabel('영상: %s\n결과 폴더: %s' % (ctx.video_path.name, ctx.output_dir))
        head.setWordWrap(True)
        lay.addWidget(head)
        grid = QGridLayout()
        grid.addWidget(QLabel('실행'), 0, 0); grid.addWidget(QLabel('단계'), 0, 1); grid.addWidget(QLabel('상태'), 0, 2)
        self.checks = {}
        for i, s in enumerate(stages, 1):
            done = s.is_done(ctx)
            cb = QCheckBox()
            cb.setChecked(not done)
            cb.stateChanged.connect(self._refresh)
            self.checks[s.key] = cb
            name = QLabel('%d. %s%s' % (i, s.title, '  (직접 조작)' if s.interactive else ''))
            st = QLabel('완료됨' if done else '결과 없음')
            st.setStyleSheet('color: %s;' % ('#7ee787' if done else '#ffb454'))
            grid.addWidget(cb, i, 0, Qt.AlignmentFlag.AlignCenter); grid.addWidget(name, i, 1); grid.addWidget(st, i, 2)
        lay.addLayout(grid)
        line = QFrame(); line.setFrameShape(QFrame.Shape.HLine); lay.addWidget(line)
        self.note = QLabel(); self.note.setWordWrap(True); lay.addWidget(self.note)
        quick = QHBoxLayout()
        b_all = QPushButton('처음부터 전부'); b_all.clicked.connect(lambda: self._set(lambda s: True))
        b_rest = QPushButton('이어서 (결과 없는 단계만)'); b_rest.clicked.connect(lambda: self._set(lambda s: not s.is_done(self.ctx)))
        quick.addWidget(b_all); quick.addWidget(b_rest); quick.addStretch(1)
        lay.addLayout(quick)
        btns = QHBoxLayout(); btns.addStretch(1)
        self.ok = QPushButton('선택한 단계 실행'); self.ok.clicked.connect(self.accept)
        cancel = QPushButton('취소'); cancel.clicked.connect(self.reject)
        btns.addWidget(self.ok); btns.addWidget(cancel)
        lay.addLayout(btns)
        self._refresh()

    def _set(self, rule):
        for s in self.stages:
            self.checks[s.key].setChecked(bool(rule(s)))
        self._refresh()

    def selected_keys(self):
        return [s.key for s in self.stages if self.checks[s.key].isChecked()]

    def selected_stages(self):
        keys = set(self.selected_keys())
        return [s for s in self.stages if s.key in keys]

    def _refresh(self, *_):
        keys = self.selected_keys()
        probs = plan_problems(self.ctx, self.stages, keys) if keys else ['실행할 단계를 하나 이상 선택하세요.']
        self.ok.setEnabled(not probs)
        if probs:
            self.note.setStyleSheet('color: #ff7b72;'); self.note.setText('\n'.join(probs))
        else:
            redo = [s.title for s in self.stages if s.key in keys and s.is_done(self.ctx)]
            self.note.setStyleSheet('')
            self.note.setText('다시 실행하면 기존 결과를 덮어씁니다: ' + ', '.join(redo) if redo else '선택한 단계를 순서대로 실행합니다.')


# ============================================================
# 5. [11/18 추가] 참고 영상 창: 홀드를 찍는 동안 왼쪽에서 같은 영상을 반복 재생
# ============================================================
def split_screen(x, y, w, h, left_ratio=1 / 3, title_bar=40):
    """사용 가능한 화면 영역 -> (참고 영상 영역, 홀드 창 영역). 홀드 창은 제목 표시줄 높이만큼 뺀다"""
    lw = int(w * left_ratio)
    return (x, y, lw, h), (x + lw, y, w - lw, max(200, h - title_bar))


def hold_pair_layout(x, y, w, h, img_w, img_h, fill=0.65, panel_w=340, title_bar=32, left_ratio=1 / 3):
    """[11/18 추가, 11/18 오후 수정] 참고 영상과 홀드 창을 나란히 붙이는 배치. 두 창 모두 제목 표시줄이 있어 끌어 옮길 수 있다.
    화면 영역 (x, y, w, h) 가운데 fill 비율(기본 65%) 영역 안에서:
      홀드 창 = 그림(img_w x img_h) + 조원 패널(panel_w) 비율을 유지해 오른쪽 (1 - left_ratio) 폭에 맞춤
      참고 영상 = 홀드 창 바로 왼쪽, 내용 높이를 홀드 창과 같게
    세로 영상(그림이 세로로 긴 경우)은 높이가 먼저 차므로 fill 이 곧 화면 높이 비율이 된다.
    반환 (참고 영상 내용 x, y, w, h), (홀드 창 x, y, w, h)
      참고 영상은 Qt setGeometry(내용 영역) 용이라 제목 표시줄 높이만큼 아래에서 시작한다.
      홀드 창 w, h 는 그림 영역 크기 (--window-geometry 로 넘김). 창 위치는 운영체제가 무시할 수 있다 (WSL Wayland)"""
    rw, rh = int(w * fill), int(h * fill)
    ref_w = int(rw * left_ratio)
    dw, dh = img_w + panel_w, img_h
    s = min((rw - ref_w) / dw, (rh - title_bar) / dh)
    hw, hh = int(dw * s), int(dh * s)
    x0 = x + (w - (ref_w + hw)) // 2
    y0 = y + (h - (hh + title_bar)) // 2
    return (x0, y0 + title_bar, ref_w, hh), (x0 + ref_w, y0, hw, hh)


class JumpSlider(QSlider):
    """클릭한 위치로 바로 이동하는 진행 바"""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            ratio = min(1.0, max(0.0, event.position().x() / max(1, self.width())))
            self.setValue(int(round(self.minimum() + ratio * (self.maximum() - self.minimum()))))
            self.sliderMoved.emit(self.value())
            event.accept()
            return
        super().mousePressEvent(event)


class ReferenceVideoWindow(QWidget):
    """같은 영상을 소리 없이 반복 재생. 재생/정지, 진행 바(클릭 위치로 이동), 0.5배속/1배속, 5초 앞뒤"""

    def __init__(self, video_path, geometry=None, parent=None, frameless=False):
        # [11/18 수정] frameless: 홀드 창 옆에 틈 없이 붙일 때 제목 표시줄 없이 띄운다
        flags = Qt.WindowType.Window | (Qt.WindowType.FramelessWindowHint if frameless else Qt.WindowType.Widget)
        super().__init__(parent, flags)
        self.setWindowTitle('참고 영상 - 손발이 닿은 홀드를 오른쪽 창에서 찍으세요')
        lay = QVBoxLayout(self); lay.setContentsMargins(6, 6, 6, 6)
        hint = QLabel('영상을 보며 손발이 닿은 홀드를 오른쪽 창에서 찍으세요. 카메라가 고정이라 같은 위치입니다.')
        hint.setWordWrap(True); lay.addWidget(hint)
        self.video = QVideoWidget(); lay.addWidget(self.video, 1)
        self.slider = JumpSlider(Qt.Orientation.Horizontal)
        self.time = QLabel('00:00 / 00:00')
        bar = QHBoxLayout(); bar.addWidget(self.slider, 1); bar.addWidget(self.time); lay.addLayout(bar)
        row = QHBoxLayout(); lay.addLayout(row)
        self.play_btn = QPushButton('정지'); self.play_btn.clicked.connect(self.toggle)
        back = QPushButton('-5초'); back.clicked.connect(lambda: self.seek_by(-5000))
        fwd = QPushButton('+5초'); fwd.clicked.connect(lambda: self.seek_by(5000))
        self.slow_btn = QPushButton('0.5배속'); self.slow_btn.setCheckable(True); self.slow_btn.toggled.connect(self.set_slow)
        for wdg in (self.play_btn, back, fwd, self.slow_btn):
            row.addWidget(wdg)
        row.addStretch(1)
        self.audio = QAudioOutput(self); self.audio.setMuted(True)
        self.player = QMediaPlayer(self); self.player.setAudioOutput(self.audio); self.player.setVideoOutput(self.video)
        self.player.setLoops(QMediaPlayer.Loops.Infinite)
        self.player.durationChanged.connect(lambda d: self.slider.setRange(0, max(0, d)))
        self.player.positionChanged.connect(self._pos)
        self.slider.sliderMoved.connect(self.player.setPosition)
        self.player.setSource(QUrl.fromLocalFile(str(video_path)))
        if geometry:
            self.setGeometry(*[int(v) for v in geometry])

    @staticmethod
    def _fmt(ms):
        s = max(0, int(ms // 1000)); return '%02d:%02d' % (s // 60, s % 60)

    def _pos(self, ms):
        if not self.slider.isSliderDown():
            self.slider.blockSignals(True); self.slider.setValue(ms); self.slider.blockSignals(False)
        self.time.setText('%s / %s' % (self._fmt(ms), self._fmt(self.player.duration())))

    def start(self):
        self.show(); self.raise_(); self.player.play(); self.play_btn.setText('정지')

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause(); self.play_btn.setText('재생')
        else:
            self.player.play(); self.play_btn.setText('정지')

    def seek_by(self, ms):
        self.player.setPosition(max(0, min(self.player.duration(), self.player.position() + ms)))

    def set_slow(self, on):
        self.player.setPlaybackRate(0.5 if on else 1.0)

    def closeEvent(self, event):
        self.player.stop()
        super().closeEvent(event)

