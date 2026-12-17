#!/usr/bin/env python3
"""Resizable interactive player for FAST-LIVO2 demo recordings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from PyQt5.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QCursor,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)


SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def format_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class VideoSurface(QLabel):
    clicked = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background: #07090c;")
        self.setMouseTracking(True)
        # Remote-desktop viewers do not always composite X11 hardware cursors
        # over rapidly repainted video widgets.  Draw the cursor into this
        # widget instead so it is part of the same framebuffer as the video.
        self.setCursor(Qt.BlankCursor)
        self._cursor_position: QPointF | None = None
        self._source_pixmap: QPixmap | None = None

    def set_frame(self, image: QImage) -> None:
        self._source_pixmap = QPixmap.fromImage(image)
        self._fit_frame()

    def _fit_frame(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        self.setPixmap(
            self._source_pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        self._fit_frame()

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().paintEvent(event)
        if self._cursor_position is None:
            return
        x = float(self._cursor_position.x())
        y = float(self._cursor_position.y())
        arrow = QPolygonF(
            [
                QPointF(x, y),
                QPointF(x + 1.5, y + 23.0),
                QPointF(x + 7.0, y + 17.5),
                QPointF(x + 12.0, y + 27.0),
                QPointF(x + 16.0, y + 24.8),
                QPointF(x + 11.0, y + 15.5),
                QPointF(x + 19.0, y + 15.0),
            ]
        )
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(QColor("#050607"), 4.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(QColor("#ffffff"))
        painter.drawPolygon(arrow)
        painter.setPen(QPen(QColor("#00d5d8"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPolygon(arrow)
        painter.end()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._cursor_position = QPointF(event.localPos())
        self.update()
        super().mouseMoveEvent(event)

    def enterEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._cursor_position = QPointF(self.mapFromGlobal(QCursor.pos()))
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._cursor_position = None
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._cursor_position = QPointF(event.localPos())
        self.update()
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class DemoPlayer(QMainWindow):
    def __init__(self, video_path: Path, autoplay: bool = True) -> None:
        super().__init__()
        self.setCursor(Qt.ArrowCursor)
        self.video_path = video_path
        self.capture: cv2.VideoCapture | None = None
        self.fps = 30.0
        self.frame_count = 0
        self.current_frame = 0
        self.speed = 1.0
        self.drag_was_playing = False

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._next_frame)

        self.video = VideoSurface()
        self.video.clicked.connect(self.toggle_playback)

        self.open_button = QPushButton("Open")
        self.back_button = QPushButton("−5s")
        self.play_button = QPushButton("Play")
        self.forward_button = QPushButton("+5s")
        self.fullscreen_button = QPushButton("Fullscreen")
        self.speed_box = QComboBox()
        for speed in SPEEDS:
            self.speed_box.addItem(f"{speed:g}×", speed)
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))

        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setTracking(True)
        self.position_slider.setSingleStep(1)
        self.position_slider.setPageStep(30)
        self.position_slider.sliderPressed.connect(self._begin_seek)
        self.position_slider.sliderMoved.connect(self._preview_seek_time)
        self.position_slider.sliderReleased.connect(self._finish_seek)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(112)
        self.time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.hint_label = QLabel("Click video / Space: pause   ·   ←/→: seek   ·   F: fullscreen")
        self.hint_label.setObjectName("hint")

        self.open_button.clicked.connect(self.open_dialog)
        self.back_button.clicked.connect(lambda: self.seek_relative(-5.0))
        self.play_button.clicked.connect(self.toggle_playback)
        self.forward_button.clicked.connect(lambda: self.seek_relative(5.0))
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        self.speed_box.currentIndexChanged.connect(self._change_speed)

        controls = QHBoxLayout()
        controls.setContentsMargins(12, 8, 12, 4)
        controls.setSpacing(8)
        controls.addWidget(self.open_button)
        controls.addWidget(self.back_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.forward_button)
        controls.addSpacing(8)
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self.speed_box)
        controls.addWidget(self.position_slider, 1)
        controls.addWidget(self.time_label)
        controls.addWidget(self.fullscreen_button)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(0)
        layout.addWidget(self.video, 1)
        layout.addLayout(controls)
        layout.addWidget(self.hint_label, alignment=Qt.AlignCenter)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.setWindowTitle("FAST-LIVO2 Interactive Replay")
        self.setMinimumSize(760, 500)
        self.resize(1280, 800)
        self._apply_style()
        self._install_shortcuts()

        self.open_video(video_path, autoplay=autoplay)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #11151b; color: #e8eef5; }
            QPushButton, QComboBox {
                background: #252d38; border: 1px solid #3a4655;
                border-radius: 5px; padding: 6px 11px; min-height: 20px;
            }
            QPushButton:hover, QComboBox:hover { border-color: #00d5d8; }
            QPushButton:pressed { background: #17232a; }
            QSlider::groove:horizontal {
                height: 6px; background: #303944; border-radius: 3px;
            }
            QSlider::sub-page:horizontal { background: #00c9cd; border-radius: 3px; }
            QSlider::handle:horizontal {
                width: 16px; margin: -5px 0; border-radius: 8px;
                background: #f6bf3a; border: 1px solid #fff0b0;
            }
            QLabel#hint { color: #8795a6; padding-top: 2px; }
            """
        )

    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_playback)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.seek_relative(-5.0))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.seek_relative(5.0))
        QShortcut(QKeySequence("F"), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_dialog)

    def open_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open FAST-LIVO2 replay video",
            str(self.video_path.parent),
            "Video (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if selected:
            self.open_video(Path(selected), autoplay=True)

    def open_video(self, path: Path, autoplay: bool) -> None:
        path = path.expanduser().resolve()
        if not path.is_file():
            QMessageBox.critical(self, "Cannot open", f"File does not exist:\n{path}")
            return
        candidate = cv2.VideoCapture(str(path))
        if not candidate.isOpened():
            QMessageBox.critical(self, "Cannot open", f"Cannot decode video:\n{path}")
            return

        self.pause()
        if self.capture is not None:
            self.capture.release()
        self.capture = candidate
        self.video_path = path
        self.fps = candidate.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = max(1, int(candidate.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.position_slider.setRange(0, self.frame_count - 1)
        self.current_frame = 0
        self.setWindowTitle(f"FAST-LIVO2 Interactive Replay — {path.name}")
        self._seek_to_frame(0)
        if autoplay:
            self.play()

    def _timer_interval_ms(self) -> int:
        return max(1, int(round(1000.0 / max(1e-3, self.fps * self.speed))))

    def play(self) -> None:
        if self.capture is None:
            return
        if self.current_frame >= self.frame_count - 1:
            self._seek_to_frame(0)
        self.timer.start(self._timer_interval_ms())
        self.play_button.setText("Pause")
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def pause(self) -> None:
        self.timer.stop()
        self.play_button.setText("Play")
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

    def toggle_playback(self) -> None:
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def _next_frame(self) -> None:
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.pause()
            self.current_frame = self.frame_count - 1
            self._update_position()
            return
        decoded_index = max(0, int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self.current_frame = min(decoded_index, self.frame_count - 1)
        self._display_frame(frame)
        self._update_position()

    def _display_frame(self, frame) -> None:  # type: ignore[no-untyped-def]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format_RGB888
        ).copy()
        self.video.set_frame(image)

    def _seek_to_frame(self, frame_index: int) -> None:
        if self.capture is None:
            return
        frame_index = min(max(0, int(frame_index)), self.frame_count - 1)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.capture.read()
        if not ok:
            return
        self.current_frame = frame_index
        self._display_frame(frame)
        self._update_position()

    def seek_relative(self, seconds: float) -> None:
        was_playing = self.timer.isActive()
        self.timer.stop()
        target = self.current_frame + int(round(seconds * self.fps))
        self._seek_to_frame(target)
        if was_playing:
            self.play()

    def _begin_seek(self) -> None:
        self.drag_was_playing = self.timer.isActive()
        self.timer.stop()

    def _preview_seek_time(self, frame_index: int) -> None:
        self.time_label.setText(
            f"{format_time(frame_index / self.fps)} / "
            f"{format_time((self.frame_count - 1) / self.fps)}"
        )

    def _finish_seek(self) -> None:
        self._seek_to_frame(self.position_slider.value())
        if self.drag_was_playing:
            self.play()

    def _change_speed(self) -> None:
        selected = self.speed_box.currentData()
        self.speed = float(selected if selected is not None else 1.0)
        if self.timer.isActive():
            self.timer.start(self._timer_interval_ms())

    def _update_position(self) -> None:
        if not self.position_slider.isSliderDown():
            self.position_slider.setValue(self.current_frame)
        current = self.current_frame / self.fps
        total = (self.frame_count - 1) / self.fps
        self.time_label.setText(f"{format_time(current)} / {format_time(total)}")

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.fullscreen_button.setText("Fullscreen")
        else:
            self.showFullScreen()
            self.fullscreen_button.setText("Exit fullscreen")
        # Re-apply the visible cursor after the window manager changes the
        # native window during a fullscreen transition.
        self.setCursor(Qt.ArrowCursor)
        self.video.setCursor(Qt.BlankCursor)

    def enterEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        # A native fullscreen transition can replace the X11 cursor on some
        # window managers.  Restore it as soon as the pointer enters again.
        self.setCursor(Qt.ArrowCursor)
        self.video.setCursor(Qt.BlankCursor)
        super().enterEvent(event)

    def keyPressEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.toggle_fullscreen()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
        super().closeEvent(event)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resizable FAST-LIVO2 demo player with seek, pause and speed controls"
    )
    parser.add_argument("video", type=Path, help="MP4 or other OpenCV-readable video")
    parser.add_argument("--paused", action="store_true", help="Open on the first frame without autoplay")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    app.setApplicationName("FAST-LIVO2 Interactive Replay")
    palette = app.palette()
    palette.setColor(QPalette.Window, QColor("#11151b"))
    palette.setColor(QPalette.WindowText, QColor("#e8eef5"))
    app.setPalette(palette)
    player = DemoPlayer(args.video, autoplay=not args.paused)
    player.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
