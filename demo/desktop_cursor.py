#!/usr/bin/env python3
"""Draw a click-through cursor inside a native X11 application window.

Some remote-desktop capture paths record application pixels but omit the X11
hardware cursor plane.  This helper attaches one fixed, shaped child surface
to the target window and paints a software copy of the cursor there.  Both its
bounding shape and input shape are managed explicitly: only the painted cursor
pixels exist, while the input shape is always empty.  This avoids relying on
WSLg/Electron alpha compositing and cannot cover the application with a
transparent surface that a compositor might incorrectly render as black.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import sys
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_short,
    c_uint,
    c_ulong,
    c_ushort,
    c_void_p,
    cast,
)

from PyQt5.QtCore import QLockFile, QPoint, QRect, QStandardPaths, Qt, QTimer
from PyQt5.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QRegion
from PyQt5.QtWidgets import QApplication, QWidget


class XClassHint(Structure):
    _fields_ = [("res_name", c_void_p), ("res_class", c_void_p)]


class XRectangle(Structure):
    _fields_ = [
        ("x", c_short),
        ("y", c_short),
        ("width", c_ushort),
        ("height", c_ushort),
    ]


class X11WindowBridge:
    """Discover the target and attach an input-transparent child window."""

    SHAPE_BOUNDING = 0
    SHAPE_INPUT = 2
    SHAPE_SET = 0
    YX_BANDED = 3

    def __init__(self, target_window: int | None, target_class: str) -> None:
        self.x11 = ctypes.CDLL("libX11.so.6")
        self.xext = ctypes.CDLL("libXext.so.6")
        self._configure_prototypes()

        display_name = os.environ.get("DISPLAY", ":0").encode()
        self.display = self.x11.XOpenDisplay(display_name)
        if not self.display:
            raise RuntimeError(f"Cannot open X11 display {display_name.decode()}")
        self.root = int(self.x11.XDefaultRootWindow(self.display))

        if target_window is None:
            self.target = self._find_largest_class_window(target_class)
        else:
            self.target = target_window
            self.geometry(self.target)

    def _configure_prototypes(self) -> None:
        self.x11.XOpenDisplay.argtypes = [c_char_p]
        self.x11.XOpenDisplay.restype = c_void_p
        self.x11.XCloseDisplay.argtypes = [c_void_p]
        self.x11.XDefaultRootWindow.argtypes = [c_void_p]
        self.x11.XDefaultRootWindow.restype = c_ulong
        self.x11.XQueryTree.argtypes = [
            c_void_p,
            c_ulong,
            POINTER(c_ulong),
            POINTER(c_ulong),
            POINTER(POINTER(c_ulong)),
            POINTER(c_uint),
        ]
        self.x11.XQueryTree.restype = c_int
        self.x11.XGetClassHint.argtypes = [c_void_p, c_ulong, POINTER(XClassHint)]
        self.x11.XGetClassHint.restype = c_int
        self.x11.XGetGeometry.argtypes = [
            c_void_p,
            c_ulong,
            POINTER(c_ulong),
            POINTER(c_int),
            POINTER(c_int),
            POINTER(c_uint),
            POINTER(c_uint),
            POINTER(c_uint),
            POINTER(c_uint),
        ]
        self.x11.XGetGeometry.restype = c_int
        self.x11.XTranslateCoordinates.argtypes = [
            c_void_p,
            c_ulong,
            c_ulong,
            c_int,
            c_int,
            POINTER(c_int),
            POINTER(c_int),
            POINTER(c_ulong),
        ]
        self.x11.XTranslateCoordinates.restype = c_int
        self.x11.XReparentWindow.argtypes = [c_void_p, c_ulong, c_ulong, c_int, c_int]
        self.x11.XMoveResizeWindow.argtypes = [
            c_void_p,
            c_ulong,
            c_int,
            c_int,
            c_uint,
            c_uint,
        ]
        self.x11.XMapRaised.argtypes = [c_void_p, c_ulong]
        self.x11.XRaiseWindow.argtypes = [c_void_p, c_ulong]
        self.x11.XFlush.argtypes = [c_void_p]
        self.x11.XFree.argtypes = [c_void_p]
        self.xext.XShapeCombineRectangles.argtypes = [
            c_void_p,
            c_ulong,
            c_int,
            c_int,
            c_int,
            c_void_p,
            c_int,
            c_int,
            c_int,
        ]

    def _children(self, window: int) -> list[int]:
        root_return = c_ulong()
        parent_return = c_ulong()
        children = POINTER(c_ulong)()
        count = c_uint()
        status = self.x11.XQueryTree(
            self.display,
            window,
            byref(root_return),
            byref(parent_return),
            byref(children),
            byref(count),
        )
        if not status:
            return []
        try:
            return [int(children[index]) for index in range(count.value)]
        finally:
            if children:
                self.x11.XFree(cast(children, c_void_p))

    def _window_class(self, window: int) -> tuple[str, str]:
        hint = XClassHint()
        if not self.x11.XGetClassHint(self.display, window, byref(hint)):
            return "", ""
        try:
            name = (
                cast(hint.res_name, c_char_p).value.decode(errors="replace")
                if hint.res_name
                else ""
            )
            class_name = (
                cast(hint.res_class, c_char_p).value.decode(errors="replace")
                if hint.res_class
                else ""
            )
            return name, class_name
        finally:
            if hint.res_name:
                self.x11.XFree(hint.res_name)
            if hint.res_class:
                self.x11.XFree(hint.res_class)

    def _find_largest_class_window(self, requested_class: str) -> int:
        requested = requested_class.casefold()
        candidates: list[tuple[int, int, str, str]] = []
        pending = [self.root]
        visited: set[int] = set()
        while pending:
            parent = pending.pop()
            if parent in visited:
                continue
            visited.add(parent)
            for child in self._children(parent):
                pending.append(child)
                resource_name, class_name = self._window_class(child)
                if requested not in class_name.casefold():
                    continue
                try:
                    _, width, height = self.geometry(child)
                except RuntimeError:
                    continue
                candidates.append(
                    (width * height, child, resource_name, class_name)
                )

        if not candidates:
            raise RuntimeError(
                f"No X11 window has a WM_CLASS containing {requested_class!r}"
            )
        candidates.sort(reverse=True)
        return candidates[0][1]

    def geometry(self, window: int) -> tuple[QPoint, int, int]:
        root_return = c_ulong()
        x = c_int()
        y = c_int()
        width = c_uint()
        height = c_uint()
        border = c_uint()
        depth = c_uint()
        if not self.x11.XGetGeometry(
            self.display,
            window,
            byref(root_return),
            byref(x),
            byref(y),
            byref(width),
            byref(height),
            byref(border),
            byref(depth),
        ):
            raise RuntimeError(f"X11 target window 0x{window:x} is unavailable")

        root_x = c_int()
        root_y = c_int()
        child = c_ulong()
        if not self.x11.XTranslateCoordinates(
            self.display,
            window,
            self.root,
            0,
            0,
            byref(root_x),
            byref(root_y),
            byref(child),
        ):
            raise RuntimeError(f"Cannot translate X11 window 0x{window:x}")
        return QPoint(root_x.value, root_y.value), int(width.value), int(height.value)

    def attach(self, overlay: int, width: int, height: int) -> None:
        self.x11.XReparentWindow(self.display, overlay, self.target, 0, 0)
        self.x11.XMoveResizeWindow(self.display, overlay, 0, 0, width, height)
        # Map with an empty bounding shape to avoid even a one-frame opaque
        # flash on compositors that mishandle ARGB child windows.
        self._set_shape_rectangles(overlay, self.SHAPE_BOUNDING, [])
        self._set_shape_rectangles(overlay, self.SHAPE_INPUT, [])
        self.x11.XMapRaised(self.display, overlay)
        self.x11.XFlush(self.display)

    def _set_shape_rectangles(
        self, overlay: int, shape_kind: int, rects: list[QRect]
    ) -> None:
        storage = None
        rectangles = None
        if rects:
            storage = (XRectangle * len(rects))(
                *(
                    XRectangle(
                        rect.x(),
                        rect.y(),
                        rect.width(),
                        rect.height(),
                    )
                    for rect in rects
                    if rect.width() > 0 and rect.height() > 0
                )
            )
            rectangles = cast(storage, c_void_p)
        self.xext.XShapeCombineRectangles(
            self.display,
            overlay,
            shape_kind,
            0,
            0,
            rectangles,
            0 if storage is None else len(storage),
            self.SHAPE_SET,
            self.YX_BANDED,
        )

    def set_bounding_region(self, overlay: int, region: QRegion) -> None:
        self._set_shape_rectangles(overlay, self.SHAPE_BOUNDING, region.rects())
        self.x11.XFlush(self.display)

    def resize_overlay(self, overlay: int, width: int, height: int) -> None:
        self.x11.XMoveResizeWindow(self.display, overlay, 0, 0, width, height)
        self.x11.XFlush(self.display)

    def raise_overlay(self, overlay: int) -> None:
        self.x11.XRaiseWindow(self.display, overlay)
        self.x11.XFlush(self.display)

    def close(self) -> None:
        if self.display:
            self.x11.XCloseDisplay(self.display)
            self.display = None


class WindowCursorOverlay(QWidget):
    """A fixed child surface that paints one cursor and receives no input."""

    ARROW_POINTS = (
        (0.0, 0.0),
        (2.0, 29.0),
        (9.0, 22.0),
        (17.0, 38.0),
        (24.0, 34.5),
        (16.0, 19.5),
        (29.0, 18.5),
    )

    def __init__(
        self,
        poll_interval_ms: int,
        target_window: int | None,
        target_class: str,
    ) -> None:
        flags = (
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.X11BypassWindowManagerHint
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setWindowTitle("FAST-LIVO2 Window Cursor Overlay")
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)

        self.bridge = X11WindowBridge(target_window, target_class)
        self.overlay_window = 0
        self.target_origin = QPoint()
        self.target_width = 1
        self.target_height = 1
        self.local_hotspot = QPoint()
        self.x_direction = 1
        self.y_direction = 1
        self.last_pointer: QPoint | None = None
        self.cursor_bounds = QRect()
        self.cursor_region = QRegion()
        self.cursor_visible = False
        self.raise_counter = 0

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(max(8, poll_interval_ms))
        self.timer.timeout.connect(self._follow_pointer)

    def start(self) -> None:
        self.target_origin, self.target_width, self.target_height = self.bridge.geometry(
            self.bridge.target
        )
        self.resize(self.target_width, self.target_height)
        self.move(-32000, -32000)
        self.show()
        QApplication.processEvents()

        self.overlay_window = int(self.winId())
        self.bridge.attach(
            self.overlay_window, self.target_width, self.target_height
        )
        self.move(0, 0)
        self.resize(self.target_width, self.target_height)
        self._follow_pointer()
        self.timer.start()

    def shutdown(self) -> None:
        self.timer.stop()
        self.hide()
        self.bridge.close()

    def _sync_target_geometry(self) -> bool:
        origin, width, height = self.bridge.geometry(self.bridge.target)
        changed = origin != self.target_origin
        self.target_origin = origin
        if width != self.target_width or height != self.target_height:
            self.target_width = width
            self.target_height = height
            self.resize(width, height)
            self.bridge.resize_overlay(self.overlay_window, width, height)
            changed = True
        return changed

    def _cursor_path(self) -> QPainterPath:
        x0 = float(self.local_hotspot.x())
        y0 = float(self.local_hotspot.y())
        sx = float(self.x_direction)
        sy = float(self.y_direction)
        points = [(x0 + sx * x, y0 + sy * y) for x, y in self.ARROW_POINTS]
        path = QPainterPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        path.closeSubpath()
        return path

    def _cursor_paint_bounds(self) -> QRect:
        path = self._cursor_path()
        halo_rect = QRect(
            self.local_hotspot.x() - 8,
            self.local_hotspot.y() - 8,
            17,
            17,
        )
        return path.boundingRect().adjusted(-6.0, -6.0, 6.0, 6.0).toAlignedRect().united(
            halo_rect
        )

    def _cursor_shape_region(self) -> QRegion:
        # QRegion is sent to the X Shape extension as scan-line rectangles.
        # Dilating the filled arrow accounts for the antialiased outline while
        # the two ellipse regions retain only the painted cursor halo ring.
        fill = QRegion(self._cursor_path().toFillPolygon().toPolygon(), Qt.WindingFill)
        arrow = QRegion()
        radius = 6
        for y_offset in range(-radius, radius + 1):
            for x_offset in range(-radius, radius + 1):
                if x_offset * x_offset + y_offset * y_offset <= radius * radius:
                    arrow = arrow.united(fill.translated(x_offset, y_offset))

        x = self.local_hotspot.x()
        y = self.local_hotspot.y()
        halo_outer = QRegion(QRect(x - 8, y - 8, 17, 17), QRegion.Ellipse)
        halo_inner = QRegion(QRect(x - 3, y - 3, 7, 7), QRegion.Ellipse)
        return arrow.united(halo_outer.subtracted(halo_inner))

    def _apply_bounding_region(self, new_region: QRegion, damage: QRect) -> None:
        # Temporarily expose the old and new cursor shapes so Qt can clear the
        # old pixels and paint the new ones synchronously.  The final X11
        # bounding shape contains only the single current cursor.
        combined = self.cursor_region.united(new_region)
        self.bridge.set_bounding_region(self.overlay_window, combined)
        if damage.isValid():
            self.repaint(damage)
        self.bridge.set_bounding_region(self.overlay_window, new_region)
        self.cursor_region = new_region

    def _erase_cursor(self) -> None:
        old_bounds = QRect(self.cursor_bounds)
        self.cursor_bounds = QRect()
        self.cursor_visible = False
        self._apply_bounding_region(QRegion(), old_bounds)

    def _follow_pointer(self) -> None:
        try:
            geometry_changed = self._sync_target_geometry()
        except RuntimeError:
            QApplication.instance().quit()
            return

        pointer = QCursor.pos()
        target_rect = QRect(
            self.target_origin.x(),
            self.target_origin.y(),
            self.target_width,
            self.target_height,
        )
        if not target_rect.contains(pointer):
            if self.cursor_visible:
                self._erase_cursor()
            self.last_pointer = QPoint(pointer)
            return

        if pointer == self.last_pointer and not geometry_changed:
            self.raise_counter = (self.raise_counter + 1) % 120
            if self.raise_counter == 0:
                self.bridge.raise_overlay(self.overlay_window)
            return

        old_bounds = QRect(self.cursor_bounds)
        self.local_hotspot = pointer - self.target_origin
        self.x_direction = 1 if self.local_hotspot.x() + 32 < self.target_width else -1
        self.y_direction = 1 if self.local_hotspot.y() + 41 < self.target_height else -1
        self.cursor_bounds = self._cursor_paint_bounds()
        self.cursor_visible = True
        self.last_pointer = QPoint(pointer)
        new_region = self._cursor_shape_region()
        damage = old_bounds.united(self.cursor_bounds)
        self._apply_bounding_region(new_region, damage)

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode_Source)
        for rect in event.region().rects():
            painter.fillRect(rect, Qt.transparent)
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)

        if not self.cursor_visible:
            painter.end()
            return

        painter.setRenderHint(QPainter.Antialiasing, True)
        path = self._cursor_path()
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(
            QPen(QColor("#05080d"), 5.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        )
        painter.drawPath(path)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(
            QPen(QColor("#24dbe5"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        )
        painter.drawPath(path)

        painter.setPen(QPen(QColor("#05080d"), 4.0))
        painter.drawEllipse(self.local_hotspot, 6, 6)
        painter.setPen(QPen(QColor("#ffffff"), 2.0))
        painter.drawEllipse(self.local_hotspot, 6, 6)
        painter.end()


def parse_window_id(value: str) -> int:
    try:
        return int(value, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "window id must be decimal or hexadecimal, for example 0x1200003"
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show a click-through software cursor inside a native X11 window."
    )
    parser.add_argument(
        "--poll-ms",
        type=int,
        default=16,
        help="Pointer polling interval in milliseconds (default: 16).",
    )
    parser.add_argument(
        "--target-window",
        type=parse_window_id,
        help="Explicit X11 window id; overrides --target-class.",
    )
    parser.add_argument(
        "--target-class",
        default="Foxglove Studio",
        help="WM_CLASS substring used to discover the target (default: Foxglove Studio).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)

    runtime_dir = QStandardPaths.writableLocation(QStandardPaths.RuntimeLocation)
    if not runtime_dir:
        runtime_dir = "/tmp"
    lock = QLockFile(os.path.join(runtime_dir, f"fast-livo-desktop-cursor-{os.getuid()}.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        print("FAST-LIVO2 desktop cursor is already running.")
        return 0

    try:
        overlay = WindowCursorOverlay(
            args.poll_ms,
            args.target_window,
            args.target_class,
        )
        overlay.start()
    except RuntimeError as error:
        print(f"fast_livo_desktop_cursor: {error}", file=sys.stderr)
        lock.unlock()
        return 2

    def stop(_signum: int, _frame: object) -> None:
        app.quit()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    exit_code = app.exec_()
    overlay.shutdown()
    lock.unlock()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
