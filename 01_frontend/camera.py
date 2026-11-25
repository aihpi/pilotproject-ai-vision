import threading
import time

import cv2
import numpy as np


class Camera:
    def __init__(self, index, width, height, crop=(0.0, 0.0, 1.0, 1.0), gamma=1.0, flatten=False, sharpen=0.0,
                 corners=None, denoise=False, black_point=0, white_point=255, distortion=0.0):
        self.crop = crop
        self.corners = corners
        self.distortion = distortion
        self._maps = None
        self.flatten = flatten
        self.sharpen = sharpen
        self.denoise = denoise
        # levels: everything above white_point becomes pure white, below black_point pure black
        x = np.arange(256, dtype=float)
        x = np.clip((x - black_point) / (white_point - black_point), 0, 1)
        self._lut = (x ** gamma * 255).astype(np.uint8)
        self.cap = self._open(index, width, height)

        self._frame = None
        self._lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    @staticmethod
    def _open(index, width, height):
        # macOS renumbers cameras after reconnects; index=None picks the one that delivers width x height
        for i in ([index] if index is not None else range(4)):
            cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            if ok and (index is not None or frame.shape[1] == width):
                return cap
            cap.release()
        raise RuntimeError(f"No camera found with {width}x{height} (index={index}).")

    def _reader(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame = frame

    def _cropped(self, frame):
        if self.corners is not None:
            frame = self._warp(frame)
        else:
            h, w = frame.shape[:2]
            x, y, cw, ch = self.crop
            frame = frame[int(y * h):int((y + ch) * h), int(x * w):int((x + cw) * w)]
        if self.flatten:
            frame = self._flatten(frame)
        if self.denoise:
            # edge-preserving smoothing, so sharpening does not amplify sensor noise
            frame = cv2.bilateralFilter(frame, 7, 30, 7)
        if self.sharpen > 0:
            # unsharp mask: subtract a blurred copy to boost edges
            blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.2)
            frame = cv2.addWeighted(frame, 1 + self.sharpen, blurred, -self.sharpen, 0)
        # levels last, so halos and noise on the background are clipped to white
        return cv2.LUT(frame, self._lut)

    def _warp(self, frame):
        # map the four corners (tl, tr, br, bl) onto an upright rectangle; computed once, then one remap per frame
        if self._maps is None:
            self._maps = self._build_maps(*frame.shape[:2])
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)

    def _build_maps(self, h, w):
        # corners are given in the lens-corrected image, so straight sheet edges stay straight
        src = np.float32([(x * w, y * h) for x, y in self.corners])
        out_w = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
        out_h = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
        dst = np.float32([(0, 0), (out_w, 0), (out_w, out_h), (0, out_h)])
        m = cv2.getPerspectiveTransform(dst, src)
        gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))
        pts = cv2.perspectiveTransform(np.stack([gx, gy], -1).reshape(-1, 1, 2), m).reshape(-1, 2)
        if self.distortion:
            # radial lens model (k1) with focal length ~ image width, centre of the frame
            k = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
            norm = np.column_stack([(pts[:, 0] - w / 2) / w, (pts[:, 1] - h / 2) / w, np.ones(len(pts))])
            pts, _ = cv2.projectPoints(norm, np.zeros(3), np.zeros(3), k, np.array([self.distortion, 0, 0, 0, 0], np.float64))
            pts = pts.reshape(-1, 2)
        return pts[:, 0].reshape(out_h, out_w).astype(np.float32), pts[:, 1].reshape(out_h, out_w).astype(np.float32)

    def _flatten(self, frame):
        # divide by the paper brightness to even out uneven lighting;
        # dilate first so darker objects and shadows do not count as background
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        small = cv2.dilate(small, np.ones((15, 15), np.uint8))
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=small.shape[1] / 6)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.divide(frame, bg, scale=255)

    def snapshot(self, with_raw=False):
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
        if frame is None:
            return (None, None) if with_raw else None
        out = self._cropped(frame)
        return (out, frame) if with_raw else out

    def mjpeg(self, max_width=1280, fps=20):
        while True:
            frame = self.snapshot()
            if frame is not None:
                h, w = frame.shape[:2]
                if w > max_width:
                    frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(1 / fps)
