import cv2
import numpy as np
import json

class Calibrator:
    def __init__(self):
        self.H = None
        self.pixel_pts = []
        self.real_pts = []

    def set_points(self, pixel_pts, real_pts):
        self.pixel_pts = pixel_pts
        self.real_pts = real_pts

    def compute_H(self):
        """Вычислить матрицу гомографии по заданным точкам."""
        if len(self.pixel_pts) < 4 or len(self.real_pts) < 4:
            raise ValueError("Задайте минимум 4 точки через set_points().")
        src = np.array(self.pixel_pts, dtype=np.float32)
        dst = np.array(self.real_pts, dtype=np.float32)
        self.H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if self.H is None:
            raise RuntimeError("Не удалось вычислить гомографию. Проверьте точки.")
        inliers = int(mask.sum()) if mask is not None else len(src)
        print(f"Гомография вычислена: {inliers}/{len(src)}")
        return self.H

    def save(self, path='homography.json'):
        """Сохранить H и точки в JSON."""
        if self.H is None:
            raise RuntimeError("Сначала вычислите гомографию (compute_H).")
        with open(path, 'w') as f:
            json.dump({
                'H': self.H.tolist(),
                'pixel_pts': self.pixel_pts,
                'real_pts': self.real_pts
            }, f, indent=2)
        print(f"Калибровка сохранена в {path}")

    def load(self, path='homography.json'):
        """Загрузить H из JSON."""
        with open(path) as f:
            d = json.load(f)
        self.H = np.array(d['H'], dtype=np.float32)
        self.pixel_pts = d.get('pixel_pts', [])
        self.real_pts = d.get('real_pts', [])
        return self.H

    def validate_overlay(self, frame):
        """Рисует координатную сетку на кадре для визуальной проверки."""
        if self.H is None:
            raise RuntimeError("Гомография не загружена/не вычислена.")
        H_inv = np.linalg.inv(self.H)

        for y_mm in range(0, 2100, 100):
            pts_phys = np.array([[[x_mm, float(y_mm)]
                                  for x_mm in range(-500, 500, 50)]],
                                dtype=np.float32)
            pts_px = cv2.perspectiveTransform(pts_phys, H_inv)
            pts_px = pts_px.astype(int).reshape(-1, 1, 2)
            color = (0, 300, 0) if y_mm % 500 == 0 else (0, 150, 0)
            cv2.polylines(frame, [pts_px], False, color, 2)
            label_pt = tuple(pts_px[0][0])
            cv2.putText(frame, f"{y_mm}mm", label_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame