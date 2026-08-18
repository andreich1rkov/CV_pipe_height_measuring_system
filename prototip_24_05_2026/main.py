import cv2, numpy as np
from ultralytics import YOLO
from calibration import Calibrator
from height_measurer import measure_height
from stabilizer import HeightStabilizer

# Путь для весов модели
model = YOLO('D:/DIPLOMA/runs/detect/train/weights/best.pt')
model.fuse()
cal = Calibrator()

"""
MODE 'calibrate' — провести калибровку, 'run' — использовать сохранённую из homography.json
На данном этапе в режиме 'calibrate' калибровочные точки задаются вручную заранее (их пиксельные координаты + физические координаты на изображении), в этом режиме происходит только расчет матрицы гомографии - все записывается в homography.json
В перспективе калибровка будет проходить автоматически - например, будет использоваться калибровочный трафарет (шаблон), который можно установить в зону ротора, система его определит (определит калибровочные точки) и выполнит калибровку
"""

MODE = 'calibrate'

if MODE == 'calibrate':
    # 4 пиксельные точки
    src_rect = np.float32([
        [1296, 434],
        [1783, 423],
        [1765, 905],
        [1295, 932]
    ])

    # Физические координаты (X, Y в мм)
    dst_rect = np.float32([
        [0.0, 3000.0],
        [3000.0, 3000.0],
        [3000.0, 600.0],
        [0.0, 600.0]
    ])

    cal.set_points(src_rect.tolist(), dst_rect.tolist())
    H = cal.compute_H()
    cal.save('homography.json')

    # Визуальная проверка
    cap_cal = cv2.VideoCapture("D:/DIPLOMA/dataset_repaired/video_1.mp4")
    ret, frame_cal = cap_cal.read()
    cap_cal.release()
    if ret:
        overlay = cal.validate_overlay(frame_cal.copy())
        cv2.imshow("Calibration check", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Не удалось загрузить кадр для проверки.")
else:
    H = cal.load('homography.json')

stabilizer = HeightStabilizer(buffer_n=7, delta_stab_mm=5.0)
FLOOR_Y_MM = 0.0

# Путь на видео для запуска работы программы
cap = cv2.VideoCapture("D:/DIPLOMA/dataset_repaired/video_1.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
frame_delay = 1
show_grid = False

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    results = model.track(frame, iou=0.4, conf=0.8, persist=True,
                          imgsz=640, verbose=False, tracker="D:/DIPLOMA/botsort.yaml")

    active_ids = set()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes   = results[0].boxes.xyxy.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        ids     = results[0].boxes.id.cpu().numpy().astype(int)

        for box, cls, tid in zip(boxes, classes, ids):
            active_ids.add(tid)

            # Характерная точка
            from height_measurer import get_characteristic_point
            u, v = get_characteristic_point(box, cls)

            # Измерение
            h_mm = measure_height(box, cls, H, FLOOR_Y_MM)

            # Стабилизация
            stable_h, is_stable = stabilizer.update(tid, h_mm)

            # Отрисовка
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0,255,255), 2)
            cv2.circle(frame, (int(u), int(v)), 4, (0,0,255), -1)

            label = f"h = {h_mm:.0f}mm"
            if is_stable:
                label += f" STABLE {stable_h:.1f}mm"
                cv2.rectangle(frame, (box[0]-2, box[1]-2),
                              (box[2]+2, box[3]+2), (0,255,0), 3)

            cv2.putText(frame, label, (box[0], box[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

    stabilizer.remove_stale(active_ids)
    key = cv2.waitKey(frame_delay) & 0xFF
    if key == ord('q'): # Завершить
        break
    elif key == ord(' '): # Поставить/снять с паузы
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k == ord(' ') or k == ord('q'):
                break
        if k == ord('q'):
            break
    elif key == ord('a'):  # перемотка назад
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, cap.get(cv2.CAP_PROP_POS_MSEC) - 5000))
    elif key == ord('d'):  # перемотка вперёд
        cap.set(cv2.CAP_PROP_POS_MSEC, cap.get(cv2.CAP_PROP_POS_MSEC) + 5000)
    elif key == ord('g'):  # Отобразть/убрать сетку
        show_grid = not show_grid
    if show_grid:
        frame = cal.validate_overlay(frame)
    cv2.imshow("Simulating", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()