import cv2
import numpy as np

# ────────────────────────────────────────────────
# Твои 4 точки (pts1) — вставь сюда координаты, которые ты выбрал
# Порядок строго:
# 1. левый верх
# 2. правый верх
# 3. левый низ
# 4. правый низ
# ────────────────────────────────────────────────
pts1 = np.float32([
    [1090, 431],
    [1590, 475],
    [1120, 1003],
    [1433, 1030]  # правый низ
])

# ────────────────────────────────────────────────
# Параметры
# ────────────────────────────────────────────────
input_video  = 'All2_192.168.1.81_1_20251023165035.mp4'          # путь к твоему видео
output_video = 'fisheye_effect/warped.mp4'    # куда сохранить результат
show_preview = True                      # показывать окно в реальном времени (True/False)

# ────────────────────────────────────────────────
# Основной код
# ────────────────────────────────────────────────
cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Ошибка: не удалось открыть видео")
    exit()

# Берём размер первого кадра
ret, frame = cap.read()
if not ret:
    print("Не удалось прочитать первый кадр")
    exit()

h, w = frame.shape[:2]
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # возвращаемся в начало

# Целевые точки — идеальный прямоугольник (весь кадр)
pts2 = np.float32([
    [0, 0],
    [w, 0],
    [0, h],
    [w, h]
])

# Вычисляем матрицу преобразования (один раз!)
M = cv2.getPerspectiveTransform(pts1, pts2)

# Для записи выходного видео
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, cap.get(cv2.CAP_PROP_FPS), (w*2, h))  # *2 — для side-by-side

print("Обработка запущена. Нажмите 'q' для выхода.")

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Конец видео")
        break

    # Применяем перспективное преобразование
    corrected = cv2.warpPerspective(frame, M, (w, h))

    # Соединяем оригинал и исправленный бок о бок


    # Показываем preview (если включено)
    if show_preview:
        cv2.imshow('Original | Perspective corrected', corrected)

    # Записываем в файл
    out.write(corrected)

    frame_count += 1
    if frame_count % 100 == 0:
        print(f"Обработано {frame_count} кадров...")

    # Выход по 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождаем ресурсы
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\nГотово!")
print(f"Сохранено: {output_video}")
print(f"Всего обработано кадров: {frame_count}")