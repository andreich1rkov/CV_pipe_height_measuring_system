import cv2
import os
import pandas as pd

def time_to_seconds(time_str):
    minutes, seconds = map(int, time_str.split(':'))
    return minutes * 60 + seconds


# Основные параметры (измените под себя)
video_path = 'dataset_repaired/Begin_192.168.1.81_1_202510249320.mp4'
excel_or_txt_path = 'intervals/intervals_nothing.txt'
output_dir = 'extracted_frames_repaired/extracted_frames_nothing'
frame_interval = 30  # сохранять каждый 30-й кадр (~1 кадр/сек при 30 fps)

os.makedirs(output_dir, exist_ok=True)

with open(excel_or_txt_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

data_lines = [line.strip() for line in lines if line.strip() and not line.strip().startswith('Cycle')]

# Создаём список словарей
data = []
for line in data_lines:
    parts = line.split()
    if len(parts) == 3:
        cycle = parts[0]
        start = parts[1]
        end = parts[2]
        data.append({'Cycle': cycle, 'start': start, 'end': end})

df = pd.DataFrame(data)

# Конвертируем время в секунды
df['start_sec'] = df['start'].apply(time_to_seconds)
df['end_sec'] = df['end'].apply(time_to_seconds)

# Открываем видео
cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
if not cap.isOpened():
    print(f"Ошибка: не удалось открыть видео {video_path}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Видео: {fps} fps, всего кадров: {total_frames}")

frame_count = 0
saved_count = 0

print("Извлечение кадров...")
number_img = 1033
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    current_sec = frame_count / fps

    # Проверяем, попадает ли текущий кадр в какой-либо интервал
    for _, row in df.iterrows():
        if row['start_sec'] <= current_sec <= row['end_sec']:
            if frame_count % frame_interval == 0:
                # Формируем имя файла
                filename = f"image_{number_img}.jpg"
                filepath = os.path.join(output_dir, filename)
                cv2.imwrite(filepath, frame)
                saved_count += 1
                number_img += 1
            break  # нашли интервал → дальше не проверяем

    frame_count += 1

    if frame_count % 1000 == 0:
        print(f"Обработано {frame_count} кадров...")

cap.release()

print(f"\nГотово!")
print(f"Извлечено кадров: {saved_count}")
print(f"Сохранено в папку: {output_dir}")