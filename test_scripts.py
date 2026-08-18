import cv2
from ultralytics import YOLO
import time

prev_height = None
last_printed_height = None
def draw_bounding_boxes_and_measure(frame, results):
        global prev_height, last_printed_height
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        for box, clss in zip(boxes, classes):
            if clss == 0:
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3],), (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"{model.model.names[clss]}",
                    (box[0], box[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (50, 255, 50),
                    2,
                )
                mid_y = ((box[1] + box[3])//2)-5
                cv2.line(frame, (box[0], mid_y), (box[2], mid_y), (0,0,255), 3)


                # КОЭФФИЦИЕНТЫ
                ref_y_ratio = 0.9
                ref_height_m = 0.5
                height, width = frame.shape[:2]
                pixels_per_meter = 200

                # Позиция референсной линии
                ref_y = int(height * ref_y_ratio)

                # Рисуем референсную линию !!! ПЕРЕДАНО В главную функцию для постоянного отображения
                #cv2.line(frame, (0, ref_y), (width, ref_y), (0, 220, 0), 2)
                #cv2.putText(frame,f"Reference level: {ref_height_m:.1f} m",(15, ref_y - 12 if ref_y > 30 else ref_y + 25), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0, 220, 0),2)

                dy_pixels = mid_y - ref_y
                dy_meters = dy_pixels / pixels_per_meter

                # Высота относительно референса
                height_m = ref_height_m - dy_meters


                print(f"высота = {height_m:.2f} м")


        return frame





def process_live_simulation(model, input_video_path, target_fps=15):
    cap = cv2.VideoCapture(input_video_path)

    if not cap.isOpened():
        raise Exception("Error: Could not open video file.")

    # Для реалистичной симуляции будем соблюдать целевую частоту кадров
    frame_time_target = 1.0 / target_fps

    print(f"Симуляция реального времени с камеры ({target_fps} FPS)")
    print("Нажмите 'q' для выхода, 'p' для паузы")

    paused = False



    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                # Если видео закончилось, перематываем в начало
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            start_time = time.time()

            # Рисуем референсную линию
            cv2.line(frame, (0, 972), (1920, 972), (0, 220, 0), 2)
            cv2.putText(frame, f"Reference level: {0.5} m", (15, 972 - 12 if 972 > 30 else 972 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)


            # Обработка кадра
            results = model.track(frame, iou=0.4, conf=0.8, persist=True, imgsz=640, verbose=False, tracker="botsort.yaml")
            #results = model.predict(frame, iou=0.4, conf=0.8, imgsz=640, verbose=False)
            if results[0].boxes != None:
                draw_bounding_boxes_and_measure(frame, results)


            processing_time = time.time() - start_time

            # Добавляем информацию о задержке
            current_fps = 1.0 / processing_time if processing_time > 0 else 0
            cv2.putText(frame, f"Processing: {processing_time * 1000:.1f}ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Target: {target_fps} FPS", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Отображаем кадр
        display_frame = cv2.resize(frame, (0, 0), fx=1, fy=1)
        status = "PAUSED" if paused else "LIVE"
        cv2.putText(display_frame, f"Status: {status}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if paused else (0, 255, 0), 2)
        cv2.imshow("Live Simulation (Camera-like)", display_frame)


        # Обработка клавиш
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('+') and target_fps < 60:
            target_fps += 1
            frame_time_target = 1.0 / target_fps
            print(f"FPS увеличен до {target_fps}")
        elif key == ord('-') and target_fps > 1:
            target_fps -= 1
            frame_time_target = 1.0 / target_fps
            print(f"FPS уменьшен до {target_fps}")

        elif key == ord('f'):
            current_pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            new_pos = int(current_pos) + 5000
            cap.set(cv2.CAP_PROP_POS_MSEC, new_pos)
            if paused:
                ret, frame = cap.read()  # Обновляем кадр на паузе
        # Перемотка назад на 5 секунд
        elif key == ord('b'):
            current_pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            new_pos = max(0, int(current_pos) - 5000)
            cap.set(cv2.CAP_PROP_POS_MSEC, new_pos)
            if paused:
                ret, frame = cap.read()  # Обновляем кадр на паузе


        # Если не на паузе и обработка заняла меньше целевого времени, ждем
        if not paused and processing_time < frame_time_target:
            time.sleep(frame_time_target - processing_time)

        # Перемотка вперед на 5 секунд


    cap.release()
    cv2.destroyAllWindows()


# Использование
model = YOLO('runs/detect/train16/weights/best.pt')
model.fuse()
process_live_simulation(model, "dataset_repaired/All2_192.168.1.81_1_20251023165035.mp4", target_fps=15)