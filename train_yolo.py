from ultralytics import YOLO

def main():
    model = YOLO('yolov8m.pt')

    model.train(
        data='dataset_yolo_ready/my_dataset.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device='cuda',

        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,

        fliplr=0.5,
        hsv_v=0.3,
        hsv_s=0.3,
        hsv_h=0.3,
        translate=0.2,
        scale=0.2,

        workers=8,
        exist_ok=True,
        verbose=True,
        classes=0
    )


if __name__ == '__main__':
    main()
