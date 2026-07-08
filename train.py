from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=5,
        imgsz=640,
        batch=8,
        device="cpu"
    )

if __name__ == "__main__":
    main()