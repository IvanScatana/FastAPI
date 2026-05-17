import io
import base64
import numpy as np
from PIL import Image
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

# Detectron2
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog

app = FastAPI()

# ---------- Загружаем эталонный конфиг ----------
print("Загрузка конфигурации модели...")
cfg = get_cfg()
# Используем конфиг Mask R-CNN X101-FPN из Model Zoo
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"))

# Меняем только необходимые параметры под нашу задачу
cfg.MODEL.WEIGHTS = "image_detector.pth"          # ваш файл весов
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3            # фон, кот, собака
cfg.MODEL.DEVICE = "cpu"                       # используем CPU
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5    # порог уверенности
cfg.INPUT.MIN_SIZE_TEST = 800                  # можно уменьшить до 640 для скорости
cfg.INPUT.MAX_SIZE_TEST = 1333

# Явно указываем, что использовать CPU (на всякий случай)
cfg.MODEL.DEVICE = "cpu"

predictor = DefaultPredictor(cfg)

# Метки классов (порядок должен совпадать с обучением)
MetadataCatalog.get("cat_dogs_valid").thing_classes = ["background", "cat", "dog"]
valid_metadata = MetadataCatalog.get("cat_dogs_valid")

@app.get("/")
def root():
    return {"message": "Cat-Dog Detection API"}

@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...)):
    # Чтение изображения
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    im_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Инференс
    outputs = predictor(im_bgr)
    instances = outputs["instances"].to("cpu")

    boxes = instances.pred_boxes.tensor.tolist() if instances.has("pred_boxes") else []
    scores = instances.scores.tolist() if instances.has("scores") else []
    pred_classes = instances.pred_classes.tolist() if instances.has("pred_classes") else []
    class_names = valid_metadata.thing_classes

    objects = []
    for box, score, cls in zip(boxes, scores, pred_classes):
        x1, y1, x2, y2 = box
        objects.append({
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "score": round(score, 4),
            "class_id": cls,
            "class_name": class_names[cls] if cls < len(class_names) else str(cls)
        })

    # Визуализация
    v = Visualizer(im_bgr[:, :, ::-1], metadata=valid_metadata, scale=1.0)
    out = v.draw_instance_predictions(instances)
    result_image_rgb = out.get_image()

    # Конвертация в base64
    pil_img = Image.fromarray(result_image_rgb)
    buffered = io.BytesIO()
    pil_img.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return JSONResponse({
        "objects": objects,
        "image_base64": img_base64
    })