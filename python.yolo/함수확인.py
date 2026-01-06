import os
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
import easyocr

# =========================
# CUDA 완전 차단 (RTX 50xx 대응)
# =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
torch.cuda.is_available = lambda: False


# =========================
# 번호판 분석 클래스
# =========================
class LicensePlateAnalyzer:
    def __init__(self, model_path):
        print(f"\n[INIT] 모델 로딩 중: {model_path}")
        self.model = YOLO(model_path)
        self.model.to("cpu")

        print("✓ YOLO CPU 모드 (CUDA 완전 차단)")
        print("torch.cuda.is_available():", torch.cuda.is_available())

        print("[INIT] OCR 엔진 초기화 중...")
        self.reader = easyocr.Reader(['ko', 'en'], gpu=False, verbose=False)
        print("✓ EasyOCR CPU 모드 초기화 완료")

    # =========================
    # 1. 번호판 Detection
    # =========================
    def detect_license_plate(self, image_path):
        try:
            results = self.model(image_path, conf=0.25, device="cpu", verbose=False)
            return results[0] if results else None
        except Exception as e:
            print(f"[ERROR] Detection 실패: {e}")
            return None

    # =========================
    # 2. 번호판 ROI 추출
    # =========================
    def extract_plate_region(self, image_path, result):
        image = cv2.imread(image_path)
        if image is None:
            return None

        if result.boxes is None or len(result.boxes) == 0:
            return None

        x1, y1, x2, y2 = result.boxes.xyxy[0].cpu().numpy().astype(int)
        h, w = image.shape[:2]

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi = image[y1:y2, x1:x2]
        return roi if roi.size > 0 else None

    # =========================
    # 3. OCR + 행 분석
    # =========================
    def analyze_text_rows(self, plate_img):
        ocr_results = self.reader.readtext(plate_img)
        if not ocr_results:
            return []

        elements = []
        for bbox, text, conf in ocr_results:
            text = text.strip()
            if not text:
                continue
            y_center = sum(p[1] for p in bbox) / 4
            elements.append({"text": text, "y": y_center})

        if not elements:
            return []

        elements.sort(key=lambda x: x["y"])

        rows = []
        current = [elements[0]]

        for prev, curr in zip(elements, elements[1:]):
            if abs(curr["y"] - prev["y"]) < 20:
                current.append(curr)
            else:
                rows.append(current)
                current = [curr]
        rows.append(current)

        return rows


# =========================
# 실행부 (main)
# =========================
def main():
    BASE_DIR = Path(__file__).resolve().parent
    IMAGE_ROOT = BASE_DIR / "dataset" / "images"
    MODEL_PATH = BASE_DIR / "best.pt"

    print("=" * 60)
    print("번호판 행 분석 테스트 시작")
    print("=" * 60)
    print(f"IMAGE_ROOT: {IMAGE_ROOT}")
    print("=" * 60)

    if not IMAGE_ROOT.exists():
        print("❌ dataset/images 폴더가 존재하지 않습니다")
        return

    # 🔥 하위 폴더(train/val/test) 전부 포함
    images = list(IMAGE_ROOT.rglob("*.jpg")) + \
             list(IMAGE_ROOT.rglob("*.JPG")) + \
             list(IMAGE_ROOT.rglob("*.png")) + \
             list(IMAGE_ROOT.rglob("*.PNG"))

    print(f"발견된 이미지 개수: {len(images)}")

    if not images:
        print("❌ 테스트 이미지가 없습니다")
        return

    analyzer = LicensePlateAnalyzer(str(MODEL_PATH))

    for idx, img_path in enumerate(images, 1):
        print("\n" + "-" * 60)
        print(f"[{idx}/{len(images)}] 분석 중: {img_path.name}")

        result = analyzer.detect_license_plate(str(img_path))
        if result is None or result.boxes is None or len(result.boxes) == 0:
            print("❌ 번호판 detection 실패")
            continue

        roi = analyzer.extract_plate_region(str(img_path), result)
        if roi is None:
            print("❌ ROI 추출 실패")
            continue

        rows = analyzer.analyze_text_rows(roi)
        if not rows:
            print("❌ OCR 실패")
            continue

        full_plate = ""
        for row in rows:
            full_plate += "".join([e["text"] for e in row])

        print(f"✓ 행 개수: {len(rows)}")
        print(f"✓ 번호판 전체 문자열: {full_plate}")

        for i, row in enumerate(rows, 1):
            print(f"  {i}행:", "".join([e["text"] for e in row]))

    print("\n✅ 전체 분석 완료")


# =========================
if __name__ == "__main__":
    main()
