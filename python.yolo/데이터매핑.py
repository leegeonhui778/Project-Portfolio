import os
import glob
import csv
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGE_DIR = os.path.join(DATASET_DIR, "images")
LABEL_DIR = os.path.join(DATASET_DIR, "labels")
OUTPUT_CSV = os.path.join(BASE_DIR, "car_yolo.csv")

# ===============================
# 클래스 로드
# ===============================
def load_class_names():
    txt = os.path.join(DATASET_DIR, "classes.txt")
    if not os.path.exists(txt):
        return []
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            with open(txt, encoding=enc) as f:
                return [l.strip() for l in f if l.strip()]
        except:
            pass
    return []

# ===============================
# 한글 경로 대응 이미지 로드
# ===============================
def load_image_unicode(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except:
        return None

# ===============================
# OBB → 일반 bbox 변환
# ===============================
def obb_to_bbox(points, w, h):
    """OBB 4개 꼭지점을 일반 바운딩 박스로 변환"""
    xs = [points[i] * w for i in range(0, 8, 2)]
    ys = [points[i] * h for i in range(1, 8, 2)]
    
    xmin = int(min(xs))
    ymin = int(min(ys))
    xmax = int(max(xs))
    ymax = int(max(ys))
    
    return xmin, ymin, xmax, ymax

# ===============================
# YOLO → CSV
# ===============================
def convert_yolo_to_csv():
    print("🔄 YOLO → CSV 변환 시작")

    class_names = load_class_names()

    label_files = glob.glob(os.path.join(LABEL_DIR, "**", "*.txt"), recursive=True)
    image_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
        image_files.extend(
            glob.glob(os.path.join(IMAGE_DIR, "**", ext), recursive=True)
        )

    print(f"📄 라벨 파일 수: {len(label_files)}")
    print(f"🖼️ 이미지 파일 수: {len(image_files)}")

    image_map = {
        os.path.splitext(os.path.basename(p))[0]: p
        for p in image_files
    }

    rows = []
    missing = []
    failed = []
    parse_errors = []
    format_stats = {"yolo": 0, "obb": 0, "unknown": 0}

    for lbl in label_files:
        base = os.path.splitext(os.path.basename(lbl))[0]
        img_path = image_map.get(base)

        if not img_path:
            missing.append(base)
            continue

        img = load_image_unicode(img_path)
        if img is None:
            failed.append(os.path.basename(img_path))
            continue

        h, w, _ = img.shape

        try:
            with open(lbl, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    
                    # 빈 줄이나 주석 건너뛰기
                    if not line or line.startswith('#'):
                        continue
                    
                    parts = line.split()
                    
                    try:
                        if len(parts) == 5:
                            # YOLO 형식: class x_center y_center width height
                            format_stats["yolo"] += 1
                            cls, x, y, bw, bh = map(float, parts)
                            cls = int(cls)

                            xmin = int((x - bw / 2) * w)
                            ymin = int((y - bh / 2) * h)
                            xmax = int((x + bw / 2) * w)
                            ymax = int((y + bh / 2) * h)

                        elif len(parts) == 9:
                            # OBB 형식: class x1 y1 x2 y2 x3 y3 x4 y4
                            format_stats["obb"] += 1
                            cls = int(float(parts[0]))
                            points = list(map(float, parts[1:]))
                            xmin, ymin, xmax, ymax = obb_to_bbox(points, w, h)

                        else:
                            format_stats["unknown"] += 1
                            parse_errors.append(f"{os.path.basename(lbl)}:{line_num} - {len(parts)}개 값 (5개 또는 9개 필요)")
                            continue

                        rows.append([
                            os.path.basename(img_path),
                            class_names[cls] if cls < len(class_names) else cls,
                            xmin, ymin, xmax, ymax
                        ])
                        
                    except ValueError as e:
                        parse_errors.append(f"{os.path.basename(lbl)}:{line_num} - 숫자 변환 실패: {e}")
                        
        except Exception as e:
            parse_errors.append(f"{os.path.basename(lbl)} - 파일 읽기 오류: {e}")

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class", "xmin", "ymin", "xmax", "ymax"])
        writer.writerows(rows)

    print("\n🎉 YOLO → CSV 변환 완료")
    print(f"✅ 처리된 이미지: {len(set(r[0] for r in rows))}")
    print(f"📊 총 객체 수: {len(rows)}")
    print(f"📋 형식 통계:")
    print(f"   - YOLO 형식: {format_stats['yolo']}개")
    print(f"   - OBB 형식: {format_stats['obb']}개")
    print(f"   - 알 수 없음: {format_stats['unknown']}개")
    print(f"❌ 이미지 없는 라벨: {len(missing)}개")
    print(f"⚠️ 이미지 로드 실패: {len(failed)}개")
    print(f"⚠️ 파싱 오류: {len(parse_errors)}개")
    
    if parse_errors and len(parse_errors) <= 10:
        print("\n파싱 오류 상세:")
        for err in parse_errors:
            print(f"  - {err}")
    elif len(parse_errors) > 10:
        print("\n파싱 오류 상세 (처음 10개):")
        for err in parse_errors[:10]:
            print(f"  - {err}")
        print(f"  ... 외 {len(parse_errors) - 10}개")
    
    print(f"\n📄 결과 CSV 경로:\n{OUTPUT_CSV}")

# ===============================
# 실행
# ===============================
if __name__ == "__main__":
    convert_yolo_to_csv()