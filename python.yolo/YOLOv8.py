from ultralytics import YOLO
import os
import time

BASE_DIR = r"C:\Users\user\Git\python.yolo"
DATA_YAML = os.path.join(BASE_DIR, "dataset", "data.yaml")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

print("=" * 80)
print("YOLOv8-Seg 전이학습 + mAP 모니터링")
print("=" * 80)

# ============================================================
# STEP 1: 환경 설정
# ============================================================
print("\n📋 STEP 1: 환경 설정")
print("-" * 80)

# 캐시 삭제
cache_files = [
    os.path.join(DATASET_DIR, "labels", "train.cache"),
    os.path.join(DATASET_DIR, "labels", "val.cache"),
    os.path.join(DATASET_DIR, "labels", "test.cache"),
]

for cache_file in cache_files:
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print(f"🗑️  캐시 삭제: {os.path.basename(cache_file)}")

print(f"✅ 데이터셋: {DATA_YAML}")
print(f"✅ 클래스: 4개 (normal_plate, damaged, foreign, motorcycle)")

# ============================================================
# STEP 2: 사전학습 모델 로드
# ============================================================
print("\n📥 STEP 2: YOLOv8n-Seg 사전학습 모델 로드")
print("-" * 80)

model = YOLO('yolov8n-seg.pt')
print(f"✅ 모델 로드 완료")
print(f"   Task: {model.task}")
print(f"   파라미터: {sum(p.numel() for p in model.model.parameters()):,}개")

# ============================================================
# STEP 3: 학습 설정
# ============================================================
print("\n⚙️  STEP 3: 전이학습 설정")
print("-" * 80)

EPOCHS = 100
BATCH_SIZE = 16
DEVICE = 'cpu'  # GPU 있으면 '0' 또는 'cuda'
PATIENCE = 20

print(f"에포크: {EPOCHS}")
print(f"배치 크기: {BATCH_SIZE}")
print(f"디바이스: {DEVICE}")
print(f"Early Stopping: {PATIENCE} 에포크")
print(f"검증 주기: 매 에포크마다 자동 실행")
print()

# ============================================================
# STEP 4: 전이학습 시작
# ============================================================
print("🚀 STEP 4: 전이학습 시작")
print("=" * 80)
print("⏰ 학습 중 실시간 mAP가 표시됩니다.")
print("   - 매 에포크마다 val 데이터셋으로 자동 평가")
print("   - 최고 성능 모델은 best.pt로 자동 저장")
print("=" * 80)
print()

start_time = time.time()

results = model.train(
    # 데이터 설정
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=640,
    batch=BATCH_SIZE,
    device=DEVICE,
    workers=4,
    
    # 최적화 설정 (전이학습용)
    optimizer='auto',          # AdamW 또는 SGD
    lr0=0.01,                 # 초기 학습률
    lrf=0.01,                 # 최종 학습률 (1% of lr0)
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,          # 처음 3 에포크는 워밍업
    warmup_momentum=0.8,
    
    # Early Stopping
    patience=PATIENCE,
    
    # 데이터 증강 (번호판 특화)
    hsv_h=0.015,              # 색상 변화 (±1.5%)
    hsv_s=0.7,                # 채도 변화
    hsv_v=0.4,                # 명도 변화
    degrees=10,               # 회전 (±10도)
    translate=0.1,            # 이동 (10%)
    scale=0.5,                # 크기 조절 (50~150%)
    shear=0.0,                # 전단 변환 비활성화
    perspective=0.0,          # 원근 왜곡 비활성화
    flipud=0.0,               # 상하 반전 비활성화
    fliplr=0.5,               # 좌우 반전 50%
    mosaic=1.0,               # 모자이크 증강
    mixup=0.0,                # 믹스업 비활성화
    copy_paste=0.0,           # 복사-붙여넣기 비활성화
    
    # 저장 설정
    save=True,
    save_period=10,           # 10 에포크마다 체크포인트 저장
    project=os.path.join(BASE_DIR, "runs", "segment"),
    name='train',
    exist_ok=False,
    
    # 검증 및 로그
    val=True,                 # 매 에포크 검증 (mAP 자동 계산)
    verbose=True,             # 상세 로그
    plots=True,               # 학습 그래프 생성
    
    # 기타
    seed=0,
    deterministic=True,
    single_cls=False,         # 다중 클래스
    rect=False,
    cos_lr=False,
    close_mosaic=10,          # 마지막 10 에포크는 모자이크 비활성화
    amp=False,                # CPU는 AMP 비활성화
    fraction=1.0,             # 전체 데이터 사용
    profile=False,
    freeze=None,              # 모든 레이어 학습
    overlap_mask=True,        # 마스크 겹침 허용
    mask_ratio=4,
    dropout=0.0,
    iou=0.6,
)

elapsed_time = time.time() - start_time

# ============================================================
# STEP 5: 학습 완료 요약
# ============================================================
print("\n" + "=" * 80)
print("✅ 전이학습 완료!")
print("=" * 80)

hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)

print(f"\n⏱️  학습 시간: {hours}시간 {minutes}분 {seconds}초")

best_model_path = os.path.join(results.save_dir, 'weights', 'best.pt')
last_model_path = os.path.join(results.save_dir, 'weights', 'last.pt')

print(f"\n📁 저장 위치:")
print(f"   결과 폴더: {results.save_dir}")
print(f"   최적 모델: {best_model_path}")
print(f"   최종 모델: {last_model_path}")

# ============================================================
# STEP 6: 학습 결과 분석
# ============================================================
print("\n📊 STEP 6: 학습 결과 분석")
print("-" * 80)

# results.csv 파일 확인
results_csv = os.path.join(results.save_dir, 'results.csv')
if os.path.exists(results_csv):
    import pandas as pd
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()  # 컬럼명 공백 제거
    
    print(f"\n총 학습 에포크: {len(df)}")
    
    # Segmentation 메트릭 확인
    if 'metrics/mAP50(M)' in df.columns:
        best_seg_map50 = df['metrics/mAP50(M)'].max()
        best_seg_map50_95 = df['metrics/mAP50-95(M)'].max()
        
        print(f"\n🎯 Segmentation 최고 성능:")
        print(f"   mAP50      : {best_seg_map50:.4f}")
        print(f"   mAP50-95   : {best_seg_map50_95:.4f}")
    
    # Box 메트릭 확인
    if 'metrics/mAP50(B)' in df.columns:
        best_box_map50 = df['metrics/mAP50(B)'].max()
        best_box_map50_95 = df['metrics/mAP50-95(B)'].max()
        
        print(f"\n📦 Bounding Box 최고 성능:")
        print(f"   mAP50      : {best_box_map50:.4f}")
        print(f"   mAP50-95   : {best_box_map50_95:.4f}")

# ============================================================
# STEP 7: 최적 모델 최종 평가
# ============================================================
print("\n🔍 STEP 7: 최적 모델 최종 평가")
print("-" * 80)

try:
    best_model = YOLO(best_model_path)
    
    print("\n검증 데이터셋 평가 중...")
    val_metrics = best_model.val(
        data=DATA_YAML,
        split='val',
        imgsz=640,
        batch=8,
        conf=0.001,
        iou=0.6,
        device=DEVICE,
        verbose=False
    )
    
    print("\n" + "=" * 80)
    print("📊 최종 평가 결과 (Validation Set)")
    print("=" * 80)
    
    if hasattr(val_metrics, 'seg') and val_metrics.seg:
        print("\n🎯 Segmentation 성능:")
        print(f"   Precision  : {val_metrics.seg.p[0]:.4f}")
        print(f"   Recall     : {val_metrics.seg.r[0]:.4f}")
        print(f"   mAP50      : {val_metrics.seg.map50:.4f}")
        print(f"   mAP50-95   : {val_metrics.seg.map:.4f}")
    
    if hasattr(val_metrics, 'box') and val_metrics.box:
        print("\n📦 Bounding Box 성능:")
        print(f"   Precision  : {val_metrics.box.p[0]:.4f}")
        print(f"   Recall     : {val_metrics.box.r[0]:.4f}")
        print(f"   mAP50      : {val_metrics.box.map50:.4f}")
        print(f"   mAP50-95   : {val_metrics.box.map:.4f}")
    
    # 클래스별 성능
    if hasattr(val_metrics.seg, 'ap_class_index'):
        print("\n📋 클래스별 Segmentation mAP50:")
        class_names = ['normal_plate', 'damaged', 'foreign', 'motorcycle']
        for i, ap in enumerate(val_metrics.seg.ap50):
            if i < len(class_names):
                print(f"   {class_names[i]:15s}: {ap:.4f}")
    
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 평가 중 오류: {e}")

# ============================================================
# STEP 8: 테스트 데이터셋 평가 (있는 경우)
# ============================================================
test_images = os.path.join(DATASET_DIR, "images", "test")
if os.path.exists(test_images):
    print("\n🧪 STEP 8: 테스트 데이터셋 평가")
    print("-" * 80)
    
    try:
        test_metrics = best_model.val(
            data=DATA_YAML,
            split='test',
            imgsz=640,
            batch=8,
            conf=0.001,
            iou=0.6,
            device=DEVICE,
            verbose=False
        )
        
        print("\n📊 테스트 데이터셋 결과:")
        print("-" * 80)
        
        if hasattr(test_metrics, 'seg') and test_metrics.seg:
            print(f"Seg mAP50      : {test_metrics.seg.map50:.4f}")
            print(f"Seg mAP50-95   : {test_metrics.seg.map:.4f}")
        
        if hasattr(test_metrics, 'box') and test_metrics.box:
            print(f"Box mAP50      : {test_metrics.box.map50:.4f}")
            print(f"Box mAP50-95   : {test_metrics.box.map:.4f}")
            
    except Exception as e:
        print(f"⚠️  테스트 평가 실패: {e}")

# ============================================================
# STEP 9: 결과 시각화 확인
# ============================================================
print("\n🎨 STEP 9: 생성된 시각화 자료")
print("-" * 80)

viz_files = {
    'results.png': '학습 메트릭 그래프',
    'confusion_matrix.png': '혼동 행렬',
    'val_batch0_pred.jpg': '검증 예측 샘플',
    'val_batch0_labels.jpg': '검증 라벨 샘플',
}

for filename, description in viz_files.items():
    filepath = os.path.join(results.save_dir, filename)
    if os.path.exists(filepath):
        print(f"✅ {description:25s}: {filepath}")
    else:
        print(f"⚪ {description:25s}: 생성되지 않음")

# ============================================================
# 마무리
# ============================================================
print("\n" + "=" * 80)
print("🎉 모든 작업 완료!")
print("=" * 80)

print("\n📚 다음 단계:")
print(f"   1. 학습 그래프 확인:")
print(f"      → {os.path.join(results.save_dir, 'results.png')}")
print()
print(f"   2. 모델 사용:")
print(f"      model = YOLO(r'{best_model_path}')")
print(f"      results = model.predict('test_image.jpg')")
print()
print(f"   3. 추가 학습 (Resume):")
print(f"      model = YOLO(r'{last_model_path}')")
print(f"      model.train(resume=True)")
print()
print(f"   4. 모델 내보내기:")
print(f"      model = YOLO(r'{best_model_path}')")
print(f"      model.export(format='onnx')  # ONNX, TensorRT 등")

print("\n" + "=" * 80)
print("✨ YOLOv8-Seg 전이학습 + mAP 평가 완료!")
print("=" * 80)