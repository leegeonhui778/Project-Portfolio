import pandas as pd
import os

# CSV 파일 경로
dataset_base_dir = './dataset'
csv_files = ['train.csv', 'val.csv', 'test.csv']

print("CSV 파일 구조 분석 시작...\n")

for csv_file in csv_files:
    csv_path = os.path.join(dataset_base_dir, csv_file)
    
    if os.path.exists(csv_path):
        print(f"📄 {csv_file} 분석:")
        df = pd.read_csv(csv_path)
        
        print(f"   - 총 행 수: {len(df)}")
        print(f"   - 컬럼명: {list(df.columns)}")
        print(f"   - 데이터 타입:")
        for col in df.columns:
            print(f"     {col}: {df[col].dtype}")
        
        print(f"   - 처음 3개 행 예시:")
        print(df.head(3))
        print("-" * 60)
    else:
        print(f"❌ {csv_path} 파일을 찾을 수 없습니다.")

print("\n🔍 중요한 질문들:")
print("1. annotation 정보가 어떤 컬럼에 들어있나요?")
print("   - bounding box 좌표? (x, y, width, height)")
print("   - segmentation polygon 좌표?")
print("   - 클래스 정보는 어떤 컬럼인가요?")
print("\n2. 좌표 형식은 어떻게 되어있나요?")
print("   - 절대 좌표 (픽셀 단위)?")
print("   - 정규화된 좌표 (0~1)?")
print("\n위 정보를 확인한 후 변환 코드를 수정해야 합니다!")