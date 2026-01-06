#!/usr/bin/env python3
"""
cropped_images 폴더의 모든 이미지에 대한 labels.csv 생성
- 1,068개 이미지를 모두 활용
- 파일명에서 번호판 텍스트 추출
"""

import pandas as pd
from pathlib import Path
import re
from tqdm import tqdm
from PIL import Image

def extract_plate_text(filename):
    """파일명에서 번호판 텍스트 추출"""
    # 확장자 제거
    name = Path(filename).stem
    
    # 패턴 1: "19외 0146" 형식
    # 공백 제거
    text = name.replace(' ', '')
    
    # 패턴 2: "6613_05583963_9_plate" 형식
    # _plate 제거
    text = text.replace('_plate', '')
    
    # 패턴 3: 언더스코어로 구분된 경우 첫 부분 사용
    # 예: "1751_13290208_0" -> 숫자_숫자_용도 형식으로 보임
    parts = text.split('_')
    
    # 번호판 형식 추론
    # 한글이 포함되어 있으면 그대로 사용
    if any('\uac00' <= c <= '\ud7a3' for c in text):
        # 한글이 있으면 숫자+한글 추출
        # 예: "19외0146"
        plate_text = text
    else:
        # 한글이 없으면 언더스코어로 구분된 형식
        # 예: "1751_13290208_0" -> 지역번호 없이 숫자만
        if len(parts) >= 2:
            # 숫자+용도 형식으로 변환
            # 마지막이 용도 코드인 것으로 추정
            plate_text = ''.join(parts)
        else:
            plate_text = text
    
    # 유효하지 않은 문자 제거 (알파벳, 숫자, 한글만)
    cleaned = ''
    for char in plate_text:
        if char.isalnum() or '\uac00' <= char <= '\ud7a3':
            cleaned += char
    
    return cleaned

def is_valid_image(image_path):
    """이미지가 유효한지 확인"""
    try:
        img = Image.open(image_path)
        width, height = img.size
        # 너무 작은 이미지 제외
        if width < 20 or height < 10:
            return False
        return True
    except:
        return False

def main():
    """메인 함수"""
    print("="*60)
    print("모든 이미지에 대한 라벨 생성")
    print("="*60)
    
    # cropped_images 폴더 (절대 경로)
    image_dir = Path(r"C:\Users\user\Git\license_plate_analysis\cropped_images")
    
    # 또는 상대 경로가 있다면
    if not image_dir.exists():
        image_dir = Path("cropped_images")
    
    # python.yolo 폴더에 cropped_images가 있는지 확인
    if not image_dir.exists():
        image_dir = Path("../license_plate_analysis/cropped_images")
    
    if not image_dir.exists():
        print(f"❌ 폴더가 없습니다: {image_dir}")
        return
    
    # 모든 이미지 파일 찾기
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(list(image_dir.glob(ext)))
    
    print(f"\n✓ 발견된 이미지: {len(image_files)}개")
    
    # 라벨 생성
    results = []
    skipped = 0
    invalid_images = 0
    empty_labels = 0
    
    print(f"\n라벨 추출 중...")
    
    for img_path in tqdm(image_files):
        # 이미지 유효성 확인
        if not is_valid_image(img_path):
            invalid_images += 1
            continue
        
        # 파일명에서 텍스트 추출
        label_text = extract_plate_text(img_path.name)
        
        # 빈 라벨 스킵
        if not label_text or len(label_text) < 2:
            empty_labels += 1
            continue
        
        # 너무 긴 라벨 스킵 (오류일 가능성)
        if len(label_text) > 20:
            skipped += 1
            continue
        
        results.append({
            'image_path': str(img_path),
            'label': label_text
        })
    
    # DataFrame 생성
    df = pd.DataFrame(results)
    
    print(f"\n{'='*60}")
    print("추출 결과")
    print("="*60)
    print(f"✓ 성공: {len(results)}개")
    print(f"✗ 유효하지 않은 이미지: {invalid_images}개")
    print(f"✗ 빈 라벨: {empty_labels}개")
    print(f"✗ 스킵됨: {skipped}개")
    
    if len(results) == 0:
        print("\n❌ 추출된 라벨이 없습니다!")
        print("\n파일명 샘플:")
        for i, img in enumerate(list(image_files)[:5]):
            print(f"  {img.name}")
        return
    
    # CSV 저장
    output_csv = image_dir / "labels.csv"
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    print(f"\n✓ CSV 저장: {output_csv}")
    
    # 샘플 표시
    print(f"\n샘플 라벨 (랜덤 20개):")
    sample_df = df.sample(min(20, len(df)))
    for i, row in enumerate(sample_df.itertuples(), 1):
        print(f"  {i}. {Path(row.image_path).name[:30]:30s} → '{row.label}'")
    
    # 통계
    print(f"\n📊 통계:")
    print(f"  - 총 라벨 수: {len(df)}개")
    print(f"  - 고유 라벨 수: {df['label'].nunique()}개")
    print(f"  - 평균 길이: {df['label'].str.len().mean():.1f}자")
    print(f"  - 최소 길이: {df['label'].str.len().min()}자")
    print(f"  - 최대 길이: {df['label'].str.len().max()}자")
    
    # 라벨 길이 분포
    print(f"\n라벨 길이 분포:")
    length_counts = df['label'].str.len().value_counts().sort_index()
    for length, count in length_counts.items():
        print(f"  - {length}자: {count}개")
    
    # 가장 많은 라벨
    print(f"\n가장 많이 등장하는 라벨 Top 10:")
    top_labels = df['label'].value_counts().head(10)
    for label, count in top_labels.items():
        print(f"  - '{label}': {count}개")
    
    # 다음 단계
    print(f"\n{'='*60}")
    print("다음 단계")
    print("="*60)
    print("1. 라벨 확인 및 정제:")
    print("   python clean_labels.py")
    print("")
    print("2. CTC 모델 훈련:")
    print("   python ctc_train_fixed.py")
    print("")
    print(f"🎉 이제 {len(df)}개 데이터로 훈련할 수 있습니다!")
    print("   (기존 95개 대비 약 {}배 증가!)".format(len(df) // 95 if len(df) > 0 else 0))

if __name__ == "__main__":
    main()