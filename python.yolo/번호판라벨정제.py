#!/usr/bin/env python3
"""
labels.csv 정제 스크립트
- 번호판 패턴 추출
- 불필요한 접미사/숫자 제거
- 정제 전/후 비교 리포트 출력
"""

import pandas as pd
import re
from pathlib import Path
import argparse
import sys

# ===============================
# 번호판 정규식 패턴 (다양한 형식 지원)
# ===============================
PLATE_PATTERNS = [
    re.compile(r'(\d{2,3}[가-힣]\d{4})'),      # 표준: 12가3456, 123가4567
    re.compile(r'(\d{2,3}[가-힣]\d{2,4})'),    # 변형: 12가34, 12가345
    re.compile(r'([가-힣]{2,}\d{2}[가-힣]\d{4})'),  # 지역: 서울12가3456
    re.compile(r'(\d{2}[가-힣]\d{2,4})'),      # 짧은 형식: 12가34
]

def extract_clean_plate(label: str):
    """
    라벨 문자열에서 실제 번호판만 추출
    여러 패턴을 시도하여 가장 긴 매칭 반환
    """
    # 모든 패턴 시도
    matches = []
    for pattern in PLATE_PATTERNS:
        match = pattern.search(label)
        if match:
            matches.append(match.group(1))
    
    # 가장 긴 매칭 반환 (더 완전한 번호판일 가능성)
    if matches:
        return max(matches, key=len)
    
    # 패턴 매칭 실패 시, 숫자+한글+숫자 조합이 있으면 그대로 반환
    clean = re.sub(r'[^0-9가-힣]', '', label)
    if clean and any(c.isdigit() for c in clean) and any('가' <= c <= '힣' for c in clean):
        return clean
    
    return None

def find_csv_path():
    """
    labels.csv 파일을 자동으로 찾기
    """
    # 현재 디렉토리에서 찾기
    current_dir = Path.cwd()
    
    # 가능한 경로들
    possible_paths = [
        current_dir / "cropped_images" / "labels.csv",
        current_dir / "labels.csv",
        Path("cropped_images") / "labels.csv",
        Path("labels.csv"),
    ]
    
    for path in possible_paths:
        if path.exists():
            return path
    
    return None

def main():
    parser = argparse.ArgumentParser(description='번호판 라벨 정제')
    parser.add_argument('--csv', type=str, help='labels.csv 파일 경로')
    parser.add_argument('--output', type=str, help='출력 파일명 (기본: labels_clean.csv)')
    args = parser.parse_args()
    
    print("=" * 70)
    print("📋 라벨 정제 및 검증 시작")
    print("=" * 70)
    
    # CSV 파일 경로 찾기
    if args.csv:
        csv_path = Path(args.csv)
    else:
        csv_path = find_csv_path()
    
    if csv_path is None or not csv_path.exists():
        print(f"\n❌ labels.csv를 찾을 수 없습니다!")
        print("\n📂 다음 경로를 확인해주세요:")
        print("   1. cropped_images/labels.csv")
        print("   2. labels.csv")
        print("\n또는 직접 경로를 지정:")
        print("   python label_cleaner.py --csv <경로>")
        sys.exit(1)
    
    print(f"\n✓ CSV 파일: {csv_path}")
    
    # CSV 로드
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ 원본 라벨 수: {len(df)}개")
    except Exception as e:
        print(f"❌ CSV 로드 실패: {e}")
        sys.exit(1)
    
    # 정제 수행
    print("\n🔄 정제 진행 중...")
    df["clean_label"] = df["label"].apply(extract_clean_plate)
    
    # 통계
    total = len(df)
    success = df["clean_label"].notna().sum()
    failed = df["clean_label"].isna().sum()
    
    print("\n" + "=" * 70)
    print("📊 정제 결과")
    print("=" * 70)
    print(f"✅ 성공적으로 정제됨: {success}개 ({100*success/total:.1f}%)")
    print(f"❌ 번호판 추출 실패: {failed}개 ({100*failed/total:.1f}%)")
    
    # 실패 샘플 상세 분석
    if failed > 0:
        print(f"\n⚠️  추출 실패 샘플 분석:")
        failed_samples = df[df["clean_label"].isna()]["label"].head(20)
        for i, v in enumerate(failed_samples, 1):
            # 숫자와 한글 개수 분석
            num_digits = sum(c.isdigit() for c in str(v))
            num_hangul = sum('가' <= c <= '힣' for c in str(v))
            print(f"  {i:2d}. {v:30s} (숫자:{num_digits}, 한글:{num_hangul})")
        
        if failed > 20:
            print(f"  ... 외 {failed-20}개")
        
        print("\n💡 실패 원인 분석:")
        print("   - 한글이 없는 순수 숫자만 있는 경우")
        print("   - 번호판 형식이 아닌 잘못된 라벨")
        print("   - 특수문자나 공백만 있는 경우")
    
    # 성공 샘플
    if success > 0:
        print(f"\n✅ 정제 성공 샘플 (랜덤 20개):")
        sample_count = min(20, success)
        sample_df = df[df["clean_label"].notna()].sample(sample_count)
        for i, row in enumerate(sample_df.itertuples(), 1):
            original = str(row.label)[:30]  # 길면 자르기
            cleaned = row.clean_label
            print(f"  {i:2d}. {original:30s} → {cleaned}")
    
    # 최종 학습용 CSV 생성
    clean_df = df[df["clean_label"].notna()].copy()
    clean_df = clean_df[["image_path", "clean_label"]]
    clean_df.rename(columns={"clean_label": "label"}, inplace=True)
    
    # 출력 경로 결정
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = csv_path.parent / "labels_clean.csv"
    
    # 저장
    clean_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print("\n" + "=" * 70)
    print("💾 최종 결과")
    print("=" * 70)
    print(f"✓ 학습 가능 데이터: {len(clean_df)}개")
    print(f"✓ 저장 위치: {output_path}")
    
    # 길이 분포
    print("\n📏 라벨 길이 분포:")
    length_counts = clean_df["label"].str.len().value_counts().sort_index()
    for length, count in length_counts.items():
        bar = "█" * int(count / max(length_counts) * 30)
        print(f"  {length:2d}자: {count:4d}개 {bar}")
    
    # 문자 종류 분석
    print("\n🔤 포함된 문자 종류:")
    all_chars = set(''.join(clean_df["label"]))
    
    digits = sorted([c for c in all_chars if c.isdigit()])
    hangul = sorted([c for c in all_chars if '가' <= c <= '힣'])
    
    if digits:
        print(f"  숫자: {' '.join(digits)}")
    if hangul:
        print(f"  한글: {' '.join(hangul)}")
    
    print("\n" + "=" * 70)
    print("🎯 다음 단계")
    print("=" * 70)
    print("1. 정제된 라벨 확인:")
    print(f"   cat {output_path}")
    print()
    print("2. CTC 모델 학습:")
    print(f"   python ctc_train.py --csv {output_path}")
    print()
    print("🚀 CTC 학습에 최적화된 깨끗한 라벨셋 완성!")
    print("=" * 70)

if __name__ == "__main__":
    main()