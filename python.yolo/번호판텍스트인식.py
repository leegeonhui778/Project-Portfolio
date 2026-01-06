"""
학습된 CTC 모델로 번호판 인식하기
간단한 실행 버전
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ==================== 설정 ====================
MODEL_PATH = 'best_model.pth'  # 모델 파일 경로
IMG_HEIGHT = 64
IMG_WIDTH = 192

# ==================== 이미지 읽기 ====================
def load_image(image_path):
    """유니코드 경로 지원 이미지 읽기"""
    try:
        with open(image_path, "rb") as f:
            bytes_data = bytearray(f.read())
        numpyarray = np.asarray(bytes_data, dtype=np.uint8)
        img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"❌ 이미지 로드 실패: {e}")
        return None

# ==================== 전처리 ====================
def preprocess(image):
    """이미지 전처리"""
    # RGB 변환
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 리사이즈
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    
    # 정규화
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    
    # 텐서 변환
    img = torch.from_numpy(img.transpose(2, 0, 1)).float()
    return img.unsqueeze(0)  # 배치 차원 추가

# ==================== 모델 정의 ====================
class CRNN(nn.Module):
    def __init__(self, num_chars, hidden_size=256, num_layers=2):
        super().__init__()
        
        # CNN
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        
        # RNN
        self.rnn = nn.LSTM(512 * 3, hidden_size, num_layers,
                          bidirectional=True, batch_first=True, 
                          dropout=0.3 if num_layers > 1 else 0)
        
        # 출력층
        self.fc = nn.Linear(hidden_size * 2, num_chars)
        
    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(0, 2, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.fc(rnn_out)
        return output.permute(1, 0, 2)

# ==================== 디코딩 ====================
def decode(output, idx_to_char):
    """CTC 출력을 텍스트로 변환"""
    # 확률 계산
    probs = torch.softmax(output, dim=2)
    max_probs, preds = probs.max(2)
    
    preds = preds.transpose(1, 0).squeeze(0)
    max_probs = max_probs.transpose(1, 0).squeeze(0)
    
    # CTC 디코딩 (중복 제거)
    chars = []
    confidences = []
    prev = None
    
    for idx, prob in zip(preds, max_probs):
        idx = idx.item()
        prob = prob.item()
        
        if idx != 0 and idx != prev:  # blank 아니고 이전과 다르면
            char = idx_to_char.get(idx, '')
            if char:
                chars.append(char)
                confidences.append(prob)
        prev = idx
    
    text = ''.join(chars)
    confidence = np.mean(confidences) if confidences else 0.0
    
    return text, confidence

# ==================== 번호판 인식 함수 ====================
def recognize_plate(image_path, model, idx_to_char, device='cpu'):
    """번호판 인식"""
    # 이미지 로드
    image = load_image(image_path)
    if image is None:
        return "", 0.0
    
    # 전처리
    img_tensor = preprocess(image).to(device)
    
    # 추론
    with torch.no_grad():
        output = model(img_tensor)
    
    # 디코딩
    text, confidence = decode(output, idx_to_char)
    
    return text, confidence

# ==================== 메인 실행 ====================
def main():
    print("="*80)
    print("🚗 번호판 인식 시스템")
    print("="*80)
    
    # 모델 로드
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ 모델 파일이 없습니다: {MODEL_PATH}")
        print("먼저 CTC_model_training.py로 모델을 학습시켜주세요.")
        return
    
    print(f"\n📦 모델 로딩 중: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location='cpu')
    
    idx_to_char = checkpoint['idx_to_char']
    num_chars = len(checkpoint['char_to_idx'])
    
    model = CRNN(num_chars)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    print(f"✅ 모델 로드 완료!")
    if 'accuracy' in checkpoint:
        print(f"   학습 정확도: {checkpoint['accuracy']*100:.2f}%")
    
    # 테스트 이미지 경로 설정
    test_folder = r"C:\Users\user\Git\dataset\test"
    
    if not os.path.exists(test_folder):
        print(f"\n❌ 테스트 폴더가 없습니다: {test_folder}")
        print("폴더 경로를 확인해주세요.")
        return
    
    # 이미지 파일 찾기
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend(Path(test_folder).glob(f'*{ext}'))
        image_files.extend(Path(test_folder).glob(f'*{ext.upper()}'))
    
    image_files = sorted(image_files)
    
    if not image_files:
        print(f"\n❌ 이미지 파일이 없습니다: {test_folder}")
        return
    
    print(f"\n📁 테스트 폴더: {test_folder}")
    print(f"🖼️  이미지 수: {len(image_files)}개")
    print("\n" + "="*80)
    print("인식 결과")
    print("="*80)
    
    # 인식 실행
    results = []
    for i, img_path in enumerate(image_files[:], 1):  # 처음 20개만
        text, confidence = recognize_plate(str(img_path), model, idx_to_char)
        
        filename = img_path.name
        results.append((filename, text, confidence))
        
        # 결과 출력
        status = "✅" if confidence > 0.8 else "⚠️"
        print(f"{status} {i:3d}. {filename:40s} -> {text:15s} (신뢰도: {confidence*100:5.1f}%)")
    
    # 통계
    if results:
        confidences = [c for _, _, c in results]
        avg_conf = np.mean(confidences)
        
        print("\n" + "="*80)
        print("통계")
        print("="*80)
        print(f"처리된 이미지: {len(results)}개")
        print(f"평균 신뢰도: {avg_conf*100:.2f}%")
        print(f"높은 신뢰도(>80%): {sum(1 for c in confidences if c > 0.8)}개")
        print(f"낮은 신뢰도(<80%): {sum(1 for c in confidences if c <= 0.8)}개")
    
    print("\n✅ 완료!")
    print("\n💡 전체 이미지를 처리하려면 코드에서 [:20] 부분을 제거하세요.")

# ==================== 개별 이미지 인식 예제 ====================
def recognize_single_image(image_path):
    """단일 이미지 인식 (사용 예제)"""
    # 모델 로드
    checkpoint = torch.load(MODEL_PATH, map_location='cpu')
    idx_to_char = checkpoint['idx_to_char']
    num_chars = len(checkpoint['char_to_idx'])
    
    model = CRNN(num_chars)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    # 인식
    text, confidence = recognize_plate(image_path, model, idx_to_char)
    
    print(f"\n📷 이미지: {image_path}")
    print(f"🚗 번호판: {text}")
    print(f"📊 신뢰도: {confidence*100:.2f}%")
    
    return text, confidence

if __name__ == "__main__":
    # 메인 함수 실행 (여러 이미지 처리)
    main()
    
    # 또는 개별 이미지 처리:
    # recognize_single_image(r"C:\Users\user\Git\dataset\test\06로_8727_09351104.jpg")