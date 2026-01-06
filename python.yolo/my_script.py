import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
import torch.nn as nn
import torch.nn.functional as F

class LicensePlateRecognizer:
    def __init__(self):
        # YOLO 모델 초기화 (번호판 검출용)
        self.yolo_model = None
        self.ctc_model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 한국 번호판 문자 세트
        self.char_set = '0123456789가나다라마바사아자차카타파하허호고노도로모보소오조코토포구누두루무부수우주쿠투푸거너더러머버서어저처커터퍼'
        self.char_to_idx = {char: idx for idx, char in enumerate(self.char_set)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        
        # 결과 저장 디렉토리 설정
        self.output_dir = Path("license_plate_results")
        self.output_dir.mkdir(exist_ok=True)
    
    def load_yolo_model(self, model_path='yolov8s.pt'):
        """YOLO 모델 로드"""
        try:
            self.yolo_model = YOLO(model_path)
            print(f"YOLO 모델 로드 완료: {model_path}")
        except Exception as e:
            print(f"YOLO 모델 로드 실패: {e}")
            # YOLOv8 pretrained 모델 다운로드
            self.yolo_model = YOLO('yolov8s.pt')
            print("기본 YOLOv8s 모델 로드 완료")
    
    def train_yolo_model(self, dataset_path, epochs=100):
        """YOLO 모델 훈련"""
        if not self.yolo_model:
            self.load_yolo_model()
        
        # 번호판 검출용 YOLO 모델 훈련
        results = self.yolo_model.train(
            data=dataset_path,
            epochs=epochs,
            imgsz=640,
            project='license_plate_yolo',
            name='train',
            save=True,
            plots=True
        )
        
        # mAP 결과 출력
        print(f"훈련 완료 - mAP50: {results.maps[0]:.4f}")
        return results
    
    def detect_license_plates(self, image_path, confidence=0.5):
        """번호판 검출 및 바운딩 박스 그리기"""
        if not self.yolo_model:
            self.load_yolo_model()
        
        # 이미지 로드
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
        
        # YOLO 추론
        results = self.yolo_model(image, conf=confidence)
        
        # 결과 처리
        detections = []
        annotated_image = image.copy()
        
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    # 바운딩 박스 좌표
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().numpy()
                    
                    # 바운딩 박스 그리기
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_image, f'Plate: {conf:.2f}', 
                              (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # 번호판 영역 추출
                    plate_region = image[y1:y2, x1:x2]
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'plate_image': plate_region
                    })
        
        return annotated_image, detections
    
    def save_detected_plates(self, image_path, detections):
        """검출된 번호판들을 개별 이미지로 저장"""
        base_name = Path(image_path).stem
        saved_files = []
        
        for i, detection in enumerate(detections):
            plate_img = detection['plate_image']
            
            # 번호판 이미지 저장
            plate_filename = f"{base_name}_plate_{i}.jpg"
            plate_path = self.output_dir / plate_filename
            cv2.imwrite(str(plate_path), plate_img)
            saved_files.append(plate_path)
            
            # 단일행/다중행 분류를 위한 전처리
            height, width = plate_img.shape[:2]
            
            if height > width * 0.4:  # 세로가 긴 경우 (다중행)
                # 상하 분할
                mid_h = height // 2
                top_half = plate_img[:mid_h, :]
                bottom_half = plate_img[mid_h:, :]
                
                # d1, d2 저장
                d1_filename = f"{base_name}_d1_{i}.jpg"
                d2_filename = f"{base_name}_d2_{i}.jpg"
                d1_path = self.output_dir / d1_filename
                d2_path = self.output_dir / d2_filename
                
                cv2.imwrite(str(d1_path), top_half)
                cv2.imwrite(str(d2_path), bottom_half)
                saved_files.extend([d1_path, d2_path])
            else:  # 가로가 긴 경우 (단일행)
                # s1 저장
                s1_filename = f"{base_name}_s1_{i}.jpg"
                s1_path = self.output_dir / s1_filename
                cv2.imwrite(str(s1_path), plate_img)
                saved_files.append(s1_path)
        
        return saved_files
    
    def create_labels_for_training(self, image_files, manual_labels=None):
        """CTC 모델 훈련용 라벨 생성"""
        labels = {}
        
        if manual_labels:
            # 수동으로 제공된 라벨 사용
            labels = manual_labels
        else:
            # 간단한 더미 라벨 생성 (실제로는 수동 라벨링 필요)
            for img_file in image_files:
                filename = Path(img_file).name
                # 예시 라벨 (실제 구현시에는 수동 라벨링 도구 필요)
                if 's1' in filename:
                    labels[filename] = '12가3456'
                elif 'd1' in filename:
                    labels[filename] = '12가'
                elif 'd2' in filename:
                    labels[filename] = '3456'
                else:
                    labels[filename] = '12가3456'
        
        # 라벨 파일 저장
        label_file = self.output_dir / "labels.json"
        with open(label_file, 'w', encoding='utf-8') as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        
        return labels

class CTCModel(nn.Module):
    """CTC 기반 텍스트 인식 모델"""
    def __init__(self, num_classes, input_height=32, input_width=128):
        super(CTCModel, self).__init__()
        
        self.input_height = input_height
        self.input_width = input_width
        
        # CNN 백본
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        
        # RNN
        self.rnn = nn.LSTM(256 * 2, 256, bidirectional=True, batch_first=True)
        
        # 분류 레이어
        self.classifier = nn.Linear(512, num_classes + 1)  # +1 for blank token
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN 특징 추출
        conv_out = self.cnn(x)  # [B, 256, H/16, W/16]
        
        # RNN 입력을 위한 reshape
        b, c, h, w = conv_out.size()
        conv_out = conv_out.view(b, c * h, w).permute(0, 2, 1)  # [B, W, C*H]
        
        # RNN
        rnn_out, _ = self.rnn(conv_out)  # [B, W, 512]
        
        # 분류
        output = self.classifier(rnn_out)  # [B, W, num_classes+1]
        
        return output

def main():
    """메인 실행 함수"""
    recognizer = LicensePlateRecognizer()
    
    print("=== 자동차 번호판 인식 시스템 ===")
    print("1. YOLO 모델 로드")
    recognizer.load_yolo_model()
    
    # 예시 이미지 경로 (실제 사용시 변경 필요)
    test_image = "sample_car.jpg"
    
    if os.path.exists(test_image):
        print(f"\n2. 번호판 검출: {test_image}")
        try:
            # 번호판 검출
            annotated_img, detections = recognizer.detect_license_plates(test_image)
            
            # 결과 이미지 저장
            result_path = recognizer.output_dir / "detected_result.jpg"
            cv2.imwrite(str(result_path), annotated_img)
            print(f"검출 결과 저장: {result_path}")
            print(f"검출된 번호판 수: {len(detections)}")
            
            if detections:
                print("\n3. 번호판 이미지 저장")
                saved_files = recognizer.save_detected_plates(test_image, detections)
                for file in saved_files:
                    print(f"저장: {file}")
                
                print("\n4. 라벨 생성")
                labels = recognizer.create_labels_for_training(saved_files)
                print(f"생성된 라벨: {len(labels)}개")
            
        except Exception as e:
            print(f"처리 중 오류 발생: {e}")
    else:
        print(f"테스트 이미지가 없습니다: {test_image}")
        print("실제 차량 이미지를 준비하여 테스트해주세요.")
    
    print("\n=== CTC 모델 정보 ===")
    print("CTC 모델은 별도 훈련이 필요합니다.")
    print("라벨링된 데이터셋으로 훈련 후 텍스트 인식이 가능합니다.")
    
    # CTC 모델 구조 출력
    ctc_model = CTCModel(len(recognizer.char_set))
    print(f"CTC 모델 구조: {ctc_model}")

if __name__ == "__main__":
    main()