<<<<<<< HEAD
#!/usr/bin/env python3
"""
독립 실행형 번호판 텍스트 인식기
하나의 파일로 모든 기능 제공 - 별도 import 불필요
"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from ultralytics import YOLO
import easyocr
import re
from pathlib import Path

# 한글 폰트 설정 (matplotlib 한글 깨짐 방지)
plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei', 'Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

class LicensePlateTextRecognizer:
    def __init__(self, model_path, confidence_threshold=0.5):
        """
        초기화
        Args:
            model_path: 학습된 YOLOv8-Seg 모델 경로
            confidence_threshold: detection 신뢰도 임계값
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.ocr_reader = None
        
        # 결과 저장 디렉토리
        self.output_dir = Path("license_plate_results")
        self.output_dir.mkdir(exist_ok=True)
        
        self.load_model()
        self.setup_ocr()
        
    def load_model(self):
        """학습된 YOLO 모델 로드"""
        try:
            print(f"모델 로딩 중: {self.model_path}")
            self.model = YOLO(self.model_path)
            print("✓ YOLO 모델 로드 완료")
            
            # GPU 사용 가능하면 GPU로 설정
            if torch.cuda.is_available():
                self.device = 'cuda'
                print(f"✓ GPU 모드: {torch.cuda.get_device_name()}")
            else:
                self.device = 'cpu'
                print("✓ CPU 모드")
                
        except Exception as e:
            print(f"❌ 모델 로드 실패: {e}")
            raise
    
    def setup_ocr(self):
        """OCR 엔진 설정"""
        try:
            print("OCR 엔진 초기화 중...")
            # 한국어와 영어 지원
            self.ocr_reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())
            print("✓ EasyOCR 초기화 완료 (한국어, 영어 지원)")
        except Exception as e:
            print(f"❌ OCR 초기화 실패: {e}")
            print("pip install easyocr 실행해주세요")
            raise
    
    def detect_license_plates(self, image_path):
        """번호판 detection"""
        try:
            results = self.model(
                image_path,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False
            )
            return results[0] if results else None
        except Exception as e:
            print(f"Detection 실패: {e}")
            return None
    
    def extract_plate_regions(self, image, detection_result):
        """번호판 영역 추출"""
        plate_regions = []
        
        if detection_result is None or detection_result.boxes is None:
            return plate_regions
        
        # 원본 이미지를 numpy array로 변환
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                print(f"이미지 로드 실패: {image}")
                return plate_regions
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = np.array(image)
            if len(img_rgb.shape) == 3 and img_rgb.shape[2] == 3:
                pass
            else:
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
        
        boxes = detection_result.boxes.xyxy.cpu().numpy()
        confidences = detection_result.boxes.conf.cpu().numpy()
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            x1, y1, x2, y2 = map(int, box)
            
            # 경계 확인
            h, w = img_rgb.shape[:2]
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            # 번호판 영역 크롭
            plate_roi = img_rgb[y1:y2, x1:x2]
            
            if plate_roi.size == 0:
                continue
            
            plate_regions.append({
                'roi': plate_roi,
                'bbox': (x1, y1, x2, y2),
                'confidence': conf,
                'plate_id': i
            })
        
        return plate_regions
    
    def recognize_text_in_plate(self, plate_roi):
        """번호판 내 텍스트 OCR 인식"""
        try:
            if plate_roi.size == 0:
                return {'full_text': '', 'individual_texts': [], 'text_boxes': []}
                
            # OCR 실행
            ocr_results = self.ocr_reader.readtext(plate_roi, detail=1)
            
            texts = []
            text_boxes = []
            
            for (bbox, text, confidence) in ocr_results:
                # 신뢰도가 높고 의미있는 텍스트만 선별
                if confidence > 0.2 and len(text.strip()) > 0:
                    # 번호판 패턴 필터링 (숫자, 한글, 영어 조합)
                    clean_text = re.sub(r'[^\w가-힣]', '', text)
                    if len(clean_text) > 0:
                        texts.append({
                            'text': text.strip(),
                            'confidence': confidence,
                            'bbox': bbox
                        })
                        text_boxes.append(bbox)
            
            # 전체 텍스트 결합 (좌표 순으로 정렬)
            if texts:
                # x좌표로 정렬
                texts.sort(key=lambda t: t['bbox'][0][0])
                full_text = ''.join([t['text'] for t in texts])
            else:
                full_text = ''
            
            return {
                'full_text': full_text,
                'individual_texts': texts,
                'text_boxes': text_boxes
            }
            
        except Exception as e:
            print(f"OCR 실패: {e}")
            return {'full_text': '', 'individual_texts': [], 'text_boxes': []}
    
    def draw_results(self, image_path, detection_result, plate_texts):
        """결과 시각화"""
        # 원본 이미지 로드
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
            if img is None:
                print(f"이미지 로드 실패: {image_path}")
                return None
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = np.array(image_path)
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # 왼쪽: 번호판 detection 결과
        ax1 = axes[0]
        ax1.imshow(img_rgb)
        ax1.set_title('License Plate Detection Results', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        if detection_result and detection_result.boxes is not None:
            boxes = detection_result.boxes.xyxy.cpu().numpy()
            confidences = detection_result.boxes.conf.cpu().numpy()
            
            for i, (box, conf) in enumerate(zip(boxes, confidences)):
                x1, y1, x2, y2 = map(int, box)
                
                # 번호판 박스 그리기
                rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                   linewidth=3, edgecolor='red', 
                                   facecolor='none', alpha=0.8)
                ax1.add_patch(rect)
                
                # 신뢰도 텍스트
                ax1.text(x1, y1-10, f'Plate {i+1}: {conf:.2f}', 
                        fontsize=12, color='red', fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 오른쪽: 텍스트 인식 결과
        ax2 = axes[1]
        ax2.imshow(img_rgb)
        ax2.set_title('Text Recognition Results', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        # 전체 결과 텍스트
        result_text = "Recognized License Plate Text:\n\n"
        
        for i, (plate_info, text_info) in enumerate(plate_texts.items()):
            x1, y1, x2, y2 = plate_info
            full_text = text_info['full_text']
            individual_texts = text_info['individual_texts']
            
            # 번호판 박스
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                               linewidth=3, edgecolor='blue', 
                               facecolor='none', alpha=0.8)
            ax2.add_patch(rect)
            
            # 개별 텍스트 박스들
            for text_data in individual_texts:
                bbox = text_data['bbox']
                text = text_data['text']
                conf = text_data['confidence']
                
                # OCR bbox를 전체 이미지 좌표로 변환
                try:
                    ocr_x1 = x1 + bbox[0][0]
                    ocr_y1 = y1 + bbox[0][1] 
                    ocr_x2 = x1 + bbox[2][0]
                    ocr_y2 = y1 + bbox[2][1]
                    
                    # 텍스트 박스
                    text_rect = plt.Rectangle((ocr_x1, ocr_y1), 
                                            ocr_x2-ocr_x1, ocr_y2-ocr_y1,
                                            linewidth=2, edgecolor='green', 
                                            facecolor='yellow', alpha=0.3)
                    ax2.add_patch(text_rect)
                    
                    # 텍스트 표시
                    ax2.text(ocr_x1, ocr_y1-5, f'{text} ({conf:.2f})', 
                            fontsize=10, color='green', fontweight='bold',
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.9))
                except (IndexError, TypeError):
                    continue
            
            # 결과 텍스트 누적
            if full_text:
                result_text += f"Plate {i+1}: '{full_text}'\n"
                if individual_texts:
                    result_text += f"Confidence: {max([t['confidence'] for t in individual_texts]):.3f}\n\n"
                else:
                    result_text += f"Confidence: 0.000\n\n"
            else:
                result_text += f"Plate {i+1}: Text recognition failed\n\n"
        
        # 결과 텍스트 표시
        if detection_result and detection_result.boxes is not None:
            ax2.text(10, 30, result_text, fontsize=12, color='black', 
                    fontweight='bold', verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        return fig
    
    def process_single_image(self, image_path, show_plot=True, save_result=True):
        """단일 이미지 처리"""
        print(f"\n처리 중: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"❌ 이미지 파일이 존재하지 않습니다: {image_path}")
            return None
        
        # 1. 번호판 detection
        print("1. 번호판 detection...")
        detection_result = self.detect_license_plates(image_path)
        
        if detection_result is None or detection_result.boxes is None or len(detection_result.boxes) == 0:
            print("❌ 번호판을 찾을 수 없습니다")
            return None
        
        plate_count = len(detection_result.boxes)
        print(f"✓ {plate_count}개 번호판 발견")
        
        # 2. 번호판 영역 추출
        print("2. 번호판 영역 추출...")
        plate_regions = self.extract_plate_regions(image_path, detection_result)
        
        if not plate_regions:
            print("❌ 번호판 영역 추출 실패")
            return None
        
        # 3. 각 번호판에서 텍스트 인식
        print("3. 텍스트 OCR 인식...")
        plate_texts = {}
        
        for region in plate_regions:
            bbox = region['bbox']
            plate_roi = region['roi']
            plate_id = region['plate_id']
            
            print(f"   번호판 {plate_id + 1} 처리 중...")
            text_result = self.recognize_text_in_plate(plate_roi)
            plate_texts[bbox] = text_result
            
            if text_result['full_text']:
                print(f"   ✓ 인식된 텍스트: '{text_result['full_text']}'")
            else:
                print(f"   ❌ 텍스트 인식 실패")
        
        # 4. 결과 시각화
        print("4. 결과 시각화...")
        fig = self.draw_results(image_path, detection_result, plate_texts)
        
        if fig is None:
            print("❌ 시각화 실패")
            return None
        
        # 5. 결과 저장
        if save_result:
            image_name = Path(image_path).stem
            output_path = self.output_dir / f"{image_name}_result.png"
            fig.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ 결과 저장: {output_path}")
        
        # 6. 결과 표시
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        
        return {
            'detection_result': detection_result,
            'plate_texts': plate_texts,
            'plate_count': plate_count
        }


def check_dependencies():
    """필요한 라이브러리 확인"""
    print("필요한 라이브러리 확인 중...")
    
    required_libs = {
        'torch': 'PyTorch',
        'ultralytics': 'YOLOv8',
        'cv2': 'OpenCV',
        'easyocr': 'EasyOCR',
        'matplotlib': 'Matplotlib',
        'PIL': 'Pillow',
        'numpy': 'NumPy'
    }
    
    missing = []
    for lib, name in required_libs.items():
        try:
            if lib == 'cv2':
                import cv2
            elif lib == 'PIL':
                from PIL import Image
            else:
                __import__(lib)
            print(f"✓ {name}")
        except ImportError:
            missing.append(name)
            print(f"❌ {name}")
    
    if missing:
        print(f"\n누락된 라이브러리: {', '.join(missing)}")
        print("다음 명령어로 설치하세요:")
        
        install_commands = {
            'EasyOCR': 'pip install easyocr',
            'OpenCV': 'pip install opencv-python',
            'Matplotlib': 'pip install matplotlib',
            'Pillow': 'pip install Pillow',
            'NumPy': 'pip install numpy',
            'PyTorch': 'pip install torch',
            'YOLOv8': 'pip install ultralytics'
        }
        
        for lib in missing:
            if lib in install_commands:
                print(f"  {install_commands[lib]}")
        
        return False
    
    return True


def find_model():
    """사용 가능한 모델 찾기"""
    print("사용 가능한 모델 검색 중...")
    
    # 가능한 모델 경로들
    model_paths = [
        "runs/gpu_segment/gpu_optimized_experiment/weights/best.pt",
        "runs/segment/train/weights/best.pt",
        "runs/train/weights/best.pt",
        "best.pt",
        "yolov8n-seg.pt",
        "yolov8s-seg.pt",
        "yolov8m-seg.pt",
        "yolov8l-seg.pt",
        "yolov8x-seg.pt"
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            print(f"✓ 모델 발견: {path}")
            return path
    
    print("❌ 학습된 모델을 찾을 수 없습니다")
    print("다음 중 하나를 수행해주세요:")
    print("1. YOLOv8-Seg 모델 학습 실행")
    print("2. 기본 모델 다운로드:")
    print("   python -c \"from ultralytics import YOLO; YOLO('yolov8n-seg.pt')\"")
    
    return None


def find_test_images():
    """테스트 이미지 찾기"""
    print("테스트 이미지 검색 중...")
    
    # 테스트 폴더들
    test_dirs = ["test_images", "images", "data", "."]
    
    image_files = []
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            for ext in extensions:
                pattern = f"*{ext}"
                files = list(Path(test_dir).glob(pattern))
                files.extend(Path(test_dir).glob(pattern.upper()))
                image_files.extend(files)
    
    if image_files:
        print(f"✓ {len(image_files)}개 이미지 발견")
        for img in image_files[:5]:  # 처음 5개만 표시
            print(f"  - {img}")
        if len(image_files) > 5:
            print(f"  ... 및 {len(image_files)-5}개 더")
    else:
        print("❌ 테스트 이미지를 찾을 수 없습니다")
        print("test_images/ 폴더에 번호판 이미지를 넣어주세요")
    
    return image_files


def quick_test():
    """빠른 테스트"""
    print("="*60)
    print("번호판 텍스트 인식 빠른 테스트")
    print("="*60)
    
    # 1. 라이브러리 확인
    if not check_dependencies():
        return False
    
    # 2. 모델 확인
    model_path = find_model()
    if not model_path:
        return False
    
    # 3. 이미지 확인
    image_files = find_test_images()
    if not image_files:
        return False
    
    # 4. 첫 번째 이미지로 테스트
    test_image = str(image_files[0])
    print(f"\n테스트 이미지: {test_image}")
    print(f"사용 모델: {model_path}")
    
    try:
        # 인식기 생성
        recognizer = LicensePlateTextRecognizer(model_path, confidence_threshold=0.3)
        
        # 이미지 처리
        result = recognizer.process_single_image(test_image)
        
        if result:
            print("\n🎉 테스트 성공!")
            plate_count = result['plate_count']
            print(f"감지된 번호판: {plate_count}개")
            
            for i, (bbox, text_info) in enumerate(result['plate_texts'].items()):
                full_text = text_info['full_text']
                if full_text:
                    print(f"  번호판 {i+1}: '{full_text}'")
                else:
                    print(f"  번호판 {i+1}: 텍스트 인식 실패")
            
            print(f"\n결과 저장: license_plate_results/")
            return True
        else:
            print("\n❌ 번호판을 찾을 수 없습니다")
            return False
            
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return False


def interactive_test():
    """대화형 테스트"""
    print("="*60)
    print("번호판 텍스트 인식 대화형 테스트")
    print("="*60)
    
    # 1. 라이브러리 확인
    if not check_dependencies():
        return False
    
    # 2. 모델 확인
    model_path = find_model()
    if not model_path:
        return False
    
    # 3. 이미지 확인
    image_files = find_test_images()
    
    print(f"\n사용 가능한 이미지:")
    if image_files:
        for i, img_path in enumerate(image_files):
            print(f"{i+1}. {img_path}")
    else:
        print("없음")
        return False
    
    # 4. 이미지 선택
    try:
        choice = input(f"\n테스트할 이미지 번호 (1-{len(image_files)}) 또는 경로 입력: ").strip()
        
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(image_files):
                test_image = str(image_files[idx])
            else:
                print("잘못된 번호입니다")
                return False
        else:
            test_image = choice
            if not os.path.exists(test_image):
                print(f"파일이 존재하지 않습니다: {test_image}")
                return False
        
        # 5. 설정
        conf_input = input("Detection 신뢰도 임계값 (기본값: 0.3): ").strip()
        confidence = 0.3 if not conf_input else float(conf_input)
        
        print(f"\n설정:")
        print(f"  이미지: {test_image}")
        print(f"  모델: {model_path}")
        print(f"  신뢰도: {confidence}")
        print(f"\n처리 시작...")
        
        # 6. 처리 실행
        recognizer = LicensePlateTextRecognizer(model_path, confidence)
        result = recognizer.process_single_image(test_image)
        
        if result:
            print("\n✅ 처리 완료!")
            plate_count = result['plate_count']
            print(f"발견된 번호판: {plate_count}개")
            
            for i, (bbox, text_info) in enumerate(result['plate_texts'].items()):
                full_text = text_info['full_text']
                individual_texts = text_info['individual_texts']
                
                if full_text:
                    print(f"  번호판 {i+1}: '{full_text}'")
                    if individual_texts:
                        max_conf = max([t['confidence'] for t in individual_texts])
                        print(f"    신뢰도: {max_conf:.3f}")
                else:
                    print(f"  번호판 {i+1}: 텍스트 인식 실패")
        else:
            print("\n❌ 번호판을 찾을 수 없습니다")
            print("더 낮은 신뢰도나 다른 이미지로 시도해보세요")
        
        return True
        
    except KeyboardInterrupt:
        print("\n사용자 중단")
        return False
    except Exception as e:
        print(f"\n❌ 오류: {e}")
        return False


def main():
    """메인 함수"""
    print("번호판 텍스트 인식 시스템")
    print("=" * 40)
    print("1. 빠른 테스트 (자동)")
    print("2. 대화형 테스트 (수동)")
    print("3. 의존성 확인")
    print("4. 종료")
    
    while True:
        try:
            choice = input("\n선택 (1-4): ").strip()
            
            if choice == "1":
                quick_test()
                break
            elif choice == "2":
                interactive_test()
                break
            elif choice == "3":
                check_dependencies()
                find_model()
                find_test_images()
            elif choice == "4":
                print("종료")
                break
            else:
                print("1, 2, 3, 4 중 선택해주세요")
                
        except KeyboardInterrupt:
            print("\n종료")
            break
        except Exception as e:
            print(f"오류: {e}")


if __name__ == "__main__":
    main()
=======
# License-Plate

