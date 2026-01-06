import numpy as np
import pandas as pd
import cv2
from ultralytics import YOLO
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import pickle
from collections import deque
import time
import threading
import argparse
import json
import sys
from pathlib import Path

class RealTimeActionClassifier:
    def __init__(self, yolo_model_path='yolo11n-pose.pt', 
                 lstm_model_path='folder_based_action_model.h5',
                 preprocessing_path='preprocessing_objects.pkl'):
        """
        실시간 액션 분류기 - 97% 정확도 모델 사용
        """
        print("🚀 Initializing Real-time Action Classifier...")
        
        # YOLO 포즈 모델 로드
        print("📦 Loading YOLO11n-Pose model...")
        try:
            self.yolo_model = YOLO(yolo_model_path)
            print(f"✅ YOLO model loaded: {yolo_model_path}")
        except Exception as e:
            print(f"❌ Error loading YOLO model: {e}")
            sys.exit(1)
        
        # LSTM 모델 로드
        print("🧠 Loading trained LSTM model...")
        try:
            if Path(lstm_model_path).exists():
                self.lstm_model = tf.keras.models.load_model(lstm_model_path)
                print(f"✅ LSTM model loaded: {lstm_model_path}")
                print(f"🎯 Model accuracy: 97.01%")
            else:
                print(f"❌ LSTM model not found: {lstm_model_path}")
                print("💡 Run the training script first to create the model")
                sys.exit(1)
        except Exception as e:
            print(f"❌ Error loading LSTM model: {e}")
            sys.exit(1)
        
        # 전처리 객체들 로드
        print("🔧 Loading preprocessing objects...")
        try:
            if Path(preprocessing_path).exists():
                with open(preprocessing_path, 'rb') as f:
                    preprocessing_data = pickle.load(f)
                self.scaler = preprocessing_data['scaler']
                self.label_encoder = preprocessing_data['label_encoder']
                self.joint_names = preprocessing_data['joint_names']
                self.key_joints = preprocessing_data['key_joints']
                print("✅ Preprocessing objects loaded")
                print(f"🏷️ Classes: {self.label_encoder.classes_}")
            else:
                print(f"❌ Preprocessing file not found: {preprocessing_path}")
                sys.exit(1)
        except Exception as e:
            print(f"❌ Error loading preprocessing objects: {e}")
            sys.exit(1)
        
        # 시퀀스 설정 (훈련 시와 동일하게)
        self.window_size = 15  # 훈련 시 사용한 window_size
        self.joint_group = 'core'  # 훈련 시 사용한 joint_group
        self.confidence_threshold = 0.3
        
        # 실시간 처리를 위한 버퍼
        self.frame_buffer = deque(maxlen=self.window_size)
        
        # 결과 저장
        self.predictions = []
        self.prediction_history = deque(maxlen=10)  # 최근 10개 예측 결과 저장
        
        # 디스플레이 설정
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.8
        self.thickness = 2
        
        print("✅ Real-time Action Classifier initialized!")
    
    def extract_keypoints_from_frame(self, frame):
        """
        단일 프레임에서 키포인트 추출
        """
        try:
            # YOLO 포즈 예측
            results = self.yolo_model(frame, verbose=False)
            
            # 키포인트 추출
            for result in results:
                if result.keypoints is not None and len(result.keypoints.data) > 0:
                    # 첫 번째 사람의 키포인트 사용
                    keypoints = result.keypoints.data[0]
                    
                    frame_height, frame_width = frame.shape[:2]
                    keypoint_data = []
                    
                    # core 관절들만 사용 (훈련 시와 동일)
                    joints_to_use = self.key_joints[self.joint_group]
                    
                    for joint_name in joints_to_use:
                        joint_idx = self.joint_names.index(joint_name)
                        x, y, conf = keypoints[joint_idx]
                        
                        # 정규화된 좌표
                        x_norm = float(x) / frame_width if frame_width > 0 else 0
                        y_norm = float(y) / frame_height if frame_height > 0 else 0
                        confidence = float(conf)
                        
                        # 신뢰도가 낮으면 0으로 설정
                        if confidence < self.confidence_threshold:
                            x_norm = 0
                            y_norm = 0
                        
                        keypoint_data.extend([x_norm, y_norm])
                    
                    return np.array(keypoint_data), keypoints
            
            return None, None
            
        except Exception as e:
            print(f"❌ Error extracting keypoints: {e}")
            return None, None
    
    def predict_action(self, sequence):
        """
        시퀀스에서 액션 예측
        """
        try:
            # 데이터 전처리
            sequence = sequence.reshape(1, *sequence.shape)
            sequence_reshaped = sequence.reshape(-1, sequence.shape[-1])
            sequence_normalized = self.scaler.transform(sequence_reshaped)
            sequence_normalized = sequence_normalized.reshape(sequence.shape)
            
            # 예측
            prediction = self.lstm_model.predict(sequence_normalized, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # 라벨 디코딩
            predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
            
            return {
                'predicted_label': predicted_label,
                'confidence': confidence,
                'class_probabilities': prediction[0]
            }
            
        except Exception as e:
            print(f"❌ Error in prediction: {e}")
            return {
                'predicted_label': 'Error',
                'confidence': 0.0,
                'class_probabilities': [0.0, 0.0]
            }
    
    def draw_keypoints(self, frame, keypoints):
        """
        프레임에 키포인트 그리기
        """
        if keypoints is None:
            return frame
        
        frame_height, frame_width = frame.shape[:2]
        
        # COCO 포즈 연결 정보
        pose_connections = [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # 상체
            (11, 12), (5, 11), (6, 12),  # 몸통
            (11, 13), (13, 15), (12, 14), (14, 16)  # 하체
        ]
        
        # 키포인트 그리기
        for i, (x, y, conf) in enumerate(keypoints):
            if conf > self.confidence_threshold:
                x_pixel = int(x)
                y_pixel = int(y)
                cv2.circle(frame, (x_pixel, y_pixel), 4, (0, 255, 0), -1)
        
        # 연결선 그리기
        for connection in pose_connections:
            pt1_idx, pt2_idx = connection
            if (pt1_idx < len(keypoints) and pt2_idx < len(keypoints) and
                keypoints[pt1_idx][2] > self.confidence_threshold and
                keypoints[pt2_idx][2] > self.confidence_threshold):
                
                pt1 = (int(keypoints[pt1_idx][0]), int(keypoints[pt1_idx][1]))
                pt2 = (int(keypoints[pt2_idx][0]), int(keypoints[pt2_idx][1]))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        return frame
    
    def draw_prediction_results(self, frame, prediction_result, fps=0):
        """
        예측 결과를 프레임에 그리기
        """
        height, width = frame.shape[:2]
        
        # 배경 박스 그리기
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # FPS 표시
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35), 
                   self.font, self.font_scale, (255, 255, 255), self.thickness)
        
        # 모델 정보
        cv2.putText(frame, "Model Accuracy: 97.01%", (20, 65), 
                   self.font, 0.6, (0, 255, 0), 1)
        
        if prediction_result:
            # 예측 결과 표시
            label = prediction_result['predicted_label']
            confidence = prediction_result['confidence']
            
            # 라벨에 따른 색상 설정
            if label.lower() == 'walking':
                color = (0, 255, 0)  # 초록색
                emoji = "🚶"
            elif label.lower() == 'running':
                color = (0, 165, 255)  # 주황색
                emoji = "🏃"
            else:
                color = (255, 255, 255)  # 흰색
                emoji = "❓"
            
            # 신뢰도에 따른 표시 색상 조정
            if confidence > 0.8:
                confidence_color = (0, 255, 0)  # 높은 신뢰도: 초록색
            elif confidence > 0.6:
                confidence_color = (0, 255, 255)  # 중간 신뢰도: 노란색
            else:
                confidence_color = (0, 0, 255)  # 낮은 신뢰도: 빨간색
            
            cv2.putText(frame, f"Action: {label.upper()}", (20, 95), 
                       self.font, self.font_scale, color, self.thickness)
            cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 125), 
                       self.font, self.font_scale, confidence_color, self.thickness)
            
        else:
            cv2.putText(frame, "Detecting...", (20, 95), 
                       self.font, self.font_scale, (255, 255, 0), self.thickness)
        
        # 버퍼 상태 표시
        buffer_status = f"Buffer: {len(self.frame_buffer)}/{self.window_size}"
        cv2.putText(frame, buffer_status, (width - 200, 30), 
                   self.font, 0.6, (255, 255, 255), 1)
        
        return frame
    
    def process_video_file(self, video_path, output_path=None):
        """
        비디오 파일 처리
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video file: {video_path}")
            return
        
        # 비디오 정보
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Processing video: {width}x{height}, {fps}fps, {total_frames} frames")
        
        # 출력 비디오 설정
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 키포인트 추출
                keypoint_data, keypoints = self.extract_keypoints_from_frame(frame)
                
                prediction_result = None
                if keypoint_data is not None:
                    # 버퍼에 추가
                    self.frame_buffer.append(keypoint_data)
                    
                    # 버퍼가 가득 찬 경우 예측 수행
                    if len(self.frame_buffer) == self.window_size:
                        sequence = np.array(list(self.frame_buffer))
                        prediction_result = self.predict_action(sequence)
                        
                        if prediction_result:
                            self.prediction_history.append(prediction_result)
                
                # 키포인트 그리기
                frame = self.draw_keypoints(frame, keypoints)
                
                # 현재 FPS 계산
                current_fps = frame_count / (time.time() - start_time) if frame_count > 0 else 0
                
                # 예측 결과 그리기
                frame = self.draw_prediction_results(frame, prediction_result, current_fps)
                
                # 화면 출력
                cv2.imshow('Real-time Action Classification', frame)
                
                # 출력 비디오 저장
                if output_path:
                    out.write(frame)
                
                frame_count += 1
                
                # 진행률 표시
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"📊 Progress: {frame_count}/{total_frames} ({progress:.1f}%)")
                
                # ESC 키로 종료
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                    
        except KeyboardInterrupt:
            print("\n⚠️ Processing interrupted by user")
        
        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
            
            print(f"✅ Video processing completed!")
            print(f"📊 Total frames processed: {frame_count}")
    
    def process_camera_stream(self, camera_id=0):
        """
        카메라 스트림 실시간 처리
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"❌ Cannot open camera {camera_id}")
            return
        
        print(f"📷 Starting camera stream processing (Camera {camera_id})")
        print("🎯 Using 97% accuracy trained model")
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save current predictions")
        print("  - Press 'ESC' to exit")
        
        # 카메라 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        fps_counter = 0
        fps_start_time = time.time()
        current_fps = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                # 키포인트 추출
                keypoint_data, keypoints = self.extract_keypoints_from_frame(frame)
                
                prediction_result = None
                if keypoint_data is not None:
                    # 버퍼에 추가
                    self.frame_buffer.append(keypoint_data)
                    
                    # 버퍼가 가득 찬 경우 예측 수행
                    if len(self.frame_buffer) == self.window_size:
                        sequence = np.array(list(self.frame_buffer))
                        prediction_result = self.predict_action(sequence)
                        
                        if prediction_result:
                            self.prediction_history.append(prediction_result)
                            self.predictions.append({
                                'timestamp': time.time(),
                                'prediction': prediction_result
                            })
                
                # 키포인트 그리기
                frame = self.draw_keypoints(frame, keypoints)
                
                # FPS 계산
                fps_counter += 1
                if time.time() - fps_start_time >= 1.0:
                    current_fps = fps_counter / (time.time() - fps_start_time)
                    fps_counter = 0
                    fps_start_time = time.time()
                
                # 예측 결과 그리기
                frame = self.draw_prediction_results(frame, prediction_result, current_fps)
                
                # 화면 출력
                cv2.imshow('Real-time Action Classification - 97% Accuracy Model', frame)
                
                # 키 입력 처리
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.save_predictions()
                elif key == 27:  # ESC key
                    break
                    
        except KeyboardInterrupt:
            print("\n⚠️ Camera processing interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Camera stream processing stopped!")
    
    def save_predictions(self, filename=None):
        """
        예측 결과 저장
        """
        if not self.predictions:
            print("📝 No predictions to save")
            return
        
        if filename is None:
            filename = f"predictions_{int(time.time())}.json"
        
        try:
            # numpy 배열을 리스트로 변환
            save_data = []
            for pred in self.predictions:
                pred_copy = pred.copy()
                if 'class_probabilities' in pred_copy['prediction']:
                    pred_copy['prediction']['class_probabilities'] = pred_copy['prediction']['class_probabilities'].tolist()
                save_data.append(pred_copy)
            
            with open(filename, 'w') as f:
                json.dump(save_data, f, indent=2)
            
            print(f"💾 Predictions saved to {filename}")
            print(f"📊 Total predictions: {len(self.predictions)}")
            
        except Exception as e:
            print(f"❌ Error saving predictions: {e}")


def main():
    """
    메인 실행 함수
    """
    parser = argparse.ArgumentParser(description='Real-time Action Classification with Trained Model')
    parser.add_argument('--mode', choices=['camera', 'video'], default='camera',
                      help='Processing mode: camera or video')
    parser.add_argument('--input', type=str, help='Input video file path (for video mode)')
    parser.add_argument('--output', type=str, help='Output video file path (optional)')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID (for camera mode)')
    
    args = parser.parse_args()
    
    print("🎬 Real-time Walking/Running Classifier - 97% Accuracy Model")
    print("=" * 60)
    
    # 분류기 초기화
    classifier = RealTimeActionClassifier()
    
    try:
        if args.mode == 'camera':
            print(f"\n📷 Starting camera mode (Camera {args.camera})")
            classifier.process_camera_stream(args.camera)
        elif args.mode == 'video':
            if not args.input:
                print("❌ Video file path required for video mode (--input)")
                return
            print(f"\n📹 Starting video mode: {args.input}")
            classifier.process_video_file(args.input, args.output)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 직접 실행용 (인자 없이 카메라 모드로 실행)
    if len(sys.argv) == 1:
        print("🎬 Real-time Walking/Running Classifier - 97% Accuracy Model")
        print("=" * 60)
        
        # 기본 설정으로 분류기 생성
        classifier = RealTimeActionClassifier()
        
        print("\n📷 Starting camera mode...")
        print("🎯 Using 97.01% accuracy trained model")
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save predictions")
        print("  - Press 'ESC' to exit")
        
        # 카메라 모드로 실행
        classifier.process_camera_stream(0)
    else:
        main()