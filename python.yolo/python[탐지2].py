import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path

class YOLOPoseExtractor:
    def __init__(self, model_path='yolo11n-pose.pt'):
        """
        YOLO11n-Pose 모델을 사용한 키포인트 추출기 초기화
        
        Args:
            model_path (str): YOLO11n-pose 모델 파일 경로
        """
        self.model = YOLO(model_path)
        
        # COCO 17 keypoints 정의
        self.keypoint_names = [
            'nose',           # 0
            'left_eye',       # 1
            'right_eye',      # 2
            'left_ear',       # 3
            'right_ear',      # 4
            'left_shoulder',  # 5
            'right_shoulder', # 6
            'left_elbow',     # 7
            'right_elbow',    # 8
            'left_wrist',     # 9
            'right_wrist',    # 10
            'left_hip',       # 11
            'right_hip',      # 12
            'left_knee',      # 13
            'right_knee',     # 14
            'left_ankle',     # 15
            'right_ankle'     # 16
        ]
    
    def extract_keypoints_from_video(self, video_path, output_csv_path=None, confidence_threshold=0.5):
        """
        비디오에서 키포인트를 추출하여 CSV 파일로 저장
        
        Args:
            video_path (str): 입력 비디오 파일 경로
            output_csv_path (str): 출력 CSV 파일 경로 (None이면 자동 생성)
            confidence_threshold (float): 키포인트 신뢰도 임계값
        """
        # 출력 CSV 파일명 자동 생성
        if output_csv_path is None:
            video_name = Path(video_path).stem
            output_csv_path = f"{video_name}_keypoints.csv"
        
        # 비디오 열기
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"오류: '{video_path}' 파일을 열 수 없습니다.")
            return None
        
        # 비디오 정보 가져오기
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"비디오 정보: {frame_width}x{frame_height}, {fps:.2f}fps, {total_frames}프레임")
        
        # 결과 저장을 위한 리스트
        all_keypoints_data = []
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO 모델로 포즈 예측
            results = self.model(frame, verbose=False)
            
            # 각 프레임의 키포인트 데이터 처리
            frame_data = self._process_frame_keypoints(
                results, frame_idx, frame_width, frame_height, confidence_threshold
            )
            
            if frame_data:
                all_keypoints_data.extend(frame_data)
            
            frame_idx += 1
            if frame_idx % 30 == 0:  # 30프레임마다 진행상황 출력
                print(f"처리 중... {frame_idx}/{total_frames} 프레임")
        
        cap.release()
        
        # DataFrame으로 변환 및 CSV 저장
        if all_keypoints_data:
            df = pd.DataFrame(all_keypoints_data)
            df.to_csv(output_csv_path, index=False)
            print(f"\n키포인트 데이터가 '{output_csv_path}'에 저장되었습니다.")
            print(f"총 {len(df)} 개의 키포인트 레코드가 추출되었습니다.")
            
            # 데이터 요약 정보 출력
            self._print_summary(df)
            return df
        else:
            print("키포인트가 검출되지 않았습니다.")
            return None
    
    def _process_frame_keypoints(self, results, frame_idx, frame_width, frame_height, confidence_threshold):
        """
        한 프레임의 키포인트 데이터를 처리
        """
        frame_data = []
        
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                # 각 검출된 사람별로 키포인트 처리
                for person_idx, keypoints in enumerate(result.keypoints.data):
                    person_data = {
                        'frame': frame_idx,
                        'person_id': person_idx,
                        'timestamp': frame_idx / 30.0  # 30fps 가정
                    }
                    
                    # 17개 키포인트 처리
                    for kp_idx, (x, y, conf) in enumerate(keypoints):
                        keypoint_name = self.keypoint_names[kp_idx]
                        
                        # 좌표 정규화 (0-1 범위)
                        x_norm = float(x) / frame_width if frame_width > 0 else 0
                        y_norm = float(y) / frame_height if frame_height > 0 else 0
                        confidence = float(conf)
                        
                        # 신뢰도가 임계값 미만이면 좌표를 0으로 설정
                        if confidence < confidence_threshold:
                            x_norm = 0
                            y_norm = 0
                            confidence = 0
                        
                        # CSV 컬럼에 추가
                        person_data[f'{keypoint_name}_x'] = x_norm
                        person_data[f'{keypoint_name}_y'] = y_norm
                        person_data[f'{keypoint_name}_conf'] = confidence
                    
                    frame_data.append(person_data)
        
        return frame_data
    
    def _print_summary(self, df):
        """데이터 요약 정보 출력"""
        print("\n=== 데이터 요약 ===")
        print(f"총 프레임 수: {df['frame'].nunique()}")
        print(f"평균 검출된 사람 수: {df.groupby('frame')['person_id'].nunique().mean():.2f}")
        
        # 각 키포인트별 검출률 계산
        print("\n키포인트별 검출률:")
        for kp_name in self.keypoint_names:
            conf_col = f'{kp_name}_conf'
            if conf_col in df.columns:
                detection_rate = (df[conf_col] > 0).mean() * 100
                print(f"  {kp_name}: {detection_rate:.1f}%")
    
    def visualize_keypoints(self, video_path, output_video_path=None, show_live=True):
        """
        키포인트를 시각화하여 비디오로 저장 (선택사항)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"오류: '{video_path}' 파일을 열 수 없습니다.")
            return
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # 비디오 저장 설정
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO로 포즈 예측 및 시각화
            results = self.model(frame, verbose=False)
            annotated_frame = results[0].plot()
            
            if show_live:
                cv2.imshow('YOLO11n-Pose Keypoints', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            if output_video_path:
                out.write(annotated_frame)
        
        cap.release()
        if output_video_path:
            out.release()
        cv2.destroyAllWindows()


def main():
    """메인 실행 함수"""
    # YOLO 포즈 추출기 초기화
    extractor = YOLOPoseExtractor('yolo11n-pose.pt')
    
    # 비디오 파일 경로 설정
    video_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
    
    # 파일 존재 확인
    if not os.path.exists(video_path):
        print(f"오류: '{video_path}' 파일이 존재하지 않습니다.")
        print("비디오 파일 경로를 확인해주세요.")
        return
    
    print("=== YOLO11n-Pose 키포인트 추출 시작 ===")
    
    # 키포인트 추출 및 CSV 저장
    df = extractor.extract_keypoints_from_video(
        video_path=video_path,
        output_csv_path='3206888-uhd_3840_2160_30fps.csv',
        confidence_threshold=0.3  # 신뢰도 임계값
    )
    
    if df is not None:
        print("\n첫 5행 데이터 미리보기:")
        print(df.head())
        
        # 선택사항: 키포인트 시각화 비디오 생성
        visualize = input("\n키포인트 시각화 비디오를 생성하시겠습니까? (y/n): ")
        if visualize.lower() == 'y':
            print("키포인트 시각화 중...")
            extractor.visualize_keypoints(
                video_path=video_path,
                output_video_path='3206888-uhd_3840_2160_30fps_visualization.mp4',
                show_live=False  # 실시간 보기 비활성화
            )
            print("시각화 비디오가 '3206888-uhd_3840_2160_30fps_visualization.mp4'에 저장되었습니다.")


if __name__ == "__main__":
    main()