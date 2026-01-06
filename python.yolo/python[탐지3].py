import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path
import time

class YOLO11PoseExtractor:
    def __init__(self, model_path='yolo11n-pose.pt'):
        """
        YOLO11n-Pose 모델을 사용한 관절 정보 추출기 초기화
        
        Args:
            model_path (str): YOLO11n-pose 모델 파일 경로
        """
        print("YOLO11n-Pose 모델 로딩 중...")
        self.model = YOLO(model_path)
        print("모델 로딩 완료!")
        
        # COCO 17 관절 포인트 정의
        self.joint_names = [
            'nose',           # 0 - 코
            'left_eye',       # 1 - 왼쪽 눈
            'right_eye',      # 2 - 오른쪽 눈
            'left_ear',       # 3 - 왼쪽 귀
            'right_ear',      # 4 - 오른쪽 귀
            'left_shoulder',  # 5 - 왼쪽 어깨
            'right_shoulder', # 6 - 오른쪽 어깨
            'left_elbow',     # 7 - 왼쪽 팔꿈치
            'right_elbow',    # 8 - 오른쪽 팔꿈치
            'left_wrist',     # 9 - 왼쪽 손목
            'right_wrist',    # 10 - 오른쪽 손목
            'left_hip',       # 11 - 왼쪽 엉덩이
            'right_hip',      # 12 - 오른쪽 엉덩이
            'left_knee',      # 13 - 왼쪽 무릎
            'right_knee',     # 14 - 오른쪽 무릎
            'left_ankle',     # 15 - 왼쪽 발목
            'right_ankle'     # 16 - 오른쪽 발목
        ]
    
    def extract_pose_from_video(self, video_path, output_csv_path=None, confidence_threshold=0.3):
        """
        비디오에서 관절 정보를 추출하여 CSV 파일로 저장
        
        Args:
            video_path (str): 입력 비디오 파일 경로
            output_csv_path (str): 출력 CSV 파일 경로 (None이면 자동 생성)
            confidence_threshold (float): 관절 포인트 신뢰도 임계값
        """
        # 비디오 파일 존재 확인
        if not os.path.exists(video_path):
            print(f"❌ 오류: '{video_path}' 파일이 존재하지 않습니다.")
            return None
        
        # 출력 CSV 파일명 자동 생성
        if output_csv_path is None:
            video_name = Path(video_path).stem
            output_csv_path = f"{video_name}_pose_data.csv"
        
        # 비디오 열기
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 오류: '{video_path}' 파일을 열 수 없습니다.")
            return None
        
        # 비디오 정보 가져오기
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"\n📹 비디오 정보:")
        print(f"   해상도: {frame_width} x {frame_height}")
        print(f"   프레임레이트: {fps:.2f} FPS")
        print(f"   총 프레임: {total_frames}")
        print(f"   재생시간: {duration:.2f}초")
        print(f"   신뢰도 임계값: {confidence_threshold}")
        
        # 관절 데이터 저장을 위한 리스트
        pose_data_list = []
        
        frame_idx = 0
        start_time = time.time()
        
        print(f"\n🔍 관절 정보 추출 시작...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO11n-Pose로 관절 포인트 예측
            results = self.model(frame, verbose=False)
            
            # 각 프레임의 관절 데이터 처리
            frame_pose_data = self._process_frame_pose(
                results, frame_idx, frame_width, frame_height, fps, confidence_threshold
            )
            
            if frame_pose_data:
                pose_data_list.extend(frame_pose_data)
            
            frame_idx += 1
            
            # 진행상황 출력 (30프레임마다)
            if frame_idx % 30 == 0 or frame_idx == total_frames:
                progress = (frame_idx / total_frames) * 100
                elapsed_time = time.time() - start_time
                estimated_total = elapsed_time * total_frames / frame_idx if frame_idx > 0 else 0
                remaining_time = estimated_total - elapsed_time
                
                print(f"   진행률: {progress:.1f}% ({frame_idx}/{total_frames}) "
                      f"| 남은시간: {remaining_time:.1f}초")
        
        cap.release()
        
        # DataFrame으로 변환 및 CSV 저장
        if pose_data_list:
            df = pd.DataFrame(pose_data_list)
            df.to_csv(output_csv_path, index=False)
            
            processing_time = time.time() - start_time
            
            print(f"\n✅ 관절 정보 추출 완료!")
            print(f"   처리시간: {processing_time:.2f}초")
            print(f"   CSV 파일: '{output_csv_path}'")
            print(f"   추출된 데이터: {len(df)}개 레코드")
            
            # 데이터 요약 정보 출력
            self._print_data_summary(df)
            return df
        else:
            print("❌ 관절 포인트가 검출되지 않았습니다.")
            return None
    
    def _process_frame_pose(self, results, frame_idx, frame_width, frame_height, fps, confidence_threshold):
        """
        한 프레임의 관절 포인트 데이터를 처리
        """
        frame_data = []
        
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                # 각 검출된 사람별로 관절 포인트 처리
                for person_idx, keypoints in enumerate(result.keypoints.data):
                    person_data = {
                        'frame': frame_idx,
                        'person_id': person_idx,
                        'timestamp': frame_idx / fps,
                        'frame_width': frame_width,
                        'frame_height': frame_height
                    }
                    
                    # 17개 관절 포인트 처리
                    for joint_idx, (x, y, conf) in enumerate(keypoints):
                        joint_name = self.joint_names[joint_idx]
                        
                        # 픽셀 좌표
                        x_pixel = float(x)
                        y_pixel = float(y)
                        confidence = float(conf)
                        
                        # 정규화된 좌표 (0-1 범위)
                        x_norm = x_pixel / frame_width if frame_width > 0 else 0
                        y_norm = y_pixel / frame_height if frame_height > 0 else 0
                        
                        # 신뢰도가 임계값 미만이면 좌표를 0으로 설정
                        if confidence < confidence_threshold:
                            x_pixel = 0
                            y_pixel = 0
                            x_norm = 0
                            y_norm = 0
                            confidence = 0
                        
                        # CSV 컬럼에 추가
                        person_data[f'{joint_name}_x_pixel'] = x_pixel
                        person_data[f'{joint_name}_y_pixel'] = y_pixel
                        person_data[f'{joint_name}_x_norm'] = x_norm
                        person_data[f'{joint_name}_y_norm'] = y_norm
                        person_data[f'{joint_name}_confidence'] = confidence
                    
                    frame_data.append(person_data)
        
        return frame_data
    
    def _print_data_summary(self, df):
        """데이터 요약 정보 출력"""
        print(f"\n📊 데이터 요약:")
        print(f"   총 프레임 수: {df['frame'].nunique():,}")
        print(f"   평균 검출된 사람 수: {df.groupby('frame')['person_id'].nunique().mean():.2f}")
        print(f"   총 재생시간: {df['timestamp'].max():.2f}초")
        
        # 각 관절별 검출률 계산
        print(f"\n🦴 관절별 검출률:")
        detection_rates = {}
        for joint_name in self.joint_names:
            conf_col = f'{joint_name}_confidence'
            if conf_col in df.columns:
                detection_rate = (df[conf_col] > 0).mean() * 100
                detection_rates[joint_name] = detection_rate
                print(f"   {joint_name:15}: {detection_rate:5.1f}%")
        
        # 전체 평균 검출률
        avg_detection = np.mean(list(detection_rates.values()))
        print(f"\n   평균 검출률: {avg_detection:.1f}%")
        
        # 샘플 데이터 출력
        print(f"\n📋 샘플 데이터 (첫 3행):")
        sample_cols = ['frame', 'person_id', 'timestamp', 'nose_x_norm', 'nose_y_norm', 'nose_confidence']
        available_cols = [col for col in sample_cols if col in df.columns]
        if available_cols:
            print(df[available_cols].head(3).to_string(index=False))
    
    def visualize_pose(self, video_path, output_video_path=None, show_live=True, save_frames=False):
        """
        관절 포인트를 시각화하여 비디오로 저장 (선택사항)
        
        Args:
            video_path (str): 입력 비디오 파일 경로
            output_video_path (str): 출력 비디오 파일 경로
            show_live (bool): 실시간 화면 표시 여부
            save_frames (bool): 개별 프레임 이미지 저장 여부
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 오류: '{video_path}' 파일을 열 수 없습니다.")
            return
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # 비디오 저장 설정
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
            print(f"🎬 시각화 비디오 저장: {output_video_path}")
        
        # 프레임 저장 폴더 생성
        if save_frames:
            frames_dir = "pose_frames"
            os.makedirs(frames_dir, exist_ok=True)
            print(f"📁 프레임 이미지 저장: {frames_dir}/")
        
        frame_idx = 0
        print(f"\n🎥 관절 포인트 시각화 시작...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO로 포즈 예측 및 시각화
            results = self.model(frame, verbose=False)
            annotated_frame = results[0].plot()
            
            # 실시간 화면 표시
            if show_live:
                cv2.imshow('YOLO11n-Pose 관절 포인트', annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("사용자가 종료했습니다.")
                    break
                elif key == ord('s') and save_frames:
                    # 's' 키로 현재 프레임 저장
                    frame_path = f"pose_frames/frame_{frame_idx:04d}.jpg"
                    cv2.imwrite(frame_path, annotated_frame)
                    print(f"프레임 저장: {frame_path}")
            
            # 비디오 파일로 저장
            if output_video_path:
                out.write(annotated_frame)
            
            # 개별 프레임 저장
            if save_frames and frame_idx % 30 == 0:  # 30프레임마다 저장
                frame_path = f"pose_frames/frame_{frame_idx:04d}.jpg"
                cv2.imwrite(frame_path, annotated_frame)
            
            frame_idx += 1
        
        cap.release()
        if output_video_path:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"✅ 시각화 완료! (총 {frame_idx} 프레임 처리)")


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("🤖 YOLO11n-Pose 관절정보 추출기")
    print("=" * 60)
    
    # YOLO 관절 추출기 초기화
    extractor = YOLO11PoseExtractor('yolo11n-pose.pt')
    
    # 비디오 파일 경로 설정 (여기를 수정하세요)
    video_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
    
    # 파일 존재 확인
    if not os.path.exists(video_path):
        print(f"❌ 오류: '{video_path}' 파일이 존재하지 않습니다.")
        print("📝 비디오 파일 경로를 확인해주세요.")
        
        # 현재 디렉토리의 mp4 파일들 찾기
        current_dir = os.getcwd()
        mp4_files = [f for f in os.listdir(current_dir) if f.lower().endswith('.mp4')]
        if mp4_files:
            print(f"\n현재 디렉토리의 MP4 파일들:")
            for i, file in enumerate(mp4_files, 1):
                print(f"   {i}. {file}")
        return
    
    print(f"📁 입력 비디오: {os.path.basename(video_path)}")
    
    # 1. 관절 정보 추출 및 CSV 저장
    df = extractor.extract_pose_from_video(
        video_path=video_path,
        output_csv_path='pose_keypoints.csv',
        confidence_threshold=0.3  # 신뢰도 임계값 (0.0 ~ 1.0)
    )
    
    if df is not None:
        print(f"\n✅ 관절 정보 추출 성공!")
        
        # 2. 시각화 옵션
        while True:
            print(f"\n" + "=" * 40)
            print("🎬 시각화 옵션을 선택하세요:")
            print("   1. 실시간 관절 포인트 보기")
            print("   2. 시각화 비디오 파일 생성")
            print("   3. 종료")
            
            choice = input("선택 (1-3): ").strip()
            
            if choice == '1':
                print("실시간 시각화 시작... (q키로 종료)")
                extractor.visualize_pose(
                    video_path=video_path,
                    show_live=True,
                    save_frames=False
                )
                
            elif choice == '2':
                output_video = input("출력 비디오 파일명 (예: pose_result.mp4): ").strip()
                if not output_video:
                    output_video = 'pose_visualization.mp4'
                
                print(f"시각화 비디오 생성 중...")
                extractor.visualize_pose(
                    video_path=video_path,
                    output_video_path=output_video,
                    show_live=False,
                    save_frames=False
                )
                
            elif choice == '3':
                break
            else:
                print("❌ 잘못된 선택입니다.")
    
    print(f"\n🎉 모든 작업이 완료되었습니다!")


if __name__ == "__main__":
    main()