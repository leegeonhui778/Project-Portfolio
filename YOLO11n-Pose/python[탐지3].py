import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path
import time
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# matplotlib 한글 폰트 설정
import platform

def setup_korean_font():
    """운영체제별 한글 폰트 설정"""
    system = platform.system()
    
    if system == 'Windows':
        # Windows 한글 폰트
        fonts = ['Malgun Gothic', 'Microsoft YaHei', 'SimHei']
    elif system == 'Darwin':  # macOS
        fonts = ['AppleGothic', 'Apple SD Gothic Neo']
    else:  # Linux
        fonts = ['NanumGothic', 'DejaVu Sans']
    
    # 폰트 설정 시도
    for font in fonts:
        try:
            plt.rcParams['font.family'] = font
            plt.rcParams['axes.unicode_minus'] = False
            print(f"한글 폰트 설정: {font}")
            return True
        except:
            continue
    
    # 모든 폰트 실패시 영어 사용
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    print("한글 폰트 설정 실패 - 영어 레이블 사용")
    return False

# 폰트 설정 실행
korean_font_available = setup_korean_font()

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
        """비디오에서 관절 정보를 추출하여 CSV 파일로 저장"""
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
        """한 프레임의 관절 포인트 데이터를 처리"""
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


class PoseSequenceGenerator:
    """
    YOLO11 관절 데이터를 LSTM 학습용 시퀸스 데이터로 변환하는 클래스
    Sliding Window 방식으로 시계열 패턴 학습을 위한 데이터 생성
    """
    def __init__(self, csv_path: str, sequence_length: int = 32, 
                 overlap_ratio: float = 0.8, normalize_method: str = 'minmax'):
        """
        Args:
            csv_path: YOLO11 pose 추출 결과 CSV 파일 경로
            sequence_length: 시퀸스 길이 (프레임 수) - 32프레임 = 약 1.5초
            overlap_ratio: 슬라이딩 윈도우 겹침 비율 (0.8 = 80% 겹침)
            normalize_method: 'minmax', 'standard', 'none'
        """
        self.csv_path = csv_path
        self.sequence_length = sequence_length
        self.overlap_ratio = overlap_ratio
        self.normalize_method = normalize_method
        
        # YOLO 17개 관절 포인트 정의
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # 데이터 로드 및 전처리
        self.df = self._load_and_preprocess_data()
        self.scaler = None
        
        print(f"📊 시퀸스 생성기 초기화 완료:")
        print(f"   총 프레임: {len(self.df)}")
        print(f"   사람 수: {self.df['person_id'].nunique()}")
        print(f"   시퀸스 길이: {sequence_length} 프레임")
        print(f"   겹침 비율: {overlap_ratio * 100}%")
        print(f"   정규화 방법: {normalize_method}")
    
    def _load_and_preprocess_data(self) -> pd.DataFrame:
        """CSV 데이터 로드 및 전처리"""
        df = pd.read_csv(self.csv_path)
        
        # 프레임과 person_id로 정렬
        df = df.sort_values(['person_id', 'frame']).reset_index(drop=True)
        
        # 정규화된 좌표 컬럼만 추출 (x_norm, y_norm 사용)
        self.pose_columns = []
        for joint in self.joint_names:
            self.pose_columns.extend([f'{joint}_x_norm', f'{joint}_y_norm'])
        
        # 신뢰도 컬럼
        self.confidence_columns = [f'{joint}_confidence' for joint in self.joint_names]
        
        return df
    
    def create_sliding_window_sequences(self, person_id: Optional[int] = None, 
                                      min_confidence: float = 0.3) -> Tuple[np.ndarray, List[dict]]:
        """
        Sliding Window 방식으로 시퀸스 데이터 생성
        
        Args:
            person_id: 특정 사람의 데이터만 사용 (None이면 모든 사람)
            min_confidence: 최소 신뢰도 임계값
            
        Returns:
            sequences: (N, sequence_length, features) 형태의 시퀸스 데이터
            metadata: 각 시퀸스의 메타데이터 (프레임 범위, person_id 등)
        """
        sequences = []
        metadata = []
        
        # 특정 person_id만 처리하거나 모든 사람 처리
        if person_id is not None:
            person_ids = [person_id]
        else:
            person_ids = self.df['person_id'].unique()
        
        print(f"\n🔄 Sliding Window 시퀸스 생성 중...")
        
        for pid in person_ids:
            person_data = self.df[self.df['person_id'] == pid].copy()
            
            if len(person_data) < self.sequence_length:
                print(f"⚠️ person_id {pid}: 데이터가 부족합니다 ({len(person_data)} < {self.sequence_length})")
                continue
            
            # 관절 좌표 추출
            pose_data = person_data[self.pose_columns].values
            confidence_data = person_data[self.confidence_columns].values
            
            # 신뢰도가 낮은 관절은 0으로 설정
            for i, joint in enumerate(self.joint_names):
                conf_mask = confidence_data[:, i] < min_confidence
                pose_data[conf_mask, i*2:(i+1)*2] = 0  # x, y 좌표를 0으로
            
            # 결측값 처리
            pose_data = np.nan_to_num(pose_data, nan=0.0)
            
            # 정규화
            if self.normalize_method != 'none':
                pose_data = self._normalize_data(pose_data)
            
            # Sliding Window로 시퀸스 생성
            step_size = max(1, int(self.sequence_length * (1 - self.overlap_ratio)))
            
            print(f"   person_id {pid}: {len(person_data)} 프레임 → ", end="")
            window_count = 0
            
            for start_idx in range(0, len(pose_data) - self.sequence_length + 1, step_size):
                end_idx = start_idx + self.sequence_length
                
                # Sliding Window로 시퀸스 추출
                sequence = pose_data[start_idx:end_idx]
                sequences.append(sequence)
                window_count += 1
                
                # 메타데이터 저장
                meta = {
                    'person_id': pid,
                    'start_frame': person_data.iloc[start_idx]['frame'],
                    'end_frame': person_data.iloc[end_idx-1]['frame'],
                    'start_timestamp': person_data.iloc[start_idx]['timestamp'],
                    'end_timestamp': person_data.iloc[end_idx-1]['timestamp'],
                    'window_index': window_count - 1
                }
                metadata.append(meta)
            
            print(f"{window_count} 윈도우 생성")
        
        sequences = np.array(sequences)
        print(f"\n✅ Sliding Window 시퀸스 생성 완료:")
        print(f"   생성된 시퀸스 수: {len(sequences)}")
        print(f"   시퀸스 모양: {sequences.shape}")
        print(f"   특성 수: {len(self.pose_columns)} (17관절 × 2좌표)")
        print(f"   스텝 크기: {max(1, int(self.sequence_length * (1 - self.overlap_ratio)))} 프레임")
        
        return sequences, metadata
    
    def create_prediction_pairs(self, sequences: np.ndarray, 
                              prediction_steps: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        다음 프레임 예측을 위한 X, y 쌍 생성
        
        Args:
            sequences: 시퀸스 데이터
            prediction_steps: 몇 프레임 후를 예측할지
            
        Returns:
            X: 입력 시퀸스 (N, sequence_length-prediction_steps, features)
            y: 타겟 시퀸스 (N, prediction_steps, features)
        """
        if prediction_steps >= self.sequence_length:
            raise ValueError("prediction_steps는 sequence_length보다 작아야 합니다")
        
        X = sequences[:, :-prediction_steps, :]  # 앞부분을 입력으로
        y = sequences[:, -prediction_steps:, :]   # 뒷부분을 타겟으로
        
        print(f"\n🎯 예측 데이터 쌍 생성:")
        print(f"   입력 X 모양: {X.shape}")
        print(f"   타겟 y 모양: {y.shape}")
        print(f"   예측 스텝: {prediction_steps}")
        
        return X, y
    
    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """데이터 정규화"""
        if self.scaler is None:
            if self.normalize_method == 'minmax':
                self.scaler = MinMaxScaler()
            elif self.normalize_method == 'standard':
                self.scaler = StandardScaler()
            
            # 0이 아닌 값들만 사용해서 스케일러 학습
            non_zero_mask = data != 0
            if non_zero_mask.any():
                valid_data = data[non_zero_mask].reshape(-1, 1)
                self.scaler.fit(valid_data)
        
        # 전체 데이터 정규화 (0은 그대로 유지)
        normalized_data = data.copy()
        non_zero_mask = data != 0
        if non_zero_mask.any():
            normalized_data[non_zero_mask] = self.scaler.transform(
                data[non_zero_mask].reshape(-1, 1)
            ).flatten()
        
        return normalized_data
    
    def analyze_movement_patterns(self, sequences: np.ndarray, metadata: List[dict]):
        """움직임 패턴 분석"""
        print(f"\n📈 움직임 패턴 분석:")
        
        # 전체 움직임 강도 계산
        movement_intensities = []
        for seq in sequences:
            # 프레임 간 변화량 계산
            movement = np.sqrt(np.sum(np.diff(seq, axis=0)**2, axis=1))
            avg_movement = np.mean(movement)
            movement_intensities.append(avg_movement)
        
        movement_intensities = np.array(movement_intensities)
        
        print(f"   평균 움직임 강도: {np.mean(movement_intensities):.4f}")
        print(f"   최대 움직임 강도: {np.max(movement_intensities):.4f}")
        print(f"   최소 움직임 강도: {np.min(movement_intensities):.4f}")
        print(f"   움직임 강도 표준편차: {np.std(movement_intensities):.4f}")
        
        # 관절별 활동성 분석
        joint_activities = {}
        for i, joint in enumerate(self.joint_names):
            x_col = i * 2
            y_col = i * 2 + 1
            
            joint_movements = []
            for seq in sequences:
                x_movement = np.var(seq[:, x_col])
                y_movement = np.var(seq[:, y_col])
                total_movement = x_movement + y_movement
                joint_movements.append(total_movement)
            
            joint_activities[joint] = np.mean(joint_movements)
        
        print(f"\n🦴 관절별 활동성 (분산 기준):")
        sorted_joints = sorted(joint_activities.items(), key=lambda x: x[1], reverse=True)
        for joint, activity in sorted_joints:
            print(f"   {joint:15}: {activity:.6f}")
        
        return movement_intensities, joint_activities
    
    def visualize_sequence(self, sequences: np.ndarray, sequence_idx: int = 0, 
                          joint_names: Optional[List[str]] = None):
        """시퀸스 데이터 시각화 - 레이아웃 최적화"""
        if joint_names is None:
            joint_names = ['nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
        
        sequence = sequences[sequence_idx]
        
        # matplotlib 설정 강제 변경
        import matplotlib
        matplotlib.rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
            'axes.unicode_minus': False,
            'font.size': 10
        })
        
        # 관절명 완전 영어화
        joint_display_names = {
            'nose': 'Nose',
            'left_shoulder': 'Left Shoulder',
            'right_shoulder': 'Right Shoulder', 
            'left_hip': 'Left Hip',
            'right_hip': 'Right Hip'
        }
        
        # 새로운 figure 생성 - 높이 조정
        fig = plt.figure(figsize=(15, 11))
        fig.suptitle('Pose Sequence Analysis', fontsize=14, fontweight='bold', y=0.95)
        
        plot_idx = 1
        for joint_name in joint_names[:5]:  # 처음 5개만
            if joint_name in self.joint_names:
                joint_idx = self.joint_names.index(joint_name)
                x_data = sequence[:, joint_idx * 2]
                y_data = sequence[:, joint_idx * 2 + 1]
                
                plt.subplot(2, 3, plot_idx)
                plt.plot(x_data, 'b-o', label='X coordinate', markersize=2, linewidth=1.5)
                plt.plot(y_data, 'r-s', label='Y coordinate', markersize=2, linewidth=1.5)
                
                # 완전 영어 제목
                title = joint_display_names.get(joint_name, joint_name.replace('_', ' ').title())
                plt.title(title, fontsize=11, pad=8)
                # X축 레이블 제거 (상단 플롯에서)
                if plot_idx <= 3:
                    plt.tick_params(labelbottom=False)
                else:
                    plt.xlabel('Frame', fontsize=9)
                plt.ylabel('Position', fontsize=9)
                plt.legend(loc='best', fontsize=7)
                plt.grid(True, alpha=0.3)
                plt.tick_params(labelsize=8)
                
                plot_idx += 1
        
        # 움직임 강도 그래프
        plt.subplot(2, 3, 6)
        movement = np.sqrt(np.sum(np.diff(sequence, axis=0)**2, axis=1))
        plt.plot(movement, 'g-', linewidth=2)
        plt.title('Movement Intensity', fontsize=11, pad=8)
        plt.xlabel('Frame', fontsize=9)
        plt.ylabel('Intensity', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tick_params(labelsize=8)
        
        # 레이아웃 조정 - 더 많은 공간 확보
        plt.tight_layout(rect=[0, 0.03, 1, 0.93])
        plt.subplots_adjust(hspace=0.35, wspace=0.3)
        plt.show()
        
        # 텍스트 기반 분석 결과
        print("\n" + "="*60)
        print(f"SEQUENCE ANALYSIS - Index: {sequence_idx}")
        print("="*60)
        print(f"Total Frames: {len(sequence)}")
        print(f"Features per Frame: {sequence.shape[1]}")
        print(f"Average Movement: {np.mean(movement):.4f}")
        print(f"Peak Movement: {np.max(movement):.4f}")
        print(f"Movement Std Dev: {np.std(movement):.4f}")
        
        # 각 관절의 활동성
        print("\nJOINT ACTIVITY ANALYSIS:")
        for i, joint_name in enumerate(joint_names[:5]):
            if joint_name in self.joint_names:
                joint_idx = self.joint_names.index(joint_name)
                x_var = np.var(sequence[:, joint_idx * 2])
                y_var = np.var(sequence[:, joint_idx * 2 + 1])
                total_var = x_var + y_var
                display_name = joint_display_names.get(joint_name, joint_name)
                print(f"  {display_name:15}: {total_var:.6f}")
        print("="*60)


class PoseSequenceDataset(Dataset):
    """PyTorch Dataset for LSTM training"""
    
    def __init__(self, sequences: np.ndarray, targets: Optional[np.ndarray] = None):
        """
        Args:
            sequences: 시퀸스 데이터 (N, seq_len, features)
            targets: 타겟 데이터 (N, pred_steps, features) - None이면 unsupervised
        """
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets) if targets is not None else None
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        if self.targets is not None:
            return self.sequences[idx], self.targets[idx]
        else:
            return self.sequences[idx]


def main():
    """통합 실행 함수"""
    print("=" * 60)
    print("🤖 YOLO11 Pose + Sequence Generator")
    print("=" * 60)
    
    # 1. YOLO11 관절 추출
    extractor = YOLO11PoseExtractor('yolo11n-pose.pt')
    
    video_path = r'C:\Users\user\Git\ImageToStl.com_Walking.fbx.mp4'
    
    # 관절 정보 추출
    df = extractor.extract_pose_from_video(
        video_path=video_path,
        output_csv_path='pose_keypoints.csv',
        confidence_threshold=0.3
    )
    
    if df is not None:
        # 2. 시퀸스 데이터 생성
        generator = PoseSequenceGenerator(
            csv_path='pose_keypoints.csv',
            sequence_length=32,      # 32프레임 시퀸스
            overlap_ratio=0.8,       # 80% 겹침 (Sliding Window)
            normalize_method='minmax' # MinMax 정규화
        )
        
        # Sliding Window 시퀸스 생성
        sequences, metadata = generator.create_sliding_window_sequences()
        
        # 움직임 패턴 분석
        movement_data, joint_activities = generator.analyze_movement_patterns(sequences, metadata)
        
        # 예측용 데이터 쌍 생성
        X, y = generator.create_prediction_pairs(sequences, prediction_steps=1)
        
        # PyTorch Dataset 생성
        dataset = PoseSequenceDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        print(f"\n🎯 LSTM 학습 준비 완료:")
        print(f"   Dataset 크기: {len(dataset)}")
        print(f"   Batch 크기: 32")
        print(f"   입력 특성: {X.shape[-1]}")
        
        # 시각화 (선택사항)
        visualize = input("\n📊 시퀸스 시각화를 보시겠습니까? (y/n): ")
        if visualize.lower() == 'y':
            generator.visualize_sequence(sequences, sequence_idx=0)
        
        return sequences, X, y, dataset, dataloader
    
    return None


if __name__ == "__main__":
    main()