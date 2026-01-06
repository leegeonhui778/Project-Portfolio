"""
Minimal Video Action Classifier - No TensorFlow Required
Only uses basic Python libraries that are easy to install
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

class SimpleVideoClassifier:
    def __init__(self, sequence_length=30, overlap_ratio=0.5):
        """
        간단한 비디오 행동 분류기
        
        Args:
            sequence_length (int): 시퀸스 길이
            overlap_ratio (float): 겹침 비율
        """
        self.sequence_length = sequence_length
        self.overlap_ratio = overlap_ratio
        self.step_size = int(sequence_length * (1 - overlap_ratio))
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        print(f"🎬 Simple Video Classifier Initialized")
        print(f"   Sequence Length: {sequence_length}")
        print(f"   Step Size: {self.step_size}")
        print(f"   Model: Random Forest")
    
    def create_sample_data(self, action_label='walking', num_frames=500):
        """
        샘플 데이터 생성 (실제 CSV가 없을 때 사용)
        """
        print(f"🎭 Creating sample data for '{action_label}'")
        
        # 주요 관절 포인트들
        joints = ['nose', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                  'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
        
        # 프레임 데이터 생성
        data = {
            'frame': range(num_frames),
            'timestamp': np.linspace(0, 30, num_frames)
        }
        
        # 행동별 패턴 생성
        for joint in joints:
            if action_label == 'walking':
                # 걷기: 주기적 움직임
                x_pattern = 0.5 + 0.1 * np.sin(2 * np.pi * np.arange(num_frames) / 30)
                y_pattern = 0.5 + 0.05 * np.cos(2 * np.pi * np.arange(num_frames) / 30)
            elif action_label == 'running':
                # 달리기: 더 빠른 움직임
                x_pattern = 0.5 + 0.15 * np.sin(4 * np.pi * np.arange(num_frames) / 30)
                y_pattern = 0.5 + 0.1 * np.cos(4 * np.pi * np.arange(num_frames) / 30)
            elif action_label == 'standing':
                # 서있기: 거의 정적
                x_pattern = 0.5 + np.random.normal(0, 0.02, num_frames)
                y_pattern = 0.5 + np.random.normal(0, 0.02, num_frames)
            else:
                # 기본 패턴
                x_pattern = 0.5 + np.random.normal(0, 0.1, num_frames)
                y_pattern = 0.5 + np.random.normal(0, 0.1, num_frames)
            
            # 노이즈 추가
            data[f'{joint}_x'] = x_pattern + np.random.normal(0, 0.01, num_frames)
            data[f'{joint}_y'] = y_pattern + np.random.normal(0, 0.01, num_frames)
        
        df = pd.DataFrame(data)
        df['action'] = action_label
        
        print(f"   Generated {len(df)} frames for {action_label}")
        return df
    
    def load_or_create_data(self, csv_path=None, action_label='walking'):
        """
        CSV 파일 로드 또는 샘플 데이터 생성
        """
        if csv_path and os.path.exists(csv_path):
            print(f"📂 Loading {csv_path}")
            df = pd.read_csv(csv_path)
            df['action'] = action_label
            return df
        else:
            print(f"⚠️ CSV not found, creating sample data")
            return self.create_sample_data(action_label)
    
    def extract_features(self, df):
        """
        특성 추출 (x, y 좌표만 사용)
        """
        print(f"🔧 Extracting features...")
        
        # x, y 좌표 컬럼만 선택
        feature_columns = [col for col in df.columns if ('_x' in col or '_y' in col)]
        
        print(f"   Using {len(feature_columns)} features")
        print(f"   Features: {feature_columns[:5]}..." if len(feature_columns) > 5 else f"   Features: {feature_columns}")
        
        # 특성 데이터 추출 및 결측값 처리
        feature_data = df[feature_columns].fillna(0).values
        
        return feature_data, feature_columns
    
    def create_sequences(self, feature_data, labels):
        """
        시퀸스 데이터 생성
        """
        print(f"🔄 Creating sequences...")
        print(f"   Input shape: {feature_data.shape}")
        
        X_sequences = []
        y_sequences = []
        
        # 슬라이딩 윈도우로 시퀸스 생성
        for i in range(0, len(feature_data) - self.sequence_length + 1, self.step_size):
            sequence = feature_data[i:i + self.sequence_length]
            sequence_labels = labels[i:i + self.sequence_length]
            
            # 시퀸스의 라벨은 다수결로 결정
            final_label = np.bincount(sequence_labels.astype(int)).argmax()
            
            # 시퀸스를 평탄화 (Random Forest는 2D 입력만 받음)
            flattened_sequence = sequence.flatten()
            
            X_sequences.append(flattened_sequence)
            y_sequences.append(final_label)
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        
        print(f"   Created {len(X_sequences)} sequences")
        print(f"   Sequence shape: {X_sequences.shape}")
        
        return X_sequences, y_sequences
    
    def train_model(self, X_train, y_train):
        """
        모델 학습
        """
        print(f"🎯 Training Random Forest model...")
        print(f"   Training samples: {len(X_train)}")
        
        # 데이터 정규화
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # 모델 학습
        self.model.fit(X_train_scaled, y_train)
        
        # 학습 정확도 계산
        train_accuracy = self.model.score(X_train_scaled, y_train)
        print(f"   Training accuracy: {train_accuracy:.4f}")
        
        return train_accuracy
    
    def evaluate_model(self, X_test, y_test, class_names):
        """
        모델 평가
        """
        print(f"📊 Evaluating model...")
        
        # 테스트 데이터 정규화
        X_test_scaled = self.scaler.transform(X_test)
        
        # 예측
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)
        
        # 정확도 계산
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # 분류 리포트 출력
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # 혼동 행렬 시각화
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        # 라벨 추가
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names)
        plt.yticks(tick_marks, class_names)
        
        # 수치 표시
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
        
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': cm
        }
    
    def get_feature_importance(self, feature_columns):
        """
        특성 중요도 출력
        """
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            
            # --- Start of Modified Section ---
            # 표시할 특성의 개수를 10개 또는 실제 특성 개수 중 작은 값으로 동적 조정
            num_features = len(importance)
            top_n = min(10, num_features)
            
            # 상위 top_n개 특성만 표시
            top_indices = np.argsort(importance)[-top_n:]
            # ⚠️ 여기서 feature_columns의 인덱싱이 아닌, flatten된 전체 특성 인덱스를 다뤄야 함
            
            # 전체 feature_columns 이름 생성 (예: frame0_nose_x, frame0_nose_y, ...)
            all_feature_names = [f'frame{t}_{col}' 
                                 for t in range(self.sequence_length) 
                                 for col in feature_columns]

            # ⚠️ feature_columns의 길이가 아니라 all_feature_names의 길이와 비교해야 함
            if len(all_feature_names) < num_features:
                 print("Warning: Number of feature names does not match number of features in model.")
                 return

            top_features = [all_feature_names[i] for i in top_indices]
            top_importance = importance[top_indices]
            
            print(f"\n🎯 Top {top_n} Most Important Features:")
            for feature, imp in zip(top_features, top_importance):
                print(f"   {feature}: {imp:.4f}")
            
            # 특성 중요도 시각화
            plt.figure(figsize=(10, 6))
            plt.barh(range(len(top_features)), top_importance)
            plt.yticks(range(len(top_features)), top_features)
            plt.xlabel('Feature Importance')
            plt.title(f'Top {top_n} Feature Importance')
            plt.tight_layout()
            plt.show()
            # --- End of Modified Section ---

def main():
    """
    메인 실행 함수
    """
    print("🎬 Simple Video Action Classifier")
    print("=" * 50)
    
    # 분류기 초기화
    classifier = SimpleVideoClassifier(sequence_length=20, overlap_ratio=0.3)
    
    # 데이터 로드/생성
    print(f"\n📂 Loading data...")
    
    # 여러 행동 클래스의 데이터 생성
    actions = ['walking', 'running', 'standing']
    all_data = []
    
    for action in actions:
        # 실제 CSV 파일이 있으면 로드, 없으면 샘플 데이터 생성
        csv_path = f"{action}_keypoints.csv"  # 실제 파일 경로로 변경
        df = classifier.load_or_create_data(csv_path, action)
        all_data.append(df)
    
    # 데이터 결합
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n📊 Combined dataset: {len(combined_df)} frames")
    print(f"   Actions: {combined_df['action'].value_counts().to_dict()}")
    
    # 특성 추출 (1프레임당 특성 이름만 가져옴)
    feature_data, feature_columns_base = classifier.extract_features(combined_df)
    
    # 라벨 인코딩
    labels = classifier.label_encoder.fit_transform(combined_df['action'])
    class_names = classifier.label_encoder.classes_
    
    print(f"🏷️ Classes: {class_names}")
    
    # 시퀸스 생성
    X_sequences, y_sequences = classifier.create_sequences(feature_data, labels)
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X_sequences, y_sequences, 
        test_size=0.2, 
        random_state=42, 
        stratify=y_sequences
    )
    
    print(f"\n📊 Data split:")
    print(f"   Training: {len(X_train)} sequences")
    print(f"   Testing: {len(X_test)} sequences")
    
    # 모델 학습
    train_accuracy = classifier.train_model(X_train, y_train)
    
    # 모델 평가
    results = classifier.evaluate_model(X_test, y_test, class_names)
    
    # 특성 중요도 분석 (베이스 특성 이름을 전달)
    classifier.get_feature_importance(feature_columns_base)
    
    print(f"\n✅ Classification completed!")
    print(f"   Training accuracy: {train_accuracy:.4f}")
    print(f"   Test accuracy: {results['accuracy']:.4f}")
    
    return classifier, results

if __name__ == "__main__":
    # 패키지 확인
    try:
        import sklearn
        print(f"✅ Scikit-learn version: {sklearn.__version__}")
    except ImportError:
        print("❌ Please install scikit-learn first:")
        print("   pip install scikit-learn")
        exit()
    
    # 메인 실행
    classifier, results = main()