import numpy as np
import pandas as pd
import cv2
from ultralytics import YOLO
import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
import platform
import matplotlib.font_manager as fm
import signal
import sys
import time
import os
import glob

warnings.filterwarnings('ignore')

class VideoActionLearner:
    def __init__(self, model_path='yolo11n-pose.pt'):
        """
        YOLO11 Pose + LSTM을 이용한 비디오 액션 학습기
        """
        print("🚀 Loading YOLO11n-Pose model...")
        self.model = YOLO(model_path)
        print("✅ Model loading completed!")
        
        # COCO 17 joint points definition
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Key joint groups for action classification
        self.key_joints = {
            'upper_body': ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'],
            'lower_body': ['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle'],
            'core': ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
            'all': self.joint_names
        }
        
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        self.lstm_model = None
        self.interrupted = False
        
        # Set up signal handler for graceful interruption
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C interruption gracefully"""
        print("\n⚠️ Interruption detected! Saving current progress...")
        self.interrupted = True
    
    def extract_keypoints_from_video(self, video_path, confidence_threshold=0.3, 
                                   max_frames=None, skip_frames=1, save_checkpoint=True):
        """
        Extract joint points from video with improved performance and interruption handling
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video file: {video_path}")
            return None
        
        # Video information
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Adjust processing parameters
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        effective_fps = fps / skip_frames
        
        print(f"  📹 Video Info: {frame_width}x{frame_height}, {fps:.1f}fps")
        print(f"  ⚙️ Processing: {total_frames} frames, every {skip_frames} frame(s)")
        
        # List to store joint data
        frames_data = []
        
        frame_idx = 0
        processed_frames = 0
        start_time = time.time()
        
        try:
            while cap.isOpened() and not self.interrupted:
                ret, frame = cap.read()
                if not ret or (max_frames and processed_frames >= max_frames):
                    break
                
                # Skip frames for performance
                if frame_idx % skip_frames != 0:
                    frame_idx += 1
                    continue
                
                # YOLO pose prediction with error handling
                try:
                    results = self.model(frame, verbose=False)
                    
                    # Extract joint points
                    frame_keypoints = self._extract_frame_keypoints(
                        results, processed_frames, frame_width, frame_height, 
                        effective_fps, confidence_threshold
                    )
                    
                    if frame_keypoints:
                        frames_data.append(frame_keypoints)
                    
                except Exception as e:
                    print(f"  ❌ Error processing frame {frame_idx}: {e}")
                    continue
                
                processed_frames += 1
                frame_idx += 1
        
        except KeyboardInterrupt:
            print("\n⚠️ Manual interruption detected!")
            self.interrupted = True
        
        finally:
            cap.release()
        
        # Convert to DataFrame
        if frames_data:
            df = pd.DataFrame(frames_data)
            print(f"  ✅ Extracted {len(df)} frames")
            return df
        else:
            print(f"  ❌ No keypoints detected in {video_path}")
            return None
    
    def _extract_frame_keypoints(self, results, frame_idx, frame_width, frame_height, fps, confidence_threshold):
        """Extract joint points from one frame"""
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                # Use only the first person's joint points
                keypoints = result.keypoints.data[0]
                
                frame_data = {
                    'frame': frame_idx,
                    'timestamp': frame_idx / fps
                }
                
                # Process 17 joint points
                for joint_idx, (x, y, conf) in enumerate(keypoints):
                    joint_name = self.joint_names[joint_idx]
                    
                    # Normalized coordinates (0-1 range)
                    x_norm = float(x) / frame_width if frame_width > 0 else 0
                    y_norm = float(y) / frame_height if frame_height > 0 else 0
                    confidence = float(conf)
                    
                    # Set to 0 if confidence is low
                    if confidence < confidence_threshold:
                        x_norm = 0
                        y_norm = 0
                    
                    frame_data[f'{joint_name}_x'] = x_norm
                    frame_data[f'{joint_name}_y'] = y_norm
                    frame_data[f'{joint_name}_conf'] = confidence
                
                return frame_data
        
        return None
    
    def process_video_folders(self, data_dir="action_videos"):
        """
        폴더에서 비디오들을 처리하여 시퀀스와 라벨 생성
        """
        data_path = Path(data_dir)
        
        if not data_path.exists():
            print(f"❌ Data directory not found: {data_dir}")
            return None, None
        
        all_sequences = []
        all_labels = []
        
        print(f"\n📁 Processing videos from {data_dir} folder...")
        
        # walking 폴더 처리
        walking_folder = data_path / "walking"
        if walking_folder.exists():
            print(f"\n🚶 Processing walking folder...")
            video_files = []
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
                video_files.extend(glob.glob(str(walking_folder / ext)))
            
            print(f"  📊 Found {len(video_files)} walking videos")
            
            for video_file in video_files:
                print(f"  🎬 Processing: {Path(video_file).name}")
                df = self.extract_keypoints_from_video(
                    video_file, 
                    max_frames=300,  # 각 비디오당 300프레임으로 제한
                    skip_frames=2
                )
                
                if df is not None and len(df) > 0:
                    sequences, _, _ = self.create_sliding_window_sequences(
                        df, window_size=15, step_size=3, joint_group='core'
                    )
                    
                    if len(sequences) > 0:
                        all_sequences.extend(sequences)
                        all_labels.extend(['walking'] * len(sequences))
                        print(f"    ✅ Generated {len(sequences)} walking sequences")
                    else:
                        print(f"    ⚠️ No sequences generated from {Path(video_file).name}")
                else:
                    print(f"    ❌ Failed to extract keypoints from {Path(video_file).name}")
        else:
            print(f"  ❌ Walking folder not found: {walking_folder}")
        
        # running 폴더 처리
        running_folder = data_path / "running"
        if running_folder.exists():
            print(f"\n🏃 Processing running folder...")
            video_files = []
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
                video_files.extend(glob.glob(str(running_folder / ext)))
            
            print(f"  📊 Found {len(video_files)} running videos")
            
            for video_file in video_files:
                print(f"  🎬 Processing: {Path(video_file).name}")
                df = self.extract_keypoints_from_video(
                    video_file, 
                    max_frames=300,  # 각 비디오당 300프레임으로 제한
                    skip_frames=2
                )
                
                if df is not None and len(df) > 0:
                    sequences, _, _ = self.create_sliding_window_sequences(
                        df, window_size=15, step_size=3, joint_group='core'
                    )
                    
                    if len(sequences) > 0:
                        all_sequences.extend(sequences)
                        all_labels.extend(['running'] * len(sequences))
                        print(f"    ✅ Generated {len(sequences)} running sequences")
                    else:
                        print(f"    ⚠️ No sequences generated from {Path(video_file).name}")
                else:
                    print(f"    ❌ Failed to extract keypoints from {Path(video_file).name}")
        else:
            print(f"  ❌ Running folder not found: {running_folder}")
        
        if not all_sequences:
            print("\n❌ No sequences generated from any videos!")
            return None, None
        
        all_sequences = np.array(all_sequences)
        
        print(f"\n📈 Total Dataset Summary:")
        print(f"   Total sequences: {len(all_sequences)}")
        print(f"   Sequence shape: {all_sequences.shape}")
        print(f"   Walking sequences: {all_labels.count('walking')}")
        print(f"   Running sequences: {all_labels.count('running')}")
        
        return all_sequences, all_labels
    
    def create_sliding_window_sequences(self, df, window_size=30, step_size=1, joint_group='all'):
        """Create sequence data using Sliding Window method"""
        # Select joints to use
        joints_to_use = self.key_joints[joint_group]
        
        # Select joint coordinate columns (x, y coordinates only)
        feature_columns = []
        for joint in joints_to_use:
            feature_columns.extend([f'{joint}_x', f'{joint}_y'])
        
        # Clean data and handle missing values
        feature_data = df[feature_columns].fillna(0)
        
        # Create sequences with sliding window
        sequences = []
        timestamps = []
        frame_indices = []
        
        for i in range(0, len(feature_data) - window_size + 1, step_size):
            # Extract sequence of window size
            sequence = feature_data.iloc[i:i+window_size].values
            
            # Check if sequence is valid (not all zeros)
            if np.sum(sequence) > 0:
                sequences.append(sequence)
                timestamps.append(df.iloc[i:i+window_size]['timestamp'].values)
                frame_indices.append(df.iloc[i:i+window_size]['frame'].values)
        
        sequences = np.array(sequences)
        
        return sequences, timestamps, frame_indices
    
    def prepare_lstm_data(self, sequences, labels=None, test_size=0.2):
        """
        LSTM 모델을 위한 데이터 준비
        """
        # 데이터 정규화
        original_shape = sequences.shape
        sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
        sequences_normalized = self.scaler.fit_transform(sequences_reshaped)
        sequences_normalized = sequences_normalized.reshape(original_shape)
        
        if labels is not None:
            # 라벨 인코딩
            labels_encoded = self.label_encoder.fit_transform(labels)
            labels_categorical = tf.keras.utils.to_categorical(labels_encoded)
            
            # 훈련/테스트 분할
            X_train, X_test, y_train, y_test = train_test_split(
                sequences_normalized, labels_categorical, 
                test_size=test_size, random_state=42, stratify=labels_encoded
            )
            
            print(f"🎯 Training data: {X_train.shape}, Test data: {X_test.shape}")
            print(f"📊 Number of classes: {labels_categorical.shape[1]}")
            print(f"🏷️ Classes: {self.label_encoder.classes_}")
            
            return X_train, X_test, y_train, y_test
        else:
            print("⚠️ No labels provided - returning normalized sequences only")
            return sequences_normalized
    
    def build_lstm_model(self, input_shape, num_classes, lstm_units=[64, 32]):
        """
        LSTM 모델 구축
        """
        model = Sequential([
            # 첫 번째 LSTM 레이어
            LSTM(lstm_units[0], return_sequences=True, input_shape=input_shape),
            Dropout(0.3),
            BatchNormalization(),
            
            # 두 번째 LSTM 레이어
            LSTM(lstm_units[1], return_sequences=False),
            Dropout(0.3),
            BatchNormalization(),
            
            # 완전연결층
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dropout(0.3),
            
            # 출력층
            Dense(num_classes, activation='softmax')
        ])
        
        # 모델 컴파일
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("🏗️ LSTM Model Architecture:")
        model.summary()
        
        return model
    
    def train_lstm_model(self, X_train, X_test, y_train, y_test, epochs=50, batch_size=32):
        """
        LSTM 모델 훈련
        """
        # 모델 구축
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = y_train.shape[1]
        
        self.lstm_model = self.build_lstm_model(input_shape, num_classes)
        
        # 콜백 설정
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001),
            ModelCheckpoint('best_lstm_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')
        ]
        
        # 모델 훈련
        print("🚀 Starting LSTM model training...")
        history = self.lstm_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ Training completed!")
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """
        모델 평가
        """
        if self.lstm_model is None:
            print("❌ No trained model found!")
            return None
        
        # 테스트 데이터 평가
        test_loss, test_accuracy = self.lstm_model.evaluate(X_test, y_test, verbose=0)
        print(f"📊 Test Results:")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_accuracy:.4f}")
        
        # 클래스별 정확도 계산
        predictions = self.lstm_model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_test, axis=1)
        
        # 클래스별 성능
        for i, class_name in enumerate(self.label_encoder.classes_):
            class_mask = (true_classes == i)
            if np.sum(class_mask) > 0:
                class_accuracy = np.mean(predicted_classes[class_mask] == true_classes[class_mask])
                print(f"   {class_name} accuracy: {class_accuracy:.4f}")
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'true_classes': true_classes
        }
    
    def predict_action(self, sequence):
        """
        단일 시퀀스에 대한 액션 예측
        """
        if self.lstm_model is None:
            print("❌ No trained model found!")
            return None
        
        # 데이터 전처리
        sequence = sequence.reshape(1, *sequence.shape)
        sequence_normalized = self.scaler.transform(sequence.reshape(-1, sequence.shape[-1]))
        sequence_normalized = sequence_normalized.reshape(sequence.shape)
        
        # 예측
        prediction = self.lstm_model.predict(sequence_normalized)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)
        
        # 라벨 디코딩
        predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return {
            'predicted_label': predicted_label,
            'confidence': confidence,
            'class_probabilities': prediction[0]
        }
    
    def plot_training_history(self, history):
        """
        훈련 히스토리 시각화
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 손실 그래프
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        # 정확도 그래프
        axes[1].plot(history.history['accuracy'], label='Training Accuracy')
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, model_path='lstm_action_model.h5'):
        """
        훈련된 모델 저장
        """
        if self.lstm_model is not None:
            self.lstm_model.save(model_path)
            
            # 전처리 객체들도 함께 저장
            preprocessing_data = {
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'joint_names': self.joint_names,
                'key_joints': self.key_joints
            }
            
            import pickle
            with open('preprocessing_objects.pkl', 'wb') as f:
                pickle.dump(preprocessing_data, f)
            
            print(f"💾 Model saved: {model_path}")
            print("💾 Preprocessing objects saved: preprocessing_objects.pkl")
        else:
            print("❌ No model to save!")


def main():
    """Main execution function with folder-based training"""
    print("🎬 YOLO11 Pose + LSTM Folder-based Video Action Learning System")
    print("=" * 65)
    
    # Initialize learner
    learner = VideoActionLearner('yolo11n-pose.pt')
    
    try:
        # 1. 폴더에서 비디오들 처리
        print("\n1️⃣ Processing videos from folders...")
        sequences, labels = learner.process_video_folders("action_videos")
        
        if sequences is None or len(sequences) == 0:
            print("❌ No data could be processed. Please check:")
            print("- action_videos folder exists")
            print("- walking and running subfolders exist") 
            print("- Video files are in the folders")
            return
        
        # 2. LSTM 훈련 데이터 준비
        print("\n2️⃣ Preparing LSTM training data...")
        X_train, X_test, y_train, y_test = learner.prepare_lstm_data(sequences, labels)
        
        # 3. LSTM 모델 훈련
        print("\n3️⃣ Training LSTM model...")
        history = learner.train_lstm_model(X_train, X_test, y_train, y_test, epochs=40, batch_size=16)
        
        # 4. 모델 평가
        print("\n4️⃣ Evaluating model...")
        results = learner.evaluate_model(X_test, y_test)
        
        # 5. 훈련 히스토리 시각화
        print("\n5️⃣ Visualizing training history...")
        learner.plot_training_history(history)
        
        # 6. 모델 저장
        print("\n6️⃣ Saving trained model...")
        learner.save_model('folder_based_action_model.h5')
        
        # 7. 예측 테스트
        print("\n7️⃣ Testing prediction...")
        test_sequence = sequences[0]
        prediction_result = learner.predict_action(test_sequence)
        print(f"🎯 Prediction result: {prediction_result}")
        
        print(f"\n🎉 All processes completed successfully!")
        print(f"📊 Final model accuracy: {results['test_accuracy']:.4f}")
        
        if results['test_accuracy'] > 0.7:
            print("🎉 Great! The model achieved good performance.")
        elif results['test_accuracy'] > 0.6:
            print("👍 Good performance. Consider adding more training data.")
        else:
            print("⚠️ Low performance. Need more diverse training data.")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()