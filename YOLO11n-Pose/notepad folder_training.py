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
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
import os
import glob
import sys

warnings.filterwarnings('ignore')

class FolderBasedActionLearner:
    def __init__(self, model_path='yolo11n-pose.pt'):
        print("Loading YOLO11n-Pose model...")
        self.model = YOLO(model_path)
        print("Model loading completed!")
        
        # COCO 17 joint points definition
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Key joint groups
        self.key_joints = {
            'upper_body': ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'],
            'lower_body': ['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle'],
            'core': ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
            'all': self.joint_names
        }
        
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        self.lstm_model = None
    
    def extract_keypoints_from_video(self, video_path, confidence_threshold=0.3, 
                                   max_frames=300, skip_frames=2):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return None
        
        # Video information
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames)
        
        print(f"  Processing: {os.path.basename(video_path)} ({total_frames} frames)")
        
        frames_data = []
        frame_idx = 0
        processed_frames = 0
        
        while cap.isOpened() and processed_frames < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames for performance
            if frame_idx % skip_frames != 0:
                frame_idx += 1
                continue
            
            try:
                results = self.model(frame, verbose=False)
                frame_keypoints = self._extract_frame_keypoints(
                    results, processed_frames, frame_width, frame_height, 
                    fps / skip_frames, confidence_threshold
                )
                
                if frame_keypoints:
                    frames_data.append(frame_keypoints)
                    processed_frames += 1
            except Exception as e:
                print(f"    Error processing frame {frame_idx}: {e}")
                continue
            
            frame_idx += 1
        
        cap.release()
        return pd.DataFrame(frames_data) if frames_data else None
    
    def _extract_frame_keypoints(self, results, frame_idx, frame_width, frame_height, fps, confidence_threshold):
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                keypoints = result.keypoints.data[0]
                
                frame_data = {
                    'frame': frame_idx,
                    'timestamp': frame_idx / fps
                }
                
                # Process 17 joint points
                for joint_idx, (x, y, conf) in enumerate(keypoints):
                    joint_name = self.joint_names[joint_idx]
                    
                    # Normalized coordinates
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
    
    def process_video_folders(self, data_dir, video_extensions=['*.mp4', '*.avi', '*.mov', '*.mkv']):
        """
        Process videos from folder structure:
        data_dir/
        ├── walking/
        │   ├── walk1.mp4
        │   └── walk2.mp4
        └── running/
            ├── run1.mp4
            └── run2.mp4
        """
        data_path = Path(data_dir)
        if not data_path.exists():
            print(f"Data directory not found: {data_dir}")
            return None, None
        
        all_sequences = []
        all_labels = []
        
        # Process each action folder
        for action_folder in data_path.iterdir():
            if not action_folder.is_dir():
                continue
            
            action_name = action_folder.name
            print(f"\nProcessing {action_name} folder...")
            
            video_files = []
            for ext in video_extensions:
                video_files.extend(glob.glob(str(action_folder / ext)))
            
            if not video_files:
                print(f"  No video files found in {action_name} folder")
                continue
            
            print(f"  Found {len(video_files)} video files")
            
            for video_file in video_files:
                # Extract keypoints from video
                df = self.extract_keypoints_from_video(video_file)
                
                if df is not None and len(df) > 0:
                    # Generate sequences
                    sequences, _, _ = self.create_sliding_window_sequences(
                        df, window_size=20, step_size=5, joint_group='core'
                    )
                    
                    if len(sequences) > 0:
                        all_sequences.extend(sequences)
                        all_labels.extend([action_name] * len(sequences))
                        print(f"    Generated {len(sequences)} sequences")
                    else:
                        print(f"    No valid sequences generated")
                else:
                    print(f"    Failed to extract keypoints")
        
        if not all_sequences:
            print("No sequences generated from any videos")
            return None, None
        
        all_sequences = np.array(all_sequences)
        print(f"\nTotal Dataset Summary:")
        print(f"   Total sequences: {len(all_sequences)}")
        print(f"   Sequence shape: {all_sequences.shape}")
        print(f"   Actions found: {set(all_labels)}")
        for action in set(all_labels):
            count = all_labels.count(action)
            print(f"   {action}: {count} sequences")
        
        return all_sequences, all_labels
    
    def create_sliding_window_sequences(self, df, window_size=20, step_size=5, joint_group='core'):
        joints_to_use = self.key_joints[joint_group]
        
        feature_columns = []
        for joint in joints_to_use:
            feature_columns.extend([f'{joint}_x', f'{joint}_y'])
        
        feature_data = df[feature_columns].fillna(0)
        
        sequences = []
        timestamps = []
        frame_indices = []
        
        for i in range(0, len(feature_data) - window_size + 1, step_size):
            sequence = feature_data.iloc[i:i+window_size].values
            
            if np.sum(sequence) > 0:
                sequences.append(sequence)
                timestamps.append(df.iloc[i:i+window_size]['timestamp'].values)
                frame_indices.append(df.iloc[i:i+window_size]['frame'].values)
        
        return np.array(sequences), timestamps, frame_indices
    
    def prepare_training_data(self, sequences, labels, test_size=0.2):
        # Data normalization
        original_shape = sequences.shape
        sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
        sequences_normalized = self.scaler.fit_transform(sequences_reshaped)
        sequences_normalized = sequences_normalized.reshape(original_shape)
        
        # Label encoding
        labels_encoded = self.label_encoder.fit_transform(labels)
        labels_categorical = tf.keras.utils.to_categorical(labels_encoded)
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            sequences_normalized, labels_categorical, 
            test_size=test_size, random_state=42, stratify=labels_encoded
        )
        
        print(f"Training Data Prepared:")
        print(f"   Training set: {X_train.shape}")
        print(f"   Test set: {X_test.shape}")
        print(f"   Number of classes: {labels_categorical.shape[1]}")
        print(f"   Classes: {self.label_encoder.classes_}")
        
        return X_train, X_test, y_train, y_test
    
    def build_lstm_model(self, input_shape, num_classes):
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            BatchNormalization(),
            
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dropout(0.3),
            
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("LSTM Model Architecture:")
        model.summary()
        
        return model
    
    def train_model(self, X_train, X_test, y_train, y_test, epochs=50, batch_size=32):
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = y_train.shape[1]
        
        self.lstm_model = self.build_lstm_model(input_shape, num_classes)
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ModelCheckpoint('best_action_model.h5', monitor='val_accuracy', save_best_only=True, mode='max'),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=0.0001)
        ]
        
        print("Starting model training...")
        history = self.lstm_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        test_loss, test_accuracy = self.lstm_model.evaluate(X_test, y_test, verbose=0)
        
        print(f"Final Model Performance:")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_accuracy:.4f}")
        
        # Per-class accuracy
        predictions = self.lstm_model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_test, axis=1)
        
        for i, class_name in enumerate(self.label_encoder.classes_):
            class_mask = (true_classes == i)
            if np.sum(class_mask) > 0:
                class_accuracy = np.mean(predicted_classes[class_mask] == true_classes[class_mask])
                print(f"   {class_name} accuracy: {class_accuracy:.4f}")
        
        return test_accuracy
    
    def save_model_and_preprocessing(self, model_path='action_classifier_model.h5'):
        if self.lstm_model is not None:
            self.lstm_model.save(model_path)
            
            preprocessing_data = {
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'joint_names': self.joint_names,
                'key_joints': self.key_joints
            }
            
            import pickle
            with open('action_preprocessing.pkl', 'wb') as f:
                pickle.dump(preprocessing_data, f)
            
            print(f"Model saved: {model_path}")
            print("Preprocessing saved: action_preprocessing.pkl")
        
    def plot_training_history(self, history):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        axes[1].plot(history.history['accuracy'], label='Training Accuracy')
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()


def create_sample_folder_structure():
    print("Recommended Folder Structure:")
    print("""
    action_videos/
    ├── walking/
    │   ├── walk_video_1.mp4
    │   ├── walk_video_2.mp4
    │   └── ...
    └── running/
        ├── run_video_1.mp4
        ├── run_video_2.mp4
        └── ...
    
    Tips:
    - Put 5-10 video files in each folder
    - Videos should be 10-30 seconds long
    - Use various angles and environments
    - Supported formats: mp4, avi, mov, mkv
    """)


def main():
    print("Folder-based Action Learning System")
    print("=" * 50)
    
    # Show folder structure guide
    create_sample_folder_structure()
    
    # Get data directory path
    data_directory = input("Enter data directory path (or press Enter for 'action_videos'): ").strip()
    if not data_directory:
        data_directory = "action_videos"
    
    # Initialize learner
    learner = FolderBasedActionLearner('yolo11n-pose.pt')
    
    try:
        # 1. Process videos from folders
        print(f"\n1. Processing videos from {data_directory}...")
        sequences, labels = learner.process_video_folders(data_directory)
        
        if sequences is None:
            print("No data could be processed. Please check your folder structure and videos.")
            return
        
        # 2. Prepare training data
        print("\n2. Preparing training data...")
        X_train, X_test, y_train, y_test = learner.prepare_training_data(sequences, labels)
        
        # 3. Train model
        print("\n3. Training model...")
        history = learner.train_model(X_train, X_test, y_train, y_test, epochs=50, batch_size=16)
        
        # 4. Evaluate model
        print("\n4. Evaluating model...")
        accuracy = learner.evaluate_model(X_test, y_test)
        
        # 5. Visualize results
        print("\n5. Visualizing results...")
        learner.plot_training_history(history)
        
        # 6. Save model
        print("\n6. Saving model...")
        learner.save_model_and_preprocessing('walk_run_classifier.h5')
        
        print(f"\nTraining completed successfully!")
        print(f"Final accuracy: {accuracy:.4f}")
        print("Model saved as: walk_run_classifier.h5")
        print("Preprocessing saved as: action_preprocessing.pkl")
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()