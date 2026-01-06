import numpy as np
import pandas as pd
import cv2
from ultralytics import YOLO
import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
import platform
import matplotlib.font_manager as fm
import signal
import sys
import time
import seaborn as sns
from collections import Counter

# TensorFlow/Keras imports for LSTM
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings('ignore')

class VideoLSTMLearning:
    def __init__(self, yolo_model_path='yolo11n-pose.pt'):
        """
        Video Learning System with YOLO11n-Pose + LSTM (Fixed Version)
        """
        print("🤖 Loading YOLO11n-Pose model...")
        self.model = YOLO(yolo_model_path)
        print("✅ YOLO model loading completed!")
        
        # COCO 17 joint points definition
        self.joint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
        
        # Key joint groups for different actions
        self.key_joints = {
            'upper_body': ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 
                          'left_wrist', 'right_wrist'],
            'lower_body': ['left_hip', 'right_hip', 'left_knee', 'right_knee', 
                          'left_ankle', 'right_ankle'],
            'core': ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
            'full_body': self.joint_names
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
    
    def load_csv_data(self, csv_path):
        """
        Load frame data from CSV file
        """
        try:
            df = pd.read_csv(csv_path)
            print(f"📊 CSV data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            print(f"📋 First few columns: {list(df.columns[:10])}...")
            print(f"📋 Data sample:\n{df.head(3)}")
            return df
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            return None
    
    def extract_keypoints_from_video(self, video_path, confidence_threshold=0.3, 
                                   max_frames=None, skip_frames=1, save_checkpoint=True):
        """
        Extract joint points from video with YOLO11n-Pose
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Video information
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        effective_fps = fps / skip_frames
        
        print(f"📹 Video Info: {frame_width}x{frame_height}, {fps:.1f}fps")
        print(f"🎯 Processing: {total_frames} frames, every {skip_frames} frame(s)")
        
        frames_data = []
        frame_idx = 0
        processed_frames = 0
        start_time = time.time()
        
        try:
            while cap.isOpened() and not self.interrupted:
                ret, frame = cap.read()
                if not ret or (max_frames and processed_frames >= max_frames):
                    break
                
                if frame_idx % skip_frames != 0:
                    frame_idx += 1
                    continue
                
                # YOLO pose prediction
                try:
                    results = self.model(frame, verbose=False)
                    
                    frame_keypoints = self._extract_frame_keypoints(
                        results, processed_frames, frame_width, frame_height, 
                        effective_fps, confidence_threshold
                    )
                    
                    if frame_keypoints:
                        frames_data.append(frame_keypoints)
                    
                except Exception as e:
                    print(f"⚠️ Error processing frame {frame_idx}: {e}")
                    continue
                
                processed_frames += 1
                frame_idx += 1
                
                # Progress display
                if processed_frames % 50 == 0:
                    elapsed_time = time.time() - start_time
                    fps_current = processed_frames / elapsed_time
                    progress = processed_frames / total_frames * 100
                    
                    print(f"⏳ Progress: {processed_frames}/{total_frames} ({progress:.1f}%) "
                          f"- Speed: {fps_current:.1f} fps")
        
        except KeyboardInterrupt:
            print("\n⚠️ Manual interruption detected!")
            self.interrupted = True
        
        finally:
            cap.release()
        
        if frames_data:
            df = pd.DataFrame(frames_data)
            print(f"✅ Joint data extraction completed: {len(df)} frames")
            return df
        else:
            raise ValueError("No joint points detected.")
    
    def _extract_frame_keypoints(self, results, frame_idx, frame_width, frame_height, fps, confidence_threshold):
        """Extract joint points from one frame"""
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                keypoints = result.keypoints.data[0]
                
                frame_data = {
                    'frame': frame_idx,
                    'timestamp': frame_idx / fps
                }
                
                for joint_idx, (x, y, conf) in enumerate(keypoints):
                    joint_name = self.joint_names[joint_idx]
                    
                    x_norm = float(x) / frame_width if frame_width > 0 else 0
                    y_norm = float(y) / frame_height if frame_height > 0 else 0
                    confidence = float(conf)
                    
                    if confidence < confidence_threshold:
                        x_norm = 0
                        y_norm = 0
                    
                    frame_data[f'{joint_name}_x'] = x_norm
                    frame_data[f'{joint_name}_y'] = y_norm
                    frame_data[f'{joint_name}_conf'] = confidence
                
                return frame_data
        return None
    
    def create_meaningful_labels(self, df, label_strategy='temporal_segments'):
        """
        Create meaningful action labels from frame data
        
        Args:
            df (pd.DataFrame): Frame data
            label_strategy (str): Strategy for creating labels
            
        Returns:
            pd.DataFrame: DataFrame with action labels
        """
        print(f"🏷️ Creating meaningful labels using strategy: {label_strategy}")
        
        if label_strategy == 'temporal_segments':
            # Divide video into temporal segments
            total_frames = len(df)
            segment_size = total_frames // 4
            
            labels = []
            for i in range(total_frames):
                if i < segment_size:
                    labels.append('phase_1')
                elif i < segment_size * 2:
                    labels.append('phase_2')
                elif i < segment_size * 3:
                    labels.append('phase_3')
                else:
                    labels.append('phase_4')
            
            df['action'] = labels
            
        elif label_strategy == 'movement_intensity':
            # Based on movement intensity
            # Calculate movement as sum of coordinate changes
            movement_cols = [col for col in df.columns if '_x' in col or '_y' in col]
            
            if len(movement_cols) > 0:
                # Calculate frame-to-frame differences
                movement_data = df[movement_cols].diff().abs().sum(axis=1)
                movement_data = movement_data.fillna(0)
                
                # Classify based on movement intensity
                low_threshold = movement_data.quantile(0.33)
                high_threshold = movement_data.quantile(0.67)
                
                labels = []
                for movement in movement_data:
                    if movement < low_threshold:
                        labels.append('low_movement')
                    elif movement < high_threshold:
                        labels.append('medium_movement')
                    else:
                        labels.append('high_movement')
                
                df['action'] = labels
            else:
                # Fallback to temporal segments
                return self.create_meaningful_labels(df, 'temporal_segments')
        
        elif label_strategy == 'body_position':
            # Based on body position/posture
            if 'left_hip_y' in df.columns and 'right_hip_y' in df.columns:
                # Use hip height as indicator
                hip_height = (df['left_hip_y'] + df['right_hip_y']) / 2
                hip_height = hip_height.fillna(hip_height.mean())
                
                low_threshold = hip_height.quantile(0.4)
                high_threshold = hip_height.quantile(0.7)
                
                labels = []
                for height in hip_height:
                    if height < low_threshold:
                        labels.append('sitting_crouching')
                    elif height < high_threshold:
                        labels.append('standing')
                    else:
                        labels.append('upright_standing')
                
                df['action'] = labels
            else:
                # Fallback to temporal segments
                return self.create_meaningful_labels(df, 'temporal_segments')
        
        # Print label distribution
        if 'action' in df.columns:
            label_counts = df['action'].value_counts()
            print(f"📊 Label distribution:")
            for label, count in label_counts.items():
                print(f"   {label}: {count} frames ({count/len(df)*100:.1f}%)")
        
        return df
    
    def prepare_lstm_data(self, df, window_size=30, step_size=5, joint_group='core', 
                         action_column='action'):
        """
        Prepare sequence data for LSTM training (Fixed Version)
        """
        joints_to_use = self.key_joints[joint_group]
        
        # Select joint coordinate columns
        feature_columns = []
        for joint in joints_to_use:
            feature_columns.extend([f'{joint}_x', f'{joint}_y'])
        
        # Check if feature columns exist in dataframe
        existing_columns = [col for col in feature_columns if col in df.columns]
        if not existing_columns:
            raise ValueError(f"No joint coordinate columns found in dataframe. "
                           f"Expected columns like: {feature_columns[:5]}...")
        
        print(f"🔧 LSTM Data Preparation:")
        print(f"   Window size: {window_size} frames")
        print(f"   Step size: {step_size}")
        print(f"   Joint group: {joint_group} ({len(joints_to_use)} joints)")
        print(f"   Feature dimensions: {len(existing_columns)} coordinates")
        
        # Clean data and handle missing values
        feature_data = df[existing_columns].fillna(0)
        
        # Normalize data to [0, 1] range
        feature_data_normalized = self.scaler.fit_transform(feature_data)
        feature_data = pd.DataFrame(feature_data_normalized, columns=existing_columns)
        
        # Create sequences with sliding window
        sequences = []
        labels = []
        
        # Ensure we have enough data for sequences
        if len(feature_data) < window_size:
            raise ValueError(f"Not enough data for window size {window_size}. "
                           f"Available frames: {len(feature_data)}")
        
        for i in range(0, len(feature_data) - window_size + 1, step_size):
            # Extract sequence of window size
            sequence = feature_data.iloc[i:i+window_size].values
            
            # Check if sequence is valid (not all zeros)
            if np.sum(np.abs(sequence)) > 0.1:  # More lenient threshold
                sequences.append(sequence)
                
                # Get label for this sequence (use middle frame)
                if action_column in df.columns:
                    label_idx = i + window_size // 2  # Middle frame
                    if label_idx < len(df):
                        labels.append(df.iloc[label_idx][action_column])
                    else:
                        labels.append(df.iloc[-1][action_column])
                else:
                    # If no action column, create dummy labels
                    labels.append('unknown')
        
        sequences = np.array(sequences)
        
        print(f"✅ Sequence generation completed:")
        print(f"   Generated sequences: {len(sequences)}")
        print(f"   Sequence shape: {sequences.shape}")
        
        if len(set(labels)) > 1:
            print(f"   Action classes: {sorted(set(labels))}")
            
        # Verify data quality
        print(f"🔍 Data Quality Check:")
        print(f"   Min value: {sequences.min():.4f}")
        print(f"   Max value: {sequences.max():.4f}")
        print(f"   Mean value: {sequences.mean():.4f}")
        print(f"   Non-zero ratio: {(sequences != 0).mean():.4f}")
        
        return sequences, labels, existing_columns
    
    def create_lstm_model(self, input_shape, num_classes, lstm_units=32, dropout_rate=0.2):
        """
        Create improved LSTM model for action classification
        """
        print(f"🏗️ Building LSTM model...")
        print(f"   Input shape: {input_shape}")
        print(f"   Number of classes: {num_classes}")
        print(f"   LSTM units: {lstm_units}")
        
        model = Sequential([
            Input(shape=input_shape),
            
            # First LSTM layer with smaller units
            LSTM(lstm_units, return_sequences=True, dropout=dropout_rate, 
                 recurrent_dropout=dropout_rate),
            BatchNormalization(),
            
            # Second LSTM layer
            LSTM(lstm_units // 2, return_sequences=False, dropout=dropout_rate,
                 recurrent_dropout=dropout_rate),
            BatchNormalization(),
            
            # Dense layers with regularization
            Dense(16, activation='relu'),
            Dropout(dropout_rate),
            Dense(8, activation='relu'),
            Dropout(dropout_rate),
            
            # Output layer
            Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
        ])
        
        # Compile model with lower learning rate
        optimizer = Adam(learning_rate=0.0005)
        loss = 'categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
        metrics = ['accuracy']
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        # Model summary
        model.summary()
        
        self.lstm_model = model
        return model
    
    def train_lstm_model(self, X, y, test_size=0.2, epochs=100, batch_size=16, 
                        validation_split=0.15, save_model=True):
        """
        Train LSTM model with improved settings
        """
        print(f"🚀 Starting LSTM model training...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        num_classes = len(self.label_encoder.classes_)
        
        print(f"📊 Data Statistics:")
        print(f"   Total sequences: {len(X)}")
        print(f"   Sequence shape: {X.shape}")
        print(f"   Number of classes: {num_classes}")
        print(f"   Class distribution: {dict(Counter(y))}")
        
        # Check for class imbalance
        class_counts = Counter(y)
        min_class_count = min(class_counts.values())
        max_class_count = max(class_counts.values())
        imbalance_ratio = max_class_count / min_class_count
        
        if imbalance_ratio > 3:
            print(f"⚠️ Class imbalance detected (ratio: {imbalance_ratio:.1f})")
        
        # Convert labels to categorical if multi-class
        if num_classes > 2:
            y_categorical = to_categorical(y_encoded, num_classes)
        else:
            y_categorical = y_encoded.reshape(-1, 1)
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=42, 
            stratify=y_encoded
        )
        
        print(f"   Training set: {X_train.shape[0]} sequences")
        print(f"   Test set: {X_test.shape[0]} sequences")
        
        # Create model if not exists
        if self.lstm_model is None:
            input_shape = (X.shape[1], X.shape[2])  # (timesteps, features)
            self.create_lstm_model(input_shape, num_classes)
        
        # Callbacks with more patience
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.7,
                patience=10,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        if save_model:
            callbacks.append(
                ModelCheckpoint(
                    'best_lstm_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                )
            )
        
        # Train model
        print(f"🏋️ Training started...")
        history = self.lstm_model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Evaluate on test set
        print(f"\n📊 Evaluating on test set...")
        test_loss, test_accuracy = self.lstm_model.evaluate(X_test, y_test, verbose=0)
        
        # Predictions for detailed metrics
        y_pred = self.lstm_model.predict(X_test, verbose=0)
        
        if num_classes > 2:
            y_pred_classes = np.argmax(y_pred, axis=1)
            y_test_classes = np.argmax(y_test, axis=1)
        else:
            y_pred_classes = (y_pred > 0.5).astype(int).flatten()
            y_test_classes = y_test.flatten()
        
        # Classification report
        print(f"\n📈 Classification Report:")
        print(classification_report(
            y_test_classes, y_pred_classes,
            target_names=self.label_encoder.classes_
        ))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test_classes, y_pred_classes)
        print(f"\n🔍 Confusion Matrix:")
        print(cm)
        
        # Prepare results
        results = {
            'history': history.history,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'classification_report': classification_report(
                y_test_classes, y_pred_classes,
                target_names=self.label_encoder.classes_,
                output_dict=True
            ),
            'confusion_matrix': cm
        }
        
        print(f"✅ Training completed!")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_accuracy:.4f}")
        
        return results
    
    def predict_action(self, sequence):
        """
        Predict action for a single sequence
        """
        if self.lstm_model is None:
            raise ValueError("Model not trained yet!")
        
        if len(sequence.shape) == 2:
            sequence = np.expand_dims(sequence, axis=0)
        
        prediction = self.lstm_model.predict(sequence, verbose=0)
        
        if len(self.label_encoder.classes_) > 2:
            predicted_class_idx = np.argmax(prediction[0])
            confidence = prediction[0][predicted_class_idx]
        else:
            confidence = prediction[0][0]
            predicted_class_idx = int(confidence > 0.5)
        
        predicted_class = self.label_encoder.classes_[predicted_class_idx]
        
        return predicted_class, confidence
    
    def save_model_and_scaler(self, model_path='lstm_action_model.h5', 
                             scaler_path='scaler.pkl', encoder_path='label_encoder.pkl'):
        """Save trained model, scaler, and label encoder"""
        if self.lstm_model is not None:
            self.lstm_model.save(model_path)
            print(f"💾 Model saved to: {model_path}")
        
        import pickle
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"💾 Scaler and encoder saved to: {scaler_path}, {encoder_path}")
    
    def visualize_training_history(self, history):
        """Visualize training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        ax1.plot(history['loss'], label='Training Loss')
        if 'val_loss' in history:
            ax1.plot(history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy
        ax2.plot(history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history:
            ax2.plot(history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main execution function - Fixed Version"""
    print("🎯 Video Learning System with YOLO11n-Pose + LSTM (Fixed)")
    print("=" * 60)
    
    # Initialize the learning system
    video_learner = VideoLSTMLearning('yolo11n-pose.pt')
    
    # Option 1: Load data from CSV file
    csv_path = "frame_data.csv"  # Replace with your CSV file path
    
    if Path(csv_path).exists():
        print(f"📂 Loading data from CSV: {csv_path}")
        df = video_learner.load_csv_data(csv_path)
    else:
        # Option 2: Extract data from video
        print("📹 CSV not found. Extracting data from video...")
        # Video file path - 'r'을 붙이면 경로에 있는 역슬래시(\)를 문자로 인식해 편리합니다.
        video_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
        
        df = video_learner.extract_keypoints_from_video(
            video_path,
            confidence_threshold=0.3,
            max_frames=1000,  # Increase for better learning
            skip_frames=3     # Skip more frames for speed
        )
        
        # Save extracted data to CSV
        df.to_csv("extracted_keypoints.csv", index=False)
        print(f"💾 Extracted data saved to: extracted_keypoints.csv")
    
    if df is not None and not video_learner.interrupted:
        try:
            # Create meaningful action labels
            print("\n🏷️ Creating meaningful action labels...")
            df = video_learner.create_meaningful_labels(df, 'movement_intensity')
            
            # Prepare LSTM data with better parameters
            print("\n🔧 Preparing LSTM training data...")
            X, y, feature_names = video_learner.prepare_lstm_data(
                df,
                window_size=15,    # Smaller window
                step_size=3,       # Smaller step for more data
                joint_group='core', # Use core joints
                action_column='action'
            )
            
            # Check if we have enough data
            if len(X) < 50:
                print("⚠️ Not enough sequences for reliable training. Consider:")
                print("   - Increasing max_frames")
                print("   - Decreasing step_size")
                print("   - Using more video data")
                return
            
            # Train LSTM model with improved settings
            print("\n🚀 Training LSTM model...")
            results = video_learner.train_lstm_model(
                X, y,
                epochs=100,        # More epochs
                batch_size=8,      # Smaller batch size
                test_size=0.15,    # Smaller test size for more training data
                save_model=True
            )
            
            # Only visualize if training was successful
            if results['test_accuracy'] > 0.1:  # Basic sanity check
                print("\n📊 Visualizing training history...")
                video_learner.visualize_training_history(results['history'])
                
                # Save model and components
                print("\n💾 Saving model and components...")
                video_learner.save_model_and_scaler()
                
                # Test prediction on multiple samples
                print("\n🧪 Testing predictions on sample data...")
                for i in range(min(5, len(X))):
                    sample_sequence = X[i]
                    predicted_action, confidence = video_learner.predict_action(sample_sequence)
                    actual_action = y[i]
                    print(f"Sample {i+1}: Predicted: {predicted_action} ({confidence:.3f}) | "
                          f"Actual: {actual_action}")
                
                print(f"\n✅ Video learning completed successfully!")
                print(f"📊 Final accuracy: {results['test_accuracy']:.3f}")
            else:
                print("❌ Training failed. Possible issues:")
                print("   - Insufficient training data")
                print("   - Poor data quality")
                print("   - Inappropriate hyperparameters")
                
        except Exception as e:
            print(f"❌ Error during learning process: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()