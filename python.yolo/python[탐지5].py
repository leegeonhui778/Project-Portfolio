import numpy as np
import pandas as pd
import cv2
from ultralytics import YOLO
import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import warnings
import platform
import matplotlib.font_manager as fm
import signal
import sys
import time

warnings.filterwarnings('ignore')

class TimeSeriesSequenceGenerator:
    def __init__(self, model_path='yolo11n-pose.pt'):
        """
        Time Series Joint Data Sequence Generator with interruption handling
        """
        print("🤖 Loading YOLO11n-Pose model...")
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
        
        Args:
            video_path (str): Input video file path
            confidence_threshold (float): Joint point confidence threshold
            max_frames (int): Maximum frames to process (None for all)
            skip_frames (int): Process every N frames (1 = all frames, 2 = every other frame)
            save_checkpoint (bool): Save progress periodically
            
        Returns:
            pd.DataFrame: Time series joint data
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Video information
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Adjust processing parameters
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        effective_fps = fps / skip_frames
        
        print(f"📹 Video Info: {frame_width}x{frame_height}, {fps:.1f}fps")
        print(f"🎯 Processing: {total_frames} frames, every {skip_frames} frame(s), effective {effective_fps:.1f}fps")
        
        # List to store joint data
        frames_data = []
        checkpoint_file = "keypoints_checkpoint.json"
        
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
                    print(f"⚠️ Error processing frame {frame_idx}: {e}")
                    continue
                
                processed_frames += 1
                frame_idx += 1
                
                # Progress display
                if processed_frames % 30 == 0:
                    elapsed_time = time.time() - start_time
                    fps_current = processed_frames / elapsed_time
                    progress = processed_frames / total_frames * 100
                    
                    print(f"⏳ Progress: {processed_frames}/{total_frames} ({progress:.1f}%) "
                          f"- Processing speed: {fps_current:.1f} fps")
                
                # Checkpoint saving
                if save_checkpoint and processed_frames % 100 == 0:
                    self._save_checkpoint(frames_data, checkpoint_file)
        
        except KeyboardInterrupt:
            print("\n⚠️ Manual interruption detected!")
            self.interrupted = True
        
        finally:
            cap.release()
            
            # Save final checkpoint if interrupted
            if self.interrupted and frames_data:
                self._save_checkpoint(frames_data, checkpoint_file)
                print(f"💾 Progress saved to {checkpoint_file}")
        
        # Convert to DataFrame
        if frames_data:
            df = pd.DataFrame(frames_data)
            print(f"✅ Joint data extraction completed: {len(df)} frames")
            
            # Clean up checkpoint file if successful
            if save_checkpoint and Path(checkpoint_file).exists() and not self.interrupted:
                Path(checkpoint_file).unlink()
            
            return df
        else:
            raise ValueError("No joint points detected.")
    
    def _save_checkpoint(self, frames_data, checkpoint_file):
        """Save processing checkpoint"""
        try:
            with open(checkpoint_file, 'w') as f:
                json.dump(frames_data, f)
        except Exception as e:
            print(f"⚠️ Checkpoint save error: {e}")
    
    def load_checkpoint(self, checkpoint_file="keypoints_checkpoint.json"):
        """Load saved checkpoint"""
        if Path(checkpoint_file).exists():
            try:
                with open(checkpoint_file, 'r') as f:
                    frames_data = json.load(f)
                df = pd.DataFrame(frames_data)
                print(f"📂 Checkpoint loaded: {len(df)} frames from {checkpoint_file}")
                return df
            except Exception as e:
                print(f"⚠️ Checkpoint load error: {e}")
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
        
        print(f"🔧 Sequence generation settings:")
        print(f"   Window size: {window_size} frames")
        print(f"   Step size: {step_size}")
        print(f"   Joint group: {joint_group} ({len(joints_to_use)} joints)")
        print(f"   Feature dimensions: {len(feature_columns)} (x, y coordinates for each joint)")
        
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
        
        print(f"✅ Sequence generation completed:")
        print(f"   Generated sequences: {len(sequences)}")
        print(f"   Sequence shape: {sequences.shape}")
        
        return sequences, timestamps, frame_indices


def main():
    """Main execution function with improved error handling"""
    print("🎯 Time Series Joint Data Sequence Generator (Improved)")
    print("=" * 60)
    
    # Initialize sequence generator
    generator = TimeSeriesSequenceGenerator('yolo11n-pose.pt')
    
    # Video file path
    video_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
    
    # Check if checkpoint exists
    checkpoint_df = generator.load_checkpoint()
    
    try:
        if checkpoint_df is not None:
            print("📂 Found existing checkpoint. Do you want to use it? (y/n): ")
            use_checkpoint = input().lower() == 'y'
            if use_checkpoint:
                df = checkpoint_df
            else:
                # Extract joint data from video with improved settings
                print("\n1️⃣ Extracting joint data...")
                df = generator.extract_keypoints_from_video(
                    video_path, 
                    confidence_threshold=0.3,
                    max_frames=1000,  # Process only 1000 frames for testing
                    skip_frames=2,    # Process every 2nd frame for speed
                    save_checkpoint=True
                )
        else:
            # Extract joint data from video
            print("\n1️⃣ Extracting joint data...")
            df = generator.extract_keypoints_from_video(
                video_path, 
                confidence_threshold=0.3,
                max_frames=1000,  # Limit frames for testing
                skip_frames=2,    # Skip frames for speed
                save_checkpoint=True
            )
        
        if generator.interrupted:
            print("⚠️ Processing was interrupted. Partial data saved.")
            return
        
        # 2. Create sequences with sliding window
        print("\n2️⃣ Creating sequence data...")
        sequences, timestamps, frame_indices = generator.create_sliding_window_sequences(
            df, 
            window_size=15,    # Reduced window size
            step_size=5,       # Move by 5 frames
            joint_group='core' # Use core joints only for faster processing
        )
        
        # 3. Save data
        print("\n3️⃣ Saving data...")
        save_data = {
            'sequences': sequences,
            'timestamps': timestamps,
            'frame_indices': frame_indices
        }
        np.savez_compressed('walking_sequences_improved.npz', **save_data)
        
        print(f"\n✅ Processing completed successfully!")
        print(f"💾 Saved file: walking_sequences_improved.npz")
        print(f"📊 Final data shape: {sequences.shape}")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        print("💡 Tip: Try reducing max_frames or increasing skip_frames for better performance")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()