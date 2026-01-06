import cv2 #
import mediapipe as mp

def extract_pose_landmarks(video_path):
    """
    비디오 파일에서 각 프레임별로 인체 주요 관절의 좌표를 추출합니다.
    
    Args:
        video_path (str): 분석할 비디오 파일의 경로.
    """
    # MediaPipe Pose 모델 초기화
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5)
    
    # MediaPipe 그리기 유틸리티 초기화
    mp_drawing = mp.solutions.drawing_utils
    
    # 비디오 파일 열기
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"오류: '{video_path}' 파일을 열 수 없습니다. 파일 경로와 비디오 포맷(.mp4, .avi 등)을 확인해주세요.")
        return
    
    frame_count = 0
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break
        
        frame_count += 1
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            print(f"--- 프레임 #{frame_count} ---")
            print("3D 랜드마크 (x, y, z):")
            for idx, landmark in enumerate(results.pose_world_landmarks.landmark):
                print(f"  {mp_pose.PoseLandmark(idx).name}: (x: {landmark.x:.4f}, y: {landmark.y:.4f}, z: {landmark.z:.4f})")
            
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS)
        
        cv2.imshow('MediaPipe Pose Estimation', image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()

if __name__ == '__main__':
    # 올바른 파일명으로 수정: .fbx.mp4
    video_file_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
    
    extract_pose_landmarks(video_file_path)