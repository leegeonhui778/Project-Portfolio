import cv2
import numpy as np
from ultralytics import YOLO
import json

class COCOKeypointExtractor:
    def __init__(self):
        """YOLO11n-Pose 모델을 사용한 COCO Keypoint 추출기 초기화"""
        print("YOLO11n-Pose 모델 로딩 중...")
        self.model = YOLO("yolo11n-pose.pt")  # YOLO11n-Pose 가중치
        print("모델 로딩 완료!")
        
        # COCO 17 Keypoints 정의
        self.coco_keypoints = [
            "nose",           # 0
            "left_eye",       # 1  
            "right_eye",      # 2
            "left_ear",       # 3
            "right_ear",      # 4
            "left_shoulder",  # 5
            "right_shoulder", # 6
            "left_elbow",     # 7
            "right_elbow",    # 8
            "left_wrist",     # 9
            "right_wrist",    # 10
            "left_hip",       # 11
            "right_hip",      # 12
            "left_knee",      # 13
            "right_knee",     # 14
            "left_ankle",     # 15
            "right_ankle"     # 16
        ]
        
        # COCO Keypoint 연결선 정의 (스켈레톤)
        self.skeleton = [
            [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # 다리
            [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # 몸통-팔
            [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # 팔-얼굴  
            [2, 4], [3, 5], [4, 6], [5, 7]                    # 얼굴-어깨
        ]
    
    def extract_keypoints_from_video(self, video_path, output_json=None, confidence_threshold=0.3):
        """
        MP4 비디오에서 COCO Keypoint를 추출하고 출력
        
        Args:
            video_path (str): 입력 MP4 비디오 파일 경로
            output_json (str): JSON 출력 파일 경로 (선택사항)
            confidence_threshold (float): 키포인트 신뢰도 임계값
        """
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
        
        print(f"\n📹 비디오 정보:")
        print(f"   파일: {video_path}")
        print(f"   해상도: {frame_width} x {frame_height}")
        print(f"   FPS: {fps:.2f}")
        print(f"   총 프레임: {total_frames}")
        print(f"   재생시간: {total_frames/fps:.2f}초")
        
        # 결과 저장을 위한 딕셔너리
        video_keypoints = {
            "video_info": {
                "width": frame_width,
                "height": frame_height,
                "fps": fps,
                "total_frames": total_frames,
                "duration": total_frames/fps
            },
            "frames": []
        }
        
        frame_idx = 0
        print(f"\n🔍 COCO Keypoint 추출 시작...")
        print("=" * 60)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO11n-Pose로 키포인트 예측
            results = self.model(frame, verbose=False)
            
            # 프레임별 키포인트 데이터 처리
            frame_data = self._process_frame_keypoints(
                results, frame_idx, frame_width, frame_height, fps, confidence_threshold
            )
            
            # 결과에 추가
            video_keypoints["frames"].append(frame_data)
            
            # 콘솔에 키포인트 출력
            self._print_frame_keypoints(frame_data, frame_idx)
            
            frame_idx += 1
            
            # 진행상황 출력
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"\n진행률: {progress:.1f}% ({frame_idx}/{total_frames})")
        
        cap.release()
        
        # JSON 파일로 저장 (선택사항)
        if output_json:
            with open(output_json, 'w', encoding='utf-8') as f:
                json.dump(video_keypoints, f, indent=2, ensure_ascii=False)
            print(f"\n💾 키포인트 데이터가 '{output_json}'에 저장되었습니다.")
        
        # 요약 정보 출력
        self._print_summary(video_keypoints)
        
        return video_keypoints
    
    def _process_frame_keypoints(self, results, frame_idx, frame_width, frame_height, fps, confidence_threshold):
        """한 프레임의 키포인트 데이터를 처리"""
        frame_data = {
            "frame": frame_idx,
            "timestamp": frame_idx / fps,
            "people": []
        }
        
        for result in results:
            if result.keypoints is not None and len(result.keypoints.data) > 0:
                # 각 검출된 사람별로 키포인트 처리
                for person_idx, keypoints in enumerate(result.keypoints.data):
                    person_data = {
                        "person_id": person_idx,
                        "keypoints": [],
                        "bbox": None
                    }
                    
                    # 17개 COCO 키포인트 처리
                    for kp_idx, (x, y, conf) in enumerate(keypoints):
                        keypoint_name = self.coco_keypoints[kp_idx]
                        x_pixel = float(x)
                        y_pixel = float(y)
                        confidence = float(conf)
                        
                        # 정규화된 좌표 (0-1 범위)
                        x_norm = x_pixel / frame_width if frame_width > 0 else 0
                        y_norm = y_pixel / frame_height if frame_height > 0 else 0
                        
                        # 신뢰도가 임계값 미만이면 invisible로 설정
                        visible = 2 if confidence >= confidence_threshold else 0
                        
                        keypoint_data = {
                            "id": kp_idx,
                            "name": keypoint_name,
                            "x": x_pixel,
                            "y": y_pixel,
                            "x_norm": x_norm,
                            "y_norm": y_norm,
                            "confidence": confidence,
                            "visible": visible  # 0: not visible, 1: occluded, 2: visible
                        }
                        
                        person_data["keypoints"].append(keypoint_data)
                    
                    # 바운딩 박스 정보 (있는 경우)
                    if hasattr(result, 'boxes') and result.boxes is not None:
                        if len(result.boxes.data) > person_idx:
                            bbox = result.boxes.data[person_idx][:4].tolist()
                            person_data["bbox"] = {
                                "x1": float(bbox[0]),
                                "y1": float(bbox[1]), 
                                "x2": float(bbox[2]),
                                "y2": float(bbox[3])
                            }
                    
                    frame_data["people"].append(person_data)
        
        return frame_data
    
    def _print_frame_keypoints(self, frame_data, frame_idx):
        """프레임별 키포인트를 콘솔에 출력"""
        print(f"\n📍 프레임 #{frame_idx} (시간: {frame_data['timestamp']:.2f}초)")
        
        if not frame_data["people"]:
            print("   👤 검출된 사람 없음")
            return
        
        for person_idx, person in enumerate(frame_data["people"]):
            print(f"   👤 사람 #{person_idx + 1}:")
            
            # 바운딩 박스 정보
            if person["bbox"]:
                bbox = person["bbox"]
                print(f"      📦 바운딩 박스: ({bbox['x1']:.0f}, {bbox['y1']:.0f}) - ({bbox['x2']:.0f}, {bbox['y2']:.0f})")
            
            # 키포인트 정보 (신뢰도가 높은 것만 출력)
            visible_keypoints = [kp for kp in person["keypoints"] if kp["confidence"] > 0.3]
            print(f"      🔍 검출된 키포인트: {len(visible_keypoints)}/17")
            
            # 주요 키포인트만 출력 (공간 절약)
            important_keypoints = ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"]
            for kp in person["keypoints"]:
                if kp["name"] in important_keypoints and kp["confidence"] > 0.3:
                    print(f"         {kp['name']:15}: ({kp['x']:6.1f}, {kp['y']:6.1f}) 신뢰도: {kp['confidence']:.3f}")
    
    def _print_summary(self, video_keypoints):
        """전체 비디오 키포인트 요약 정보 출력"""
        print("\n" + "=" * 60)
        print("📊 COCO Keypoint 추출 요약")
        print("=" * 60)
        
        total_frames = len(video_keypoints["frames"])
        total_people_detected = sum(len(frame["people"]) for frame in video_keypoints["frames"])
        frames_with_people = sum(1 for frame in video_keypoints["frames"] if frame["people"])
        
        print(f"📹 비디오 정보:")
        print(f"   총 프레임: {total_frames}")
        print(f"   사람이 검출된 프레임: {frames_with_people} ({frames_with_people/total_frames*100:.1f}%)")
        print(f"   총 검출된 사람 수: {total_people_detected}")
        print(f"   평균 사람 수/프레임: {total_people_detected/total_frames:.2f}")
        
        # 키포인트별 검출률 계산
        keypoint_detection_rates = {}
        for keypoint_name in self.coco_keypoints:
            total_detections = 0
            total_possible = 0
            
            for frame in video_keypoints["frames"]:
                for person in frame["people"]:
                    total_possible += 1
                    for kp in person["keypoints"]:
                        if kp["name"] == keypoint_name and kp["confidence"] > 0.3:
                            total_detections += 1
                            break
            
            detection_rate = (total_detections / total_possible * 100) if total_possible > 0 else 0
            keypoint_detection_rates[keypoint_name] = detection_rate
        
        print(f"\n🦴 키포인트별 검출률:")
        for keypoint_name, rate in keypoint_detection_rates.items():
            print(f"   {keypoint_name:15}: {rate:5.1f}%")
        
        avg_detection_rate = np.mean(list(keypoint_detection_rates.values()))
        print(f"\n   평균 검출률: {avg_detection_rate:.1f}%")
    
    def visualize_keypoints(self, video_path, output_video_path=None, show_live=True):
        """
        키포인트를 시각화하여 보여주기
        
        Args:
            video_path (str): 입력 비디오 파일 경로
            output_video_path (str): 출력 비디오 파일 경로 (선택사항)
            show_live (bool): 실시간 화면 표시 여부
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
        
        print(f"\n🎥 키포인트 시각화 시작... (q키로 종료)")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO로 키포인트 예측 및 시각화
            results = self.model(frame, verbose=False)
            annotated_frame = results[0].plot()
            
            # 실시간 화면 표시
            if show_live:
                cv2.imshow('YOLO11n-Pose COCO Keypoints', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # 비디오 파일로 저장
            if output_video_path:
                out.write(annotated_frame)
        
        cap.release()
        if output_video_path:
            out.release()
        cv2.destroyAllWindows()
        
        print("✅ 키포인트 시각화 완료!")


def main():
    """메인 실행 함수"""
    print("🤖 YOLO11n-Pose COCO Keypoint 추출기")
    print("=" * 50)
    
    # 키포인트 추출기 초기화
    extractor = COCOKeypointExtractor()
    
    # 비디오 파일 경로 설정
    video_path = r'C:\Users\602-22\Git\3206888-uhd_3840_2160_30fps.mp4'
    
    # 키포인트 추출 및 출력
    keypoints_data = extractor.extract_keypoints_from_video(
        video_path=video_path,
        output_json='coco_keypoints.json',  # JSON 파일로 저장
        confidence_threshold=0.3
    )
    
    if keypoints_data:
        # 시각화 옵션
        visualize = input("\n🎬 키포인트 시각화를 보시겠습니까? (y/n): ")
        if visualize.lower() == 'y':
            extractor.visualize_keypoints(
                video_path=video_path,
                output_video_path='keypoints_visualization.mp4',
                show_live=True
            )


if __name__ == "__main__":
    main()