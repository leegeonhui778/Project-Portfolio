import os
import glob

# 라벨 디렉토리
label_dir = r"C:\Users\user\Git\python.yolo\car"

def check_all_classes():
    """모든 라벨 파일의 클래스 번호를 확인"""
    txt_files = glob.glob(os.path.join(label_dir, "*.txt"))
    all_classes = set()
    problem_files = []
    
    print("🔍 모든 라벨 파일 검사 중...")
    
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        try:
                            class_id = int(parts[0])
                            all_classes.add(class_id)
                            
                            # 0-4 범위를 벗어나는 클래스 발견
                            if class_id > 4:
                                problem_files.append((txt_file, line_num, class_id, line.strip()))
                        except ValueError:
                            continue
        except Exception as e:
            print(f"❌ 파일 읽기 실패 {txt_file}: {e}")
    
    print(f"\n📊 발견된 모든 클래스: {sorted(all_classes)}")
    
    if problem_files:
        print(f"\n🚨 문제 파일들 ({len(problem_files)}개):")
        for file_path, line_num, class_id, line_content in problem_files[:10]:  # 처음 10개만 표시
            filename = os.path.basename(file_path)
            print(f"  {filename}:{line_num} -> 클래스 {class_id}: {line_content}")
        
        if len(problem_files) > 10:
            print(f"  ... 및 {len(problem_files) - 10}개 더")
            
        return problem_files
    else:
        print("✅ 모든 클래스가 0-4 범위에 있습니다.")
        return []

def fix_all_labels():
    """모든 문제가 되는 클래스를 0으로 변경"""
    remap_dict = {15: 0, 16: 0, 17: 0, 18: 0, 19: 0}
    txt_files = glob.glob(os.path.join(label_dir, "*.txt"))
    changed_files = 0
    
    for txt_file in txt_files:
        new_lines = []
        changed = False
        
        try:
            with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        try:
                            class_id = int(parts[0])
                            # 5 이상의 모든 클래스를 0으로 변경
                            if class_id >= 5:
                                parts[0] = '0'
                                changed = True
                        except ValueError:
                            pass
                    new_lines.append(' '.join(parts) if parts else '')
            
            if changed:
                with open(txt_file, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(new_lines))
                changed_files += 1
                print(f"✅ 수정됨: {os.path.basename(txt_file)}")
                
        except Exception as e:
            print(f"❌ 수정 실패 {txt_file}: {e}")
    
    print(f"\n🔄 총 {changed_files}개 파일이 수정되었습니다.")

if __name__ == "__main__":
    print("=" * 50)
    problem_files = check_all_classes()
    
    if problem_files:
        print("\n" + "=" * 50)
        print("🔧 문제가 있는 라벨들을 수정합니다...")
        fix_all_labels()
        
        print("\n" + "=" * 50)
        print("🔍 수정 후 재검사...")
        check_all_classes()
    
    print("\n✨ 이제 labelImg를 사용할 수 있습니다!")