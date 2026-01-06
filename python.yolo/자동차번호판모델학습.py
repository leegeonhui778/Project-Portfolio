"""
CTC 기반 번호판 OCR 학습 시스템
- 라벨 파싱 개선
- 통합 Accuracy 메트릭
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import re
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# editdistance 대체
try:
    import editdistance
except ImportError:
    def editdistance_eval(s1, s2):
        if len(s1) < len(s2):
            return editdistance_eval(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]
    
    class EditDistance:
        @staticmethod
        def eval(s1, s2):
            return editdistance_eval(s1, s2)
    editdistance = EditDistance()

# ==================== 설정 ====================
class Config:
    data_dir = r"C:\Users\user\Git\dataset"
    batch_size = 16
    num_epochs = 100
    learning_rate = 0.001
    patience = 15
    hidden_size = 256
    num_layers = 2
    img_height = 64
    img_width = 192

# ==================== 유틸리티 ====================
def imread_unicode(filename):
    try:
        with open(filename, "rb") as f:
            bytes_data = bytearray(f.read())
        numpyarray = np.asarray(bytes_data, dtype=np.uint8)
        img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)
        return img
    except:
        return None

def extract_label_from_filename(filename):
    """
    파일명에서 번호판 라벨만 정확히 추출
    예: '06로_8727_09351104.jpg' -> '06로8727'
    """
    stem = Path(filename).stem
    parts = stem.split('_')
    
    if len(parts) >= 2:
        # 앞 두 부분만 합침 (번호판 부분)
        label = parts[0] + parts[1]
        
        # 한국 번호판 패턴 검증 및 추출
        # 패턴: [2-3자리 숫자][한글][4자리 숫자] 또는 [지역명][2-3자리 숫자][한글][4자리 숫자]
        
        # 번호판에서 타임스탬프 제거
        # 예: '06로8727093511043' -> '06로8727'
        
        # 한글을 찾아서 그 이후 4자리까지만 추출
        korean_pattern = r'([0-9]{2,3}[가-힣][0-9]{4})'
        match = re.search(korean_pattern, label)
        if match:
            return match.group(1)
        
        # 지역명 포함 패턴
        region_pattern = r'([가-힣]{2}[0-9]{2,3}[가-힣][0-9]{4})'
        match = re.search(region_pattern, label)
        if match:
            return match.group(1)
        
        # 패턴이 안 맞으면 그냥 앞부분만 (최대 12자)
        return label[:12] if len(label) > 12 else label
    
    return stem

# ==================== 데이터 증강 ====================
class ImageAugmentation:
    def __init__(self, is_train=True):
        self.is_train = is_train
    
    def __call__(self, image):
        if not self.is_train:
            return self.resize_and_normalize(image)
        
        if np.random.random() > 0.5:
            image = self.adjust_brightness(image)
        if np.random.random() > 0.5:
            image = self.adjust_contrast(image)
        if np.random.random() > 0.7:
            image = self.add_gaussian_noise(image)
        if np.random.random() > 0.7:
            image = self.apply_blur(image)
        
        return self.resize_and_normalize(image)
    
    def resize_and_normalize(self, image):
        image = cv2.resize(image, (Config.img_width, Config.img_height))
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        return image
    
    def adjust_brightness(self, image, factor_range=(0.8, 1.2)):
        factor = np.random.uniform(*factor_range)
        image = np.clip(image * factor, 0, 255).astype(np.uint8)
        return image
    
    def adjust_contrast(self, image, factor_range=(0.8, 1.2)):
        factor = np.random.uniform(*factor_range)
        mean = image.mean()
        image = np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)
        return image
    
    def add_gaussian_noise(self, image, std_range=(5, 15)):
        std = np.random.uniform(*std_range)
        noise = np.random.normal(0, std, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return image
    
    def apply_blur(self, image):
        kernel_size = np.random.choice([3, 5])
        image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return image

# ==================== 데이터 로딩 ====================
def load_dataset(data_dir, split='train', max_samples=None):
    data_path = Path(data_dir) / split
    
    if not data_path.exists():
        print(f"⚠️  경로 없음: {data_path}")
        return [], []
    
    image_paths = []
    labels = []
    
    print(f"\n📁 {split} 로딩중...")
    jpg_files = sorted(list(data_path.glob('*.jpg')))  # 정렬하여 일관성 확보
    
    print(f"   전체 파일 수: {len(jpg_files)}")
    
    if max_samples:
        # 랜덤 샘플링 대신 분산된 샘플링
        step = len(jpg_files) // max_samples if len(jpg_files) > max_samples else 1
        jpg_files = jpg_files[::step][:max_samples]
        print(f"   샘플링: {len(jpg_files)}개 (step={step})")
    
    for img_file in tqdm(jpg_files, desc=f"Loading {split}"):
        label = extract_label_from_filename(img_file)
        
        if 4 <= len(label) <= 15:  # 유효한 번호판 길이
            image_paths.append(img_file)
            labels.append(label)
    
    print(f"✅ {split}: {len(image_paths)}개")
    if labels:
        print(f"   샘플: {labels[:5]}")
        print(f"   길이: min={min(len(l) for l in labels)}, max={max(len(l) for l in labels)}")
        print(f"   고유 라벨: {len(set(labels))}개")
    
    return image_paths, labels

def create_vocab(labels):
    chars = set()
    for label in labels:
        chars.update(label)
    
    korean_chars = ['가', '나', '다', '라', '마', '거', '너', '더', '러', '머',
                    '버', '서', '어', '저', '고', '노', '도', '로', '모', '보',
                    '소', '오', '조', '구', '누', '두', '루', '무', '부', '수',
                    '우', '주', '하', '허', '호']
    korean_region = '서울부산대구인천광주대전울산세종경기강원충북충남전북전남경북경남제주'
    
    chars.update(korean_chars)
    chars.update(korean_region)
    chars.update('0123456789')
    
    chars = sorted(list(chars))
    
    char_to_idx = {char: idx + 1 for idx, char in enumerate(chars)}
    char_to_idx['<blank>'] = 0
    
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    
    return char_to_idx, idx_to_char

# ==================== 데이터셋 ====================
class LicensePlateDataset(Dataset):
    def __init__(self, image_paths, labels, char_to_idx, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.char_to_idx = char_to_idx
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = imread_unicode(str(self.image_paths[idx]))
        
        if img is None:
            img = np.zeros((Config.img_height, Config.img_width, 3), dtype=np.uint8)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img = self.transform(img)
        
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        
        label = self.labels[idx]
        encoded = [self.char_to_idx.get(c, 0) for c in label]
        
        return img, torch.LongTensor(encoded), len(encoded), label

def ctc_collate_fn(batch):
    images, targets, target_lengths, labels = zip(*batch)
    images = torch.stack(images, 0)
    targets = torch.cat(targets, 0)
    target_lengths = torch.LongTensor(target_lengths)
    return images, targets, target_lengths, labels

# ==================== 모델 ====================
class CRNN(nn.Module):
    def __init__(self, num_chars, hidden_size=256, num_layers=2):
        super().__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        
        self.rnn = nn.LSTM(512 * 3, hidden_size, num_layers,
                          bidirectional=True, batch_first=True, 
                          dropout=0.3 if num_layers > 1 else 0)
        
        self.fc = nn.Linear(hidden_size * 2, num_chars)
        
    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(0, 2, 1)
        rnn_out, _ = self.rnn(conv)
        output = self.fc(rnn_out)
        return output.permute(1, 0, 2)

# ==================== 학습/평가 ====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, targets, target_lengths, _ in pbar:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        
        outputs = model(images)
        input_lengths = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long).to(device)
        
        loss = criterion(outputs.log_softmax(2), targets, input_lengths, target_lengths)
        
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader)

def decode_predictions(outputs, idx_to_char):
    _, preds = outputs.max(2)
    preds = preds.transpose(1, 0)
    
    decoded = []
    for pred in preds:
        chars = []
        prev = None
        for idx in pred:
            idx = idx.item()
            if idx != 0 and idx != prev:
                chars.append(idx_to_char.get(idx, ''))
            prev = idx
        decoded.append(''.join(chars))
    
    return decoded

def evaluate(model, loader, criterion, device, idx_to_char):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, targets, target_lengths, labels in tqdm(loader, desc='Evaluating'):
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            
            outputs = model(images)
            input_lengths = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long).to(device)
            
            loss = criterion(outputs.log_softmax(2), targets, input_lengths, target_lengths)
            total_loss += loss.item()
            
            preds = decode_predictions(outputs, idx_to_char)
            all_preds.extend(preds)
            all_labels.extend(labels)
    
    # 통합 Accuracy 계산
    exact_match = sum(p == l for p, l in zip(all_preds, all_labels))
    accuracy = exact_match / len(all_preds) if all_preds else 0
    
    return total_loss / len(loader) if len(loader) > 0 else 0, accuracy, all_preds, all_labels

# ==================== 평가 메트릭 ====================
def calculate_metrics(predictions, ground_truths):
    if not predictions:
        return {'accuracy': 0, 'total': 0}
    
    exact_match = sum(p == g for p, g in zip(predictions, ground_truths))
    accuracy = exact_match / len(predictions)
    
    # 문자 단위 정확도
    total_chars = 0
    correct_chars = 0
    for p, g in zip(predictions, ground_truths):
        for i in range(max(len(p), len(g))):
            if i < len(g):
                total_chars += 1
                if i < len(p) and p[i] == g[i]:
                    correct_chars += 1
    char_acc = correct_chars / total_chars if total_chars > 0 else 0
    
    # Edit Distance
    edit_dists = [editdistance.eval(p, g) for p, g in zip(predictions, ground_truths)]
    mean_edit = np.mean(edit_dists)
    
    return {
        'accuracy': accuracy,
        'char_accuracy': char_acc,
        'mean_edit_distance': mean_edit,
        'exact_matches': exact_match,
        'total': len(predictions)
    }

# ==================== 메인 ====================
def main():
    device = torch.device('cpu')
    print(f"🚀 Device: CPU\n")
    
    # 데이터 로드
    print("="*70)
    print("📁 데이터 로딩")
    print("="*70)
    
    train_imgs, train_labels = load_dataset(Config.data_dir, 'train', max_samples=1000)
    val_imgs, val_labels = load_dataset(Config.data_dir, 'val', max_samples=200)
    test_imgs, test_labels = load_dataset(Config.data_dir, 'test', max_samples=200)
    
    if not train_imgs:
        print("\n❌ 학습 데이터 없음!")
        return
    
    print(f"\n📊 총 데이터: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")
    
    # ⚠️ 데이터 검증: 중복 체크
    train_set = set(str(p) for p in train_imgs)
    val_set = set(str(p) for p in val_imgs)
    test_set = set(str(p) for p in test_imgs)
    
    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set
    
    print(f"\n🔍 데이터 중복 검사:")
    print(f"   Train-Val 중복: {len(train_val_overlap)}개")
    print(f"   Train-Test 중복: {len(train_test_overlap)}개")
    print(f"   Val-Test 중복: {len(val_test_overlap)}개")
    
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print(f"   ⚠️  경고: 데이터 중복 발견!")
    
    # 라벨 다양성 체크
    unique_labels = set(train_labels + val_labels + test_labels)
    print(f"\n📊 라벨 다양성:")
    print(f"   고유 라벨 수: {len(unique_labels)}")
    print(f"   총 샘플 수: {len(train_labels) + len(val_labels) + len(test_labels)}")
    print(f"   다양성 비율: {len(unique_labels) / (len(train_labels) + len(val_labels) + len(test_labels)) * 100:.1f}%")
    
    if len(unique_labels) < 10:
        print(f"   ⚠️  경고: 라벨 다양성이 매우 낮습니다!")
        print(f"   고유 라벨: {sorted(unique_labels)}")
    
    # Vocabulary
    all_labels = train_labels + val_labels + test_labels
    char_to_idx, idx_to_char = create_vocab(all_labels)
    num_chars = len(char_to_idx)
    print(f"📚 문자 수: {num_chars}")
    
    # 데이터셋
    train_dataset = LicensePlateDataset(train_imgs, train_labels, char_to_idx, 
                                       ImageAugmentation(is_train=True))
    val_dataset = LicensePlateDataset(val_imgs, val_labels, char_to_idx,
                                     ImageAugmentation(is_train=False))
    test_dataset = LicensePlateDataset(test_imgs, test_labels, char_to_idx,
                                      ImageAugmentation(is_train=False))
    
    train_loader = DataLoader(train_dataset, Config.batch_size, shuffle=True,
                             num_workers=0, collate_fn=ctc_collate_fn)
    val_loader = DataLoader(val_dataset, Config.batch_size, shuffle=False,
                           num_workers=0, collate_fn=ctc_collate_fn)
    test_loader = DataLoader(test_dataset, Config.batch_size, shuffle=False,
                            num_workers=0, collate_fn=ctc_collate_fn)
    
    # 모델
    print("\n🏗️  모델 생성...")
    model = CRNN(num_chars, Config.hidden_size, Config.num_layers).to(device)
    print(f"   파라미터: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=Config.learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=5, verbose=True)
    
    # 학습
    print("\n" + "="*70)
    print("🎯 학습 시작")
    print("="*70 + "\n")
    
    best_acc = -1
    patience_counter = 0
    
    for epoch in range(Config.num_epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{Config.num_epochs}")
        print('='*70)
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, device, idx_to_char)
        
        print(f"\n📊 Loss: Train={train_loss:.4f}, Val={val_loss:.4f}")
        print(f"🎯 Accuracy: {val_acc*100:.2f}% ({sum(p == l for p, l in zip(val_preds, val_labels))}/{len(val_preds)} 정확)")
        
        # 100% 경고
        if val_acc >= 0.99:
            print(f"   ⚠️  경고: Validation Accuracy가 너무 높습니다!")
            print(f"   과적합 또는 데이터 누수 가능성 확인 필요")
        
        if val_preds:
            print(f"\n예측 샘플 (정답 + 오답):")
            correct_samples = [(p, l) for p, l in zip(val_preds, val_labels) if p == l]
            wrong_samples = [(p, l) for p, l in zip(val_preds, val_labels) if p != l]
            
            # 정답 2개
            for i, (pred, label) in enumerate(correct_samples[:2]):
                print(f"  ✓ GT: {label:10s} | Pred: {pred}")
            
            # 오답 3개 (있다면)
            if wrong_samples:
                for i, (pred, label) in enumerate(wrong_samples[:3]):
                    print(f"  ✗ GT: {label:10s} | Pred: {pred}")
            else:
                print(f"  (오답 없음 - 100% 정확)")
        
        scheduler.step(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'model': model.state_dict(),
                'char_to_idx': char_to_idx,
                'idx_to_char': idx_to_char,
                'epoch': epoch,
                'accuracy': best_acc
            }, 'best_model.pth')
            print(f"\n✅ Best model saved! (Acc: {best_acc*100:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= Config.patience:
                print(f"\n⏹️  Early stopping (patience={Config.patience})")
                break
    
    # 테스트
    print("\n" + "="*70)
    print("🧪 최종 테스트")
    print("="*70)
    
    if os.path.exists('best_model.pth'):
        checkpoint = torch.load('best_model.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        print(f"\n✅ Best model loaded (Epoch {checkpoint['epoch']}, Acc: {checkpoint['accuracy']*100:.2f}%)")
    
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device, idx_to_char)
    metrics = calculate_metrics(test_preds, test_labels)
    
    print(f"\n📊 최종 결과:")
    print(f"  🎯 Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  📝 Character Accuracy: {metrics['char_accuracy']*100:.2f}%")
    print(f"  ✏️  Mean Edit Distance: {metrics['mean_edit_distance']:.2f}")
    print(f"  ✅ Exact Matches: {metrics['exact_matches']}/{metrics['total']}")
    
    # 100% 경고
    if metrics['accuracy'] >= 0.99:
        print(f"\n⚠️  경고: Test Accuracy가 {metrics['accuracy']*100:.1f}%로 비정상적으로 높습니다!")
        print(f"   가능한 원인:")
        print(f"   1. Train/Val/Test 데이터가 중복됨")
        print(f"   2. 데이터가 너무 단순함 (패턴이 같음)")
        print(f"   3. 라벨 다양성이 부족함")
    
    if test_preds:
        print(f"\n테스트 샘플:")
        
        # 정답과 오답 분리
        correct = [(p, l) for p, l in zip(test_preds, test_labels) if p == l]
        wrong = [(p, l) for p, l in zip(test_preds, test_labels) if p != l]
        
        print(f"\n정답 샘플 (5개):")
        for pred, label in correct[:5]:
            print(f"  ✓ GT: {label:10s} | Pred: {pred}")
        
        if wrong:
            print(f"\n오답 샘플 (5개):")
            for pred, label in wrong[:5]:
                print(f"  ✗ GT: {label:10s} | Pred: {pred}")
        else:
            print(f"\n오답 없음 (100% 정확) - 데이터 검증 필요!")
    
    print("\n✅ 완료!")
    print(f"💾 모델: best_model.pth")

if __name__ == "__main__":
    main()