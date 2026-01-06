
import { ConfusionMatrixCard } from '@/components/ConfusionMatrixCard';
import { YOLOPerformanceCard } from '@/components/YOLOPerformanceCard';
import { CNNModelPerformanceCard } from '@/components/CNNModelPerformanceCard';

// Confusion Matrix 샘플 데이터
const confusionMatrixData = {
  tp: 850,  // True Positive
  fp: 120,  // False Positive
  tn: 920,  // True Negative
  fn: 110,  // False Negative
};

const Dashboard = () => {
  return (
    <div className="p-6 space-y-6">
      {/* 헤더 */}
      <div className="flex flex-col gap-2">
        <h1 className="text-3xl font-bold text-foreground">대시보드</h1>
        <p className="text-muted-foreground">AI 모델 성능 분석 및 예측 결과를 확인하세요</p>
      </div>

      {/* 모델 성능 분석 섹션 */}
      <div className="space-y-6">
        <YOLOPerformanceCard 
          title="YOLO 모델 성능 분석"
        />
        
        <CNNModelPerformanceCard 
          title="CNN 모델 성능 비교 (ResNet18)"
        />
        
        <ConfusionMatrixCard 
          data={confusionMatrixData}
          title="예측 모델 성능 평가"
        />
      </div>
    </div>
  );
};

export default Dashboard;
