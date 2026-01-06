import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface ConfusionMatrixData {
  tp: number; // True Positive
  fp: number; // False Positive
  tn: number; // True Negative
  fn: number; // False Negative
}

interface ConfusionMatrixCardProps {
  data: ConfusionMatrixData;
  title: string;
}

export function ConfusionMatrixCard({ data, title }: ConfusionMatrixCardProps) {
  const { tp, fp, tn, fn } = data;
  
  // 메트릭 계산
  const accuracy = ((tp + tn) / (tp + tn + fp + fn)) * 100;
  const precision = tp / (tp + fp) * 100;
  const recall = tp / (tp + fn) * 100;
  const f1Score = 2 * (precision * recall) / (precision + recall);

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-lg font-semibold">{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Confusion Matrix 테이블 */}
        <div className="overflow-hidden rounded-lg border">
          <table className="w-full">
            <thead>
              <tr className="bg-muted">
                <th className="p-3 text-left font-medium"></th>
                <th className="p-3 text-center font-medium">예측: Positive</th>
                <th className="p-3 text-center font-medium">예측: Negative</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-t">
                <td className="p-3 font-medium bg-muted">실제: Positive</td>
                <td className="p-3 text-center bg-green-50 text-green-800 font-semibold">
                  TP: {tp.toLocaleString()}
                </td>
                <td className="p-3 text-center bg-red-50 text-red-800 font-semibold">
                  FN: {fn.toLocaleString()}
                </td>
              </tr>
              <tr className="border-t">
                <td className="p-3 font-medium bg-muted">실제: Negative</td>
                <td className="p-3 text-center bg-red-50 text-red-800 font-semibold">
                  FP: {fp.toLocaleString()}
                </td>
                <td className="p-3 text-center bg-green-50 text-green-800 font-semibold">
                  TN: {tn.toLocaleString()}
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* 메트릭 지표들 */}
        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-2">
            <div className="flex justify-between items-center p-3 bg-blue-50 rounded-lg">
              <span className="text-sm font-medium text-blue-800">정확도 (Accuracy)</span>
              <span className="text-lg font-bold text-blue-900">{accuracy.toFixed(2)}%</span>
            </div>
            <div className="flex justify-between items-center p-3 bg-purple-50 rounded-lg">
              <span className="text-sm font-medium text-purple-800">정밀도 (Precision)</span>
              <span className="text-lg font-bold text-purple-900">{precision.toFixed(2)}%</span>
            </div>
          </div>
          <div className="space-y-2">
            <div className="flex justify-between items-center p-3 bg-orange-50 rounded-lg">
              <span className="text-sm font-medium text-orange-800">재현율 (Recall)</span>
              <span className="text-lg font-bold text-orange-900">{recall.toFixed(2)}%</span>
            </div>
            <div className="flex justify-between items-center p-3 bg-green-50 rounded-lg">
              <span className="text-sm font-medium text-green-800">F1-Score</span>
              <span className="text-lg font-bold text-green-900">{f1Score.toFixed(2)}%</span>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}