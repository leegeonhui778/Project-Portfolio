import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface YOLOPerformanceCardProps {
  title: string;
}

export function YOLOPerformanceCard({ title }: YOLOPerformanceCardProps) {
  // YOLO 모델 성능 데이터 (작업자별 요약 및 클래스별 상세)
  const operators = ['구본욱','석종인','이건희','최민규'] as const;
  type Operator = typeof operators[number];

  type Metric = {
    precision?: number;
    recall?: number;
    mAP50?: number;
    mAP5095?: number;
  };

  type ClassRow = { className: string } & Metric;

  const classMetrics: Record<Operator, ClassRow[]> = {
    '구본욱': [
      { className: 'bad-broken_large' },
      { className: 'bad-broken_small' },
      { className: 'bad-contamination' },
      { className: 'bottle-good' },
    ],
    '석종인': [
      { className: 'bad-broken_large', precision: 1.0, recall: 0.976, mAP50: 0.995, mAP5095: 0.989 },
      { className: 'bad-broken_small', precision: 0.862, recall: 1.0, mAP50: 0.995, mAP5095: 0.995 },
      { className: 'bad-contamination', precision: 0.94, recall: 1.0, mAP50: 0.995, mAP5095: 0.995 },
      { className: 'bottle-good', precision: 0.991, recall: 1.0, mAP50: 0.995, mAP5095: 0.995 },
    ],
    '이건희': [
      { className: 'bad-broken_large', precision: 1.0, recall: 0.967, mAP50: 0.995, mAP5095: 0.995 },
      { className: 'bad-broken_small', precision: 0.956, recall: 1.0, mAP50: 0.995, mAP5095: 0.995 },
      { className: 'bad-contamination', precision: 0.992, recall: 1.0, mAP50: 0.995, mAP5095: 0.995 },
      { className: 'bottle-good', precision: 0.984, recall: 0.989, mAP50: 0.995, mAP5095: 0.995 },
    ],
    '최민규': [
      { className: 'bad-broken_large' },
      { className: 'bad-broken_small' },
      { className: 'bad-contamination' },
      { className: 'bottle-good' },
    ],
  };

  const formatPct = (n?: number) => (typeof n === 'number' ? `${(n * 100).toFixed(2)}%` : '-');

  const average = (values: (number | undefined)[]) => {
    const nums = values.filter((v): v is number => typeof v === 'number');
    if (!nums.length) return undefined;
    return nums.reduce((a, b) => a + b, 0) / nums.length;
  };

  const summaryByOperator: Record<Operator, Metric> = operators.reduce((acc, op) => {
    const rows = classMetrics[op];
    acc[op] = {
      precision: average(rows.map(r => r.precision)),
      recall: average(rows.map(r => r.recall)),
      mAP50: average(rows.map(r => r.mAP50)),
      mAP5095: average(rows.map(r => r.mAP5095)),
    };
    return acc;
  }, {} as Record<Operator, Metric>);

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-lg font-semibold">{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* 전체 모델 성능 지표 */}
          <div>
            <h4 className="text-md font-semibold mb-3 text-foreground">YOLO모델 성능 지표</h4>
            <div className="overflow-hidden rounded-lg border">
              <table className="w-full">
                <thead>
                  <tr className="bg-muted">
                    <th className="p-3 text-left font-medium">지표</th>
                    {operators.map((op) => (
                      <th key={op} className="p-3 text-center font-medium">{op}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr className="border-t">
                    <td className="p-3 font-medium">Precision (정밀도)</td>
                    {operators.map((op) => (
                      <td key={op} className="p-3 text-center">{formatPct(summaryByOperator[op]?.precision)}</td>
                    ))}
                  </tr>
                  <tr className="border-t">
                    <td className="p-3 font-medium">Recall (재현율)</td>
                    {operators.map((op) => (
                      <td key={op} className="p-3 text-center">{formatPct(summaryByOperator[op]?.recall)}</td>
                    ))}
                  </tr>
                  <tr className="border-t">
                    <td className="p-3 font-medium">mAP@0.5 (평균 정확도)</td>
                    {operators.map((op) => (
                      <td key={op} className="p-3 text-center">{formatPct(summaryByOperator[op]?.mAP50)}</td>
                    ))}
                  </tr>
                  <tr className="border-t">
                    <td className="p-3 font-medium">mAP@0.5:0.95 (평균 정확도)</td>
                    {operators.map((op) => (
                      <td key={op} className="p-3 text-center">{formatPct(summaryByOperator[op]?.mAP5095)}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

        {/* 클래스별 성능 분석 */}
        <div>
          <h4 className="text-md font-semibold mb-3 text-foreground">클래스별 성능 지표</h4>
          <div className="overflow-hidden rounded-lg border">
            <table className="w-full">
              <thead>
                <tr className="bg-muted">
                  <th className="p-3 text-left font-medium">작업자</th>
                  <th className="p-3 text-left font-medium">클래스</th>
                  <th className="p-3 text-center font-medium">Precision</th>
                  <th className="p-3 text-center font-medium">Recall</th>
                  <th className="p-3 text-center font-medium">mAP@0.5</th>
                  <th className="p-3 text-center font-medium">mAP@0.5:0.95</th>
                </tr>
              </thead>
              <tbody>
                {operators.map((op) => {
                  const rows = classMetrics[op];
                  return rows.map((row, idx) => (
                    <tr key={`${op}-${row.className}-${idx}`} className="border-t">
                      {idx === 0 && (
                        <td className="p-3 font-medium align-top" rowSpan={rows.length}>
                          {op}
                        </td>
                      )}
                      <td className="p-3">{row.className}</td>
                      <td className="p-3 text-center">{formatPct(row.precision)}</td>
                      <td className="p-3 text-center">{formatPct(row.recall)}</td>
                      <td className="p-3 text-center">{formatPct(row.mAP50)}</td>
                      <td className="p-3 text-center">{formatPct(row.mAP5095)}</td>
                    </tr>
                  ));
                })}
              </tbody>
            </table>
          </div>
        </div>
       </CardContent>
     </Card>
   );
 }
