import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface CNNModelPerformanceCardProps {
  title: string;
}

export function CNNModelPerformanceCard({ title }: CNNModelPerformanceCardProps) {
  // CNN 모델 성능 데이터
  const modelData = [
    {
      model: 'ResNet18',
      member: '구본욱',
      trainLoss: '3.51',
      trainAccuracy: '99.5%',
      valLoss: '-',
      valAccuracy: '82.3%',
      testAccuracy: '100.0%',
      trainImages: '-',
      valImages: '-',
      testImages: '-'
    },
    {
      model: 'ResNet18',
      member: '석종인',
      trainLoss: '0.0098',
      trainAccuracy: '100.0%',
      valLoss: '0.0211',
      valAccuracy: '98.7%',
      testAccuracy: '100.0%',
      trainImages: '419',
      valImages: '77',
      testImages: '28'
    },
    {
      model: 'ResNet18',
      member: '이건희',
      trainLoss: '-',
      trainAccuracy: '-',
      valLoss: '-',
      valAccuracy: '-',
      testAccuracy: '100.0%',
      trainImages: '-',
      valImages: '-',
      testImages: '-'
    },
    {
      model: 'ResNet18',
      member: '최민규',
      trainLoss: '-',
      trainAccuracy: '-',
      valLoss: '-',
      valAccuracy: '-',
      testAccuracy: '-',
      trainImages: '-',
      valImages: '-',
      testImages: '-'
    }
  ];

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-lg font-semibold">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-muted">
                <th className="p-2 text-left font-medium border-r">CNN Model</th>
                <th className="p-2 text-left font-medium border-r">지표</th>
                <th className="p-2 text-center font-medium border-r">구본욱</th>
                <th className="p-2 text-center font-medium border-r">석종인</th>
                <th className="p-2 text-center font-medium border-r">이건희</th>
                <th className="p-2 text-center font-medium">최민규</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-t">
                <td rowSpan={7} className="p-2 font-medium bg-muted border-r align-top">ResNet18</td>
                <td className="p-2 font-medium bg-blue-50 border-r">Train Loss</td>
                <td className="p-2 text-center border-r">{modelData[0].trainLoss}</td>
                <td className="p-2 text-center border-r">{modelData[1].trainLoss}</td>
                <td className="p-2 text-center border-r">{modelData[2].trainLoss}</td>
                <td className="p-2 text-center">{modelData[3].trainLoss}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-blue-50 border-r">Train Accuracy</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[0].trainAccuracy}</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[1].trainAccuracy}</td>
                <td className="p-2 text-center border-r">{modelData[2].trainAccuracy}</td>
                <td className="p-2 text-center">{modelData[3].trainAccuracy}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-purple-50 border-r">Validation Loss</td>
                <td className="p-2 text-center border-r">{modelData[0].valLoss}</td>
                <td className="p-2 text-center border-r">{modelData[1].valLoss}</td>
                <td className="p-2 text-center border-r">{modelData[2].valLoss}</td>
                <td className="p-2 text-center">{modelData[3].valLoss}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-purple-50 border-r">Validation Accuracy</td>
                <td className="p-2 text-center border-r font-semibold text-orange-700">{modelData[0].valAccuracy}</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[1].valAccuracy}</td>
                <td className="p-2 text-center border-r">{modelData[2].valAccuracy}</td>
                <td className="p-2 text-center">{modelData[3].valAccuracy}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-green-50 border-r">Test Accuracy</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[0].testAccuracy}</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[1].testAccuracy}</td>
                <td className="p-2 text-center border-r font-semibold text-green-700">{modelData[2].testAccuracy}</td>
                <td className="p-2 text-center">{modelData[3].testAccuracy}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-gray-50 border-r">Images Evaluated (Train)</td>
                <td className="p-2 text-center border-r">{modelData[0].trainImages}</td>
                <td className="p-2 text-center border-r">{modelData[1].trainImages}</td>
                <td className="p-2 text-center border-r">{modelData[2].trainImages}</td>
                <td className="p-2 text-center">{modelData[3].trainImages}</td>
              </tr>
              <tr className="border-t">
                <td className="p-2 font-medium bg-gray-50 border-r">Images Evaluated (Val/Test)</td>
                <td className="p-2 text-center border-r">-</td>
                <td className="p-2 text-center border-r">77 / 28</td>
                <td className="p-2 text-center border-r">-</td>
                <td className="p-2 text-center">-</td>
              </tr>
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}