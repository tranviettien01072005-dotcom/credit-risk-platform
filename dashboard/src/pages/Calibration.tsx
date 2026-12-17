import { useState } from 'react';
import { Chart } from '../components/Chart';
import { Badge, Card, DataTable, EmptyState, PageHeader, type Column } from '../components/ui';
import { metric, num } from '../lib/format';
import type { CalibrationMethodRow, CalibrationPoint, CalibrationSummaryRow, DashboardData } from '../types';

export function CalibrationPage({ data }: { data: DashboardData }) {
  const cal = data.calibration;
  const summary = cal.summary ?? [];
  const curves = cal.curves ?? {};
  const methods = cal.methods ?? [];
  const championModel = summary.find((r) => r.role === 'champion')?.model ?? summary[0]?.model ?? Object.keys(curves)[0] ?? '';
  const [model, setModel] = useState(championModel);
  const activeModel = curves[model] ? model : Object.keys(curves)[0] ?? '';
  const points: CalibrationPoint[] = curves[activeModel] ?? [];

  if (!cal.available) {
    return (
      <>
        <PageHeader title="Hiệu chỉnh xác suất" subtitle="Độ tin cậy của xác suất dự báo." />
        <Card title="Calibration không khả dụng">
          <EmptyState title="Không có dữ liệu calibration">
            {cal.reason ?? 'Pipeline chưa tạo calibration curves cho lần chạy này.'}
          </EmptyState>
        </Card>
      </>
    );
  }

  const cols: Array<Column<CalibrationSummaryRow>> = [
    {
      key: 'model',
      header: 'Mô hình',
      render: (r) => (
        <span className="model-cell">
          <span className="mono">{r.model}</span>
          {r.role === 'champion' && <Badge tone="navy">champion</Badge>}
        </span>
      ),
      sortValue: (r) => r.model,
    },
    { key: 'brier', header: 'Brier', align: 'right', render: (r) => metric(r.brier, 4), sortValue: (r) => r.brier },
    { key: 'ece', header: 'ECE', align: 'right', render: (r) => metric(r.ece, 4), sortValue: (r) => r.ece },
    { key: 'intercept', header: 'Cal. intercept', align: 'right', render: (r) => metric(r.cal_intercept, 3), sortValue: (r) => r.cal_intercept },
    { key: 'slope', header: 'Cal. slope', align: 'right', render: (r) => metric(r.cal_slope, 3), sortValue: (r) => r.cal_slope },
    { key: 'logloss', header: 'Log loss', align: 'right', render: (r) => metric(r.logloss, 4), sortValue: (r) => r.logloss },
    { key: 'auc', header: 'ROC-AUC', align: 'right', render: (r) => metric(r.roc_auc, 4), sortValue: (r) => r.roc_auc },
  ];

  const methodCols: Array<Column<CalibrationMethodRow>> = [
    { key: 'method', header: 'Phương pháp', render: (r) => <Badge tone={r.method === 'none' ? 'neutral' : 'info'}>{r.method}</Badge>, sortValue: (r) => r.method },
    { key: 'brier', header: 'Brier', align: 'right', render: (r) => metric(r.brier, 4), sortValue: (r) => r.brier },
    { key: 'ece', header: 'ECE', align: 'right', render: (r) => metric(r.ece, 4), sortValue: (r) => r.ece },
    { key: 'logloss', header: 'Log loss', align: 'right', render: (r) => metric(r.logloss, 4), sortValue: (r) => r.logloss },
    { key: 'intercept', header: 'Cal. intercept', align: 'right', render: (r) => metric(r.cal_intercept, 3), sortValue: (r) => r.cal_intercept },
    { key: 'slope', header: 'Cal. slope', align: 'right', render: (r) => metric(r.cal_slope, 3), sortValue: (r) => r.cal_slope },
  ];

  return (
    <>
      <PageHeader title="Hiệu chỉnh xác suất" subtitle="So sánh PD dự báo với tỷ lệ nợ xấu quan sát theo từng dải." />

      <Card title="Bảng tổng hợp" subtitle="Brier/ECE thấp tốt; intercept ≈ 0 và slope ≈ 1 là hiệu chuẩn lý tưởng">
        <DataTable
          caption="Bảng tổng hợp calibration"
          rows={summary}
          rowKey={(r) => r.model}
          initialSort={{ key: 'brier', dir: 'asc' }}
          columns={cols}
        />
        <p className="note">
          Calibration slope &lt; 1 thường cho thấy dự báo quá phân tán (over-confident); intercept âm cho thấy PD bị đẩy lên quá cao.
        </p>
      </Card>

      <div className="grid-2">
        <Card
          title="Đường cong hiệu chỉnh"
          subtitle={activeModel ? `Mô hình ${activeModel} · observed vs mean predicted` : 'Chọn mô hình'}
          actions={
            <label className="inline-field">
              <span>Mô hình</span>
              <select value={activeModel} onChange={(e) => setModel(e.target.value)}>
                {Object.keys(curves).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </label>
          }
        >
          {points.length === 0 ? (
            <EmptyState title="Không có curve">Mô hình này không có dữ liệu calibration.</EmptyState>
          ) : (
            <Chart
              ariaLabel="Biểu đồ reliability curve observed so với mean predicted"
              height={380}
              data={[
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Observed',
                  x: points.map((p) => p.mean_predicted),
                  y: points.map((p) => p.observed),
                  customdata: points.map((p) => p.count),
                  marker: { size: 8, color: '#535bd6' },
                  line: { width: 2, color: '#535bd6' },
                  hovertemplate: 'Predicted %{x:.2%}<br>Observed %{y:.2%}<br>n=%{customdata}<extra></extra>',
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Lý tưởng y = x',
                  x: [0, 1],
                  y: [0, 1],
                  line: { dash: 'dash', color: '#94a3b8', width: 1.5 },
                  hoverinfo: 'skip',
                },
              ]}
              layout={{
                xaxis: { title: { text: 'Mean predicted PD' }, tickformat: '.0%', range: [0, 1], gridcolor: '#e7edf5' },
                yaxis: { title: { text: 'Observed bad rate' }, tickformat: '.0%', range: [0, 1], gridcolor: '#e7edf5' },
                margin: { l: 60, r: 16, t: 12, b: 52 },
                legend: { orientation: 'h', y: 1.1, x: 0 },
              }}
            />
          )}
        </Card>

        <Card title="Khoảng cách theo bin" subtitle="Observed − predicted (dương: mô hình dự báo thấp hơn thực tế)">
          {points.length === 0 ? (
            <EmptyState title="Không có dữ liệu bin" />
          ) : (
            <Chart
              ariaLabel="Biểu đồ cột khoảng cách calibration theo bin"
              height={380}
              data={[
                {
                  type: 'bar',
                  x: points.map((p) => String(p.bin)),
                  y: points.map((p) => p.gap),
                  customdata: points.map((p) => [p.count, p.mean_predicted, p.observed]),
                  marker: {
                    color: points.map((p) => (p.gap >= 0 ? '#c2410c' : '#535bd6')),
                  },
                  hovertemplate:
                    'Bin %{x}<br>Gap %{y:+.2%}<br>n=%{customdata[0]} · pred %{customdata[1]:.2%} · obs %{customdata[2]:.2%}<extra></extra>',
                },
              ]}
              layout={{
                xaxis: { title: { text: 'Bin' }, gridcolor: '#e7edf5' },
                yaxis: { title: { text: 'Gap' }, tickformat: '.0%', gridcolor: '#e7edf5', zeroline: true, zerolinecolor: '#64748b' },
                margin: { l: 60, r: 16, t: 12, b: 52 },
                showlegend: false,
              }}
            />
          )}
        </Card>
      </div>

      {methods.length > 0 && (
        <Card
          title="So sánh phương pháp hiệu chỉnh (champion)"
          subtitle="Fit trên validation split từ xác suất gốc chưa hiệu chỉnh · đánh giá trên test split"
        >
          <DataTable
            caption="So sánh không hiệu chỉnh, Platt (sigmoid) và isotonic"
            rows={methods}
            rowKey={(r) => r.method}
            initialSort={{ key: 'brier', dir: 'asc' }}
            columns={methodCols}
          />
          <p className="note">
            Platt (sigmoid) ánh xạ mượt theo logistic trên logit(p); isotonic dùng hàm bậc thang đơn điệu linh hoạt hơn nhưng dễ overfit khi mẫu nhỏ.
          </p>
        </Card>
      )}

      <Card title="Ghi chú" subtitle="Calibration trên test split">
        <p className="note">
          Reliability curve dùng {num(points.reduce((s, p) => s + p.count, 0))} hồ sơ trong {points.length} bin. ECE là trung bình có trọng số
          của |observed − predicted|. Với dữ liệu tổng hợp nhỏ, các bin có thể rất mỏng nên đừng diễn giải quá mức.
        </p>
      </Card>
    </>
  );
}
