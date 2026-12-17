import { Chart } from '../components/Chart';
import { Badge, Callout, Card, DataTable, EmptyState, Kpi, PageHeader, type Column } from '../components/ui';
import { bandTone, int, metric, num, pct1 } from '../lib/format';
import type { DashboardData, MonthlyVintage } from '../types';

const PERF_PAIRS: Array<{ label: string; ref: string; act: string; digits: number; lowerIsBetter?: boolean }> = [
  { label: 'ROC-AUC', ref: 'roc_auc_reference', act: 'roc_auc_actual', digits: 4 },
  { label: 'KS', ref: 'ks_reference', act: 'ks_actual', digits: 4 },
  { label: 'Brier', ref: 'brier_reference', act: 'brier_actual', digits: 4, lowerIsBetter: true },
  { label: 'Mean PD', ref: 'mean_pd_reference', act: 'mean_pd_actual', digits: 4 },
  { label: 'Bad rate', ref: 'bad_rate_reference', act: 'bad_rate_actual', digits: 4, lowerIsBetter: true },
];

const monthlyCols: Array<Column<MonthlyVintage>> = [
  { key: 'period', header: 'Kỳ', render: (r) => String(r.period), sortValue: (r) => r.period },
  { key: 'n', header: 'Số hồ sơ', align: 'right', render: (r) => int(r.n), sortValue: (r) => r.n },
  { key: 'obs', header: 'Bad rate quan sát', align: 'right', render: (r) => pct1(r.observed_bad_rate), sortValue: (r) => r.observed_bad_rate },
  { key: 'pred', header: 'PD dự báo TB', align: 'right', render: (r) => pct1(r.mean_predicted_pd), sortValue: (r) => r.mean_predicted_pd },
  { key: 'gap', header: 'Calibration gap', align: 'right', render: (r) => pct1(r.calibration_gap), sortValue: (r) => r.calibration_gap },
  { key: 'auc', header: 'ROC-AUC', align: 'right', render: (r) => metric(r.roc_auc, 3), sortValue: (r) => r.roc_auc },
  { key: 'gini', header: 'Gini', align: 'right', render: (r) => metric(r.gini, 3), sortValue: (r) => r.gini },
  { key: 'appr', header: 'Tỷ lệ duyệt', align: 'right', render: (r) => pct1(r.approval_rate), sortValue: (r) => r.approval_rate },
];

export function MonitoringPage({ data }: { data: DashboardData }) {
  const m = data.monitoring;

  if (!m) {
    return (
      <>
        <PageHeader title="Giám sát mô hình" subtitle="PSI/CSI và suy giảm hiệu năng theo thời gian." />
        <Card title="Chưa có dữ liệu monitoring">
          <EmptyState title="Monitoring không khả dụng">
            Payload không chứa monitoring summary. Chạy <span className="mono">python -m crip monitor</span> sau khi train để tạo báo cáo
            PSI/CSI và vintage.
          </EmptyState>
          <p className="note">Dashboard vẫn hoạt động; trang này sẽ tự hiển thị khi API trả về monitoring.</p>
        </Card>
      </>
    );
  }

  const perfRows = PERF_PAIRS.map((p) => {
    const ref = m.performance[p.ref] ?? null;
    const act = m.performance[p.act] ?? null;
    return { ...p, ref, act, delta: ref !== null && act !== null ? act - ref : null };
  });

  const csiSorted = [...m.psi_bands].sort((a, b) => b.csi - a.csi).slice(0, 15);
  const vintage = { ...m.vintage, ...m.vintage.oot };
  const monthly = vintage.monthly ?? [];

  return (
    <>
      <PageHeader
        title="Giám sát mô hình"
        subtitle={`${m.model} · reference ${m.reference} → actual ${m.actual}`}
      >
        <Badge tone={bandTone(m.score_psi_band)}>Score PSI: {m.score_psi_band}</Badge>
      </PageHeader>

      <div className="kpi-grid">
        <Kpi
          label="Score PSI"
          sublabel="Population Stability Index"
          value={num(m.score_psi, 4)}
          badge={<Badge tone={bandTone(m.score_psi_band)}>{m.score_psi_band}</Badge>}
        />
        <Kpi label="Feature CSI > 0,10" sublabel="Cần theo dõi" value={int(m.n_features_csi_gt_0_1)} badge={<Badge tone="warn">monitor</Badge>} />
        <Kpi label="Feature CSI > 0,25" sublabel="Dịch chuyển rõ" value={int(m.n_features_csi_gt_0_25)} badge={<Badge tone={m.n_features_csi_gt_0_25 ? 'bad' : 'good'}>shift</Badge>} />
        <Kpi label="Δ ROC-AUC" sublabel="Actual − reference" value={metric(m.performance.delta_auc, 4)} hint={`${metric(m.performance.roc_auc_reference, 3)} → ${metric(m.performance.roc_auc_actual, 3)}`} />
      </div>

      <Callout tone="info" title="Ngưỡng PSI/CSI tham khảo">
        &lt; 0,10 ổn định · 0,10 – 0,25 cần theo dõi · &gt; 0,25 dịch chuyển rõ. Đây là ngưỡng thực hành phổ biến, không phải quy định pháp lý.
        PSI/CSI đo thay đổi phân phối, không chứng minh mô hình mất hiệu lực.
      </Callout>

      <div className="grid-2">
        <Card title="So sánh hiệu năng" subtitle="Tập huấn luyện và tập kiểm thử">
          <table className="data-table">
            <caption className="sr-only">Bảng so sánh hiệu năng reference và actual</caption>
            <thead>
              <tr>
                <th scope="col">Chỉ số</th>
                <th scope="col" className="align-right">
                  Reference
                </th>
                <th scope="col" className="align-right">
                  Actual
                </th>
                <th scope="col" className="align-right">
                  Δ
                </th>
              </tr>
            </thead>
            <tbody>
              {perfRows.map((r) => {
                const isWorse = r.delta !== null && (r.lowerIsBetter ? r.delta > 0 : r.label !== 'Mean PD' && r.delta < 0);
                return (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td className="align-right">{metric(r.ref, r.digits)}</td>
                    <td className="align-right">{metric(r.act, r.digits)}</td>
                    <td className={`align-right ${isWorse ? 'text-bad' : ''}`}>
                      {r.delta === null ? '—' : `${r.delta > 0 ? '+' : ''}${num(r.delta, r.digits)}`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="note">Với AUC/KS, Δ âm là suy giảm. Với Brier, Δ dương là xấu đi.</p>
        </Card>

        <Card title="Top feature CSI" subtitle="Characteristic Stability Index · top 15">
          <Chart
            ariaLabel="Biểu đồ cột ngang top 15 feature CSI"
            height={400}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: csiSorted.map((r) => r.csi),
                y: csiSorted.map((r) => r.feature),
                customdata: csiSorted.map((r) => [r.kind, r.band]),
                text: csiSorted.map((r) => num(r.csi, 3)),
                textposition: 'outside',
                cliponaxis: false,
                marker: {
                  color: csiSorted.map((r) => (r.csi > 0.25 ? '#b42318' : r.csi > 0.1 ? '#b45309' : '#118b85')),
                },
                hovertemplate: '%{y} (%{customdata[0]})<br>CSI %{x:.4f} · %{customdata[1]}<extra></extra>',
              },
            ]}
            layout={{
              xaxis: { title: { text: 'CSI' }, gridcolor: '#e7edf5' },
              yaxis: { autorange: 'reversed', automargin: true },
              margin: { l: 180, r: 60, t: 8, b: 48 },
              showlegend: false,
            }}
          />
        </Card>
      </div>

      <Card title="Phân tích theo thời gian" subtitle={vintage.column ? `Cột thời gian: ${vintage.column}` : 'Theo kỳ'}>
        {!vintage.available ? (
          <EmptyState title="Vintage không khả dụng">
            {vintage.reason ?? 'Không có cột thời gian để chia vintage. Home Credit thật không cung cấp ngày nộp hồ sơ.'}
          </EmptyState>
        ) : (
          <>
            {(vintage.early_roc_auc !== undefined || vintage.late_roc_auc !== undefined) && (
              <div className="callout-row">
                <div className="mini-stat">
                  <span>Tháng phân tách</span>
                  <strong>{vintage.split_month ?? '—'}</strong>
                </div>
                <div className="mini-stat">
                  <span>AUC kỳ đầu</span>
                  <strong>{metric(vintage.early_roc_auc, 3)}</strong>
                </div>
                <div className="mini-stat">
                  <span>AUC kỳ sau</span>
                  <strong>{metric(vintage.late_roc_auc, 3)}</strong>
                </div>
                <div className="mini-stat">
                  <span>PD kỳ đầu</span>
                  <strong>{pct1(vintage.early_mean_pd)}</strong>
                </div>
                <div className="mini-stat">
                  <span>PD kỳ sau</span>
                  <strong>{pct1(vintage.late_mean_pd)}</strong>
                </div>
                <div className="mini-stat">
                  <span>Nợ xấu kỳ sau</span>
                  <strong>{pct1(vintage.late_bad_rate)}</strong>
                </div>
              </div>
            )}

            {monthly.length > 0 ? (
              <>
                <Chart
                  ariaLabel="Biểu đồ bad rate quan sát và PD dự báo theo kỳ vintage"
                  height={330}
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Bad rate quan sát',
                      x: monthly.map((r) => String(r.period)),
                      y: monthly.map((r) => r.observed_bad_rate),
                      marker: { color: '#c2410c' },
                      line: { color: '#c2410c', width: 2 },
                      hovertemplate: 'Kỳ %{x}<br>Observed %{y:.2%}<extra></extra>',
                    },
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'PD dự báo TB',
                      x: monthly.map((r) => String(r.period)),
                      y: monthly.map((r) => r.mean_predicted_pd),
                      marker: { color: '#535bd6' },
                      line: { color: '#535bd6', width: 2, dash: 'dot' },
                      hovertemplate: 'Kỳ %{x}<br>Predicted %{y:.2%}<extra></extra>',
                    },
                  ]}
                  layout={{
                    xaxis: { title: { text: 'Kỳ' }, gridcolor: '#e7edf5' },
                    yaxis: { title: { text: 'Tỷ lệ' }, tickformat: '.0%', gridcolor: '#e7edf5' },
                    margin: { l: 60, r: 16, t: 12, b: 48 },
                    legend: { orientation: 'h', y: 1.1, x: 0 },
                  }}
                />
                <DataTable
                  caption="Bảng vintage theo kỳ"
                  rows={monthly}
                  rowKey={(r) => String(r.period)}
                  columns={monthlyCols}
                  initialSort={{ key: 'period', dir: 'asc' }}
                  maxHeight={420}
                />
                <p className="note">
                  Cột <span className="mono">APP_MONTH</span> chỉ có trong dữ liệu tổng hợp; Home Credit thật không có ngày nộp hồ sơ nên
                  backtest out-of-time trên dữ liệu thật là không thể.
                </p>
              </>
            ) : (
              <p className="note">Không có bảng monthly; chỉ có tóm tắt early/late.</p>
            )}
          </>
        )}
      </Card>
    </>
  );
}
