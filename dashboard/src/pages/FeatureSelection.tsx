import { useMemo } from 'react';
import { Chart } from '../components/Chart';
import { Badge, Card, DataTable, Kpi, PageHeader, type Column } from '../components/ui';
import { int, metric, num, pct1, truncate } from '../lib/format';
import type { DashboardData, FeatureRow } from '../types';

function sci(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  return v < 0.001 ? v.toExponential(2) : num(v, 4);
}

export function FeatureSelectionPage({ data }: { data: DashboardData }) {
  const fs = data.feature_selection;
  const topIv = [...data.scorecard.iv].sort((a, b) => b.iv - a.iv).slice(0, 15);

  const models = useMemo(() => Array.from(new Set(fs.ablation.map((r) => r.model))), [fs.ablation]);
  const traces = models.map((model) => {
    const rows = fs.ablation.filter((r) => r.model === model).sort((a, b) => a.n_features - b.n_features);
    return {
      type: 'scatter',
      mode: 'lines+markers+text',
      name: model,
      x: rows.map((r) => r.n_features),
      y: rows.map((r) => r.val_roc_auc),
      text: rows.map((r) => r.group_added),
      textposition: 'top center',
      textfont: { size: 9 },
      marker: { size: 7 },
      hovertemplate: `${model}<br>%{text} · %{x} biến<br>val ROC-AUC %{y:.4f}<extra></extra>`,
    };
  });

  const cols: Array<Column<FeatureRow>> = [
    { key: 'feature', header: 'Biến', render: (r) => <span className="mono">{r.feature}</span>, sortValue: (r) => r.feature },
    { key: 'kind', header: 'Loại', render: (r) => r.kind, sortValue: (r) => r.kind },
    { key: 'test', header: 'Kiểm định', render: (r) => <span className="muted">{r.test}</span>, sortValue: (r) => r.test },
    {
      key: 'q',
      header: 'q-value (BH)',
      align: 'right',
      sortValue: (r) => r.q_value_bh,
      render: (r) => <span className="mono">{sci(r.q_value_bh)}</span>,
    },
    {
      key: 'effect',
      header: 'Effect size',
      align: 'right',
      sortValue: (r) => r.effect_size,
      render: (r) => metric(r.effect_size, 3),
    },
    {
      key: 'mi',
      header: 'MI',
      align: 'right',
      sortValue: (r) => r.mutual_information,
      render: (r) => metric(r.mutual_information, 4),
    },
    {
      key: 'l1',
      header: '|L1 coef|',
      align: 'right',
      sortValue: (r) => r.l1_abs_coef,
      render: (r) => metric(r.l1_abs_coef, 3),
    },
    {
      key: 'vif',
      header: 'VIF',
      align: 'right',
      sortValue: (r) => r.vif,
      render: (r) => (
        <span className={r.vif !== null && r.vif > 10 ? 'text-bad' : undefined}>{r.vif === null ? '—' : num(r.vif, 1)}</span>
      ),
    },
    {
      key: 'sig',
      header: '5%',
      align: 'center',
      sortValue: (r) => (r.significant_5pct ? 1 : 0),
      render: (r) => <Badge tone={r.significant_5pct ? 'good' : 'neutral'}>{r.significant_5pct ? 'có' : 'không'}</Badge>,
    },
    {
      key: 'missing',
      header: 'Thiếu',
      align: 'right',
      sortValue: (r) => r.missing_rate,
      render: (r) => pct1(r.missing_rate),
    },
  ];

  return (
    <>
      <PageHeader
        title="Lựa chọn biến"
        subtitle="Sàng lọc thống kê, IV và đóng góp của từng nhóm biến. Chỉ dùng train/validation."
      />

      <div className="kpi-grid">
        <Kpi label="Biến đầu vào" sublabel="Sau kỹ thuật đặc trưng" value={int(fs.n_features)} />
        <Kpi label="Có ý nghĩa 5%" sublabel="Sau hiệu chỉnh BH" value={int(fs.n_significant)} badge={<Badge tone="good">q &lt; 0,05</Badge>} />
        <Kpi label="Tương quan > 0,90" sublabel="Chẩn đoán đa cộng tuyến" value={int(fs.n_corr_dropped)} hint="Tham khảo (WoE tự lọc)" />
        <Kpi label="Top biến" sublabel="Bảng xếp hạng" value={int(fs.top25.length)} hint="KS / MI / L1 / VIF" />
        <Kpi label="Ablation steps" sublabel="Theo nhóm dữ liệu" value={int(fs.ablation.length)} hint={`${models.length} mô hình`} />
      </div>

      <div className="grid-2">
        <Card title="Information Value (IV)" subtitle="Top 15 biến theo IV từ scorecard">
          <Chart
            ariaLabel="Biểu đồ cột ngang top 15 biến theo Information Value"
            height={420}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: topIv.map((r) => r.iv),
                y: topIv.map((r) => r.feature),
                text: topIv.map((r) => num(r.iv, 3)),
                textposition: 'outside',
                cliponaxis: false,
                marker: { color: '#118b85' },
                hovertemplate: '%{y}: IV %{x:.3f}<extra></extra>',
              },
            ]}
            layout={{
              xaxis: { title: { text: 'IV' }, gridcolor: '#e7edf5' },
              yaxis: { autorange: 'reversed' },
              margin: { l: 170, r: 60, t: 8, b: 48 },
              showlegend: false,
            }}
          />
          <p className="note">IV &gt; 0,3 thường được xem là mạnh; IV rất cao cũng cần kiểm tra leakage.</p>
        </Card>

        <Card title="Ablation theo nhóm biến" subtitle="Validation ROC-AUC khi thêm dần nhóm dữ liệu">
          <Chart
            ariaLabel="Biểu đồ đường validation ROC-AUC theo số biến cho từng mô hình"
            height={420}
            data={traces}
            layout={{
              xaxis: { title: { text: 'Số biến' }, gridcolor: '#e7edf5' },
              yaxis: { title: { text: 'Validation ROC-AUC' }, gridcolor: '#e7edf5', rangemode: 'tozero' },
              margin: { l: 60, r: 16, t: 16, b: 48 },
              legend: { orientation: 'h', y: 1.12, x: 0 },
            }}
          />
          <p className="note">
            Nhãn trên điểm là nhóm biến được thêm. Selection và ablation chỉ dùng train/validation; test không tham gia chọn biến.
          </p>
        </Card>
      </div>

      <Card
        title="Top 25 biến"
        subtitle="q-value Benjamini–Hochberg, effect size, mutual information, L1 và VIF"
        actions={<Badge tone="info">{fs.top25.length} biến</Badge>}
      >
        <DataTable
          caption="Bảng top 25 biến được chọn"
          rows={fs.top25}
          rowKey={(r) => r.feature}
          initialSort={{ key: 'q', dir: 'asc' }}
          columns={cols}
          maxHeight={620}
        />
        <p className="note">
          {truncate(
            `Tổng ${fs.n_features} biến, ${fs.n_significant} biến có ý nghĩa sau hiệu chỉnh đa kiểm định, ${fs.n_corr_dropped} biến vượt ngưỡng tương quan |r| > 0,90 (chỉ báo chẩn đoán; WoE scorecard tự lọc tương quan nội bộ).`,
            260,
          )}{' '}
          VIF &gt; 10 được tô đỏ như tín hiệu đa cộng tuyến, không tự động loại biến.
        </p>
      </Card>
    </>
  );
}
