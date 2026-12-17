import { useState } from 'react';
import { Chart } from '../components/Chart';
import { Badge, Callout, Card, DataTable, PageHeader, type Column } from '../components/ui';
import { metric, num, pct1 } from '../lib/format';
import type { BenchmarkResult, DashboardData } from '../types';

type MetricKey =
  | 'test_roc_auc'
  | 'test_gini'
  | 'test_ks'
  | 'test_pr_auc'
  | 'test_brier'
  | 'test_ece'
  | 'test_expected_profit';

const METRICS: Array<{ key: MetricKey; label: string; digits: number }> = [
  { key: 'test_roc_auc', label: 'Test ROC-AUC', digits: 4 },
  { key: 'test_gini', label: 'Test Gini', digits: 4 },
  { key: 'test_ks', label: 'Test KS', digits: 4 },
  { key: 'test_pr_auc', label: 'Test PR-AUC', digits: 4 },
  { key: 'test_brier', label: 'Test Brier (thấp tốt)', digits: 4 },
  { key: 'test_ece', label: 'Test ECE (thấp tốt)', digits: 4 },
  { key: 'test_expected_profit', label: 'Lợi nhuận kỳ vọng / hồ sơ', digits: 4 },
];

export function BenchmarkPage({ data }: { data: DashboardData }) {
  const b = data.benchmark;
  const [metricKey, setMetricKey] = useState<MetricKey>('test_roc_auc');
  const metricDef = METRICS.find((m) => m.key === metricKey) ?? METRICS[0];
  const lowerIsBetter = metricKey === 'test_brier' || metricKey === 'test_ece';
  const sorted = [...b.results].sort((a, c) =>
    lowerIsBetter
      ? (a[metricKey] ?? Infinity) - (c[metricKey] ?? Infinity)
      : (c[metricKey] ?? -Infinity) - (a[metricKey] ?? -Infinity),
  );

  const cols: Array<Column<BenchmarkResult>> = [
    {
      key: 'model',
      header: 'Mô hình',
      render: (r) => (
        <span className="model-cell">
          <span className="mono">{r.model}</span>
          {r.version && <span className="muted tiny">{r.version}</span>}
        </span>
      ),
      sortValue: (r) => r.model,
    },
    {
      key: 'role',
      header: 'Vai trò',
      render: (r) => <Badge tone={r.role === 'champion' ? 'navy' : 'neutral'}>{r.role}</Badge>,
      sortValue: (r) => r.role,
    },
    { key: 'val_auc', header: 'Val AUC', align: 'right', render: (r) => metric(r.val_roc_auc, 4), sortValue: (r) => r.val_roc_auc },
    { key: 'cv', header: 'CV AUC', align: 'right', render: (r) => metric(r.cv_auc_mean, 4), sortValue: (r) => r.cv_auc_mean },
    { key: 'test_auc', header: 'Test AUC', align: 'right', render: (r) => metric(r.test_roc_auc, 4), sortValue: (r) => r.test_roc_auc },
    { key: 'pr', header: 'PR-AUC', align: 'right', render: (r) => metric(r.test_pr_auc, 4), sortValue: (r) => r.test_pr_auc },
    { key: 'gini', header: 'Gini', align: 'right', render: (r) => metric(r.test_gini, 4), sortValue: (r) => r.test_gini },
    { key: 'ks', header: 'KS', align: 'right', render: (r) => metric(r.test_ks, 4), sortValue: (r) => r.test_ks },
    { key: 'brier', header: 'Brier', align: 'right', render: (r) => metric(r.test_brier, 4), sortValue: (r) => r.test_brier },
    { key: 'logloss', header: 'Log loss', align: 'right', render: (r) => metric(r.test_logloss, 4), sortValue: (r) => r.test_logloss },
    { key: 'ece', header: 'ECE', align: 'right', render: (r) => metric(r.test_ece, 4), sortValue: (r) => r.test_ece },
    { key: 'intercept', header: 'Cal. intercept', align: 'right', render: (r) => metric(r.cal_intercept, 3), sortValue: (r) => r.cal_intercept },
    { key: 'slope', header: 'Cal. slope', align: 'right', render: (r) => metric(r.cal_slope, 3), sortValue: (r) => r.cal_slope },
    { key: 'threshold', header: 'Threshold', align: 'right', render: (r) => metric(r.threshold, 4), sortValue: (r) => r.threshold },
    { key: 'approval', header: 'Duyệt', align: 'right', render: (r) => pct1(r.test_approval_rate), sortValue: (r) => r.test_approval_rate },
    { key: 'bad_appr', header: 'Bad đã duyệt', align: 'right', render: (r) => pct1(r.test_bad_rate_approved), sortValue: (r) => r.test_bad_rate_approved },
    { key: 'profit', header: 'LN kỳ vọng', align: 'right', render: (r) => metric(r.test_expected_profit, 4), sortValue: (r) => r.test_expected_profit },
    { key: 'fit', header: 'Fit (s)', align: 'right', render: (r) => metric(r.fit_seconds, 2), sortValue: (r) => r.fit_seconds },
  ];

  return (
    <>
      <PageHeader title="So sánh mô hình" subtitle="Xếp hạng theo AUC xác thực và đối chiếu kết quả kiểm thử." />

      <div className="callout-row">
        {(['train', 'val', 'test'] as const).map((split) => (
          <div key={split} className="mini-stat">
            <span>{split==='train'?'Huấn luyện':split==='val'?'Xác thực':'Kiểm thử'}</span>
            <strong>{num(b.split[split]?.n)}</strong>
            <span className="muted">Nợ xấu {pct1(b.split[split]?.bad_rate)}</span>
          </div>
        ))}
        <div className="mini-stat">
          <span>Seed</span>
          <strong>{b.split.seed ?? '—'}</strong>
          <span className="muted">CV folds {b.split.cv_folds ?? b.config?.cv_folds ?? '—'}</span>
        </div>
        <div className="mini-stat">
          <span>Đang dùng</span>
          <strong className="mono">{b.champion}</strong>
          <span className="muted">AUC xác thực</span>
        </div>
      </div>

      <Callout tone="info" title="Cách đọc benchmark">
        Mô hình có AUC xác thực cao nhất được chọn. Tập kiểm thử được giữ riêng để đánh giá kết quả sau cùng.
      </Callout>

      <Card
        title="So sánh theo chỉ số"
        subtitle={metricDef.label}
        actions={
          <label className="inline-field">
            <span>Chỉ số</span>
            <select value={metricKey} onChange={(e) => setMetricKey(e.target.value as MetricKey)}>
              {METRICS.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
        }
      >
        <Chart
          ariaLabel={`Biểu đồ cột so sánh ${metricDef.label} giữa các mô hình`}
          height={330}
          data={[
            {
              type: 'bar',
              x: sorted.map((r) => r.model),
              y: sorted.map((r) => r[metricKey]),
              text: sorted.map((r) => metric(r[metricKey], metricDef.digits)),
              textposition: 'outside',
              cliponaxis: false,
              marker: {
                color: sorted.map((r) => (r.role === 'champion' ? '#118b85' : '#94a9c4')),
              },
              hovertemplate: '%{x}: %{y:.4f}<extra></extra>',
            },
          ]}
          layout={{
            yaxis: { gridcolor: '#e7edf5', title: { text: metricDef.label } },
            xaxis: { automargin: true },
            margin: { l: 64, r: 16, t: 24, b: 48 },
            showlegend: false,
          }}
        />
      </Card>

      <Card title="Bảng kết quả đầy đủ" subtitle="Nhấn tiêu đề cột để sắp xếp" actions={<Badge tone="info">{b.results.length} mô hình</Badge>}>
        <DataTable
          caption="Bảng benchmark đầy đủ các mô hình"
          rows={b.results}
          rowKey={(r) => r.model}
          initialSort={{ key: 'test_auc', dir: 'desc' }}
          columns={cols}
          maxHeight={520}
        />
      </Card>

      {b.config && (
        <Card title="Cấu hình benchmark" subtitle="Thiết lập lần chạy">
          <dl className="deflist compact">
            <div>
              <dt>Tên</dt>
              <dd>{b.config.name ?? '—'}</dd>
            </div>
            <div>
              <dt>Mô hình</dt>
              <dd>{b.config.models?.join(', ') ?? '—'}</dd>
            </div>
            <div>
              <dt>Tune</dt>
              <dd>{b.config.tune ? `Có · ${b.config.tune_trials ?? '—'} trials` : 'Không'}</dd>
            </div>
            <div>
              <dt>Imbalance</dt>
              <dd>{b.config.imbalance ?? '—'}</dd>
            </div>
            <div>
              <dt>Calibration</dt>
              <dd>{b.config.calibration ?? '—'}</dd>
            </div>
            <div>
              <dt>Scorecard</dt>
              <dd>
                base {b.config.scorecard?.base_score ?? '—'} · odds {b.config.scorecard?.base_odds ?? '—'} · PDO{' '}
                {b.config.scorecard?.pdo ?? '—'}
              </dd>
            </div>
          </dl>
        </Card>
      )}
    </>
  );
}
