import { useState } from 'react';
import './local-shap.css';
import { Chart } from '../components/Chart';
import { Badge, Card, DataTable, EmptyState, PageHeader, Tabs, type Column } from '../components/ui';
import { num, pct, score as fmtScore } from '../lib/format';
import type { DashboardData, LocalContribution, LocalExplanation } from '../types';

type LocalKey = 'highest_risk' | 'median_risk' | 'lowest_risk';

const LOCAL_TABS: Array<{ id: LocalKey; label: string }> = [
  { id: 'highest_risk', label: 'Rủi ro cao nhất' },
  { id: 'median_risk', label: 'Trung vị' },
  { id: 'lowest_risk', label: 'Rủi ro thấp nhất' },
];

function contributionValue(c: LocalContribution): number | null {
  if (typeof c.shap_value === 'number') return c.shap_value;
  if (typeof c.contribution_logodds === 'number') return c.contribution_logodds;
  return null;
}

function LocalPanel({ local, riskKey }: { local: LocalExplanation; riskKey: LocalKey }) {
  const contributions = local.top_contributions ?? [];
  const sorted = [...contributions].sort((a, b) => Math.abs(contributionValue(b) ?? 0) - Math.abs(contributionValue(a) ?? 0));
  const scorecardReasons = local.adverse_reason_codes_scorecard ?? [];

  const maxMagnitude = Math.max(0, ...sorted.map(c => Math.abs(contributionValue(c) ?? 0))) || 1;
  const cols: Array<Column<LocalContribution>> = [
    { key: 'feature', header: 'Biến', render: c => <span className="mono">{c.feature}</span>, sortValue: c => c.feature },
    {
      key: 'impact', header: 'Mức tác động', cellClass: 'shap-impact',
      sortValue: c => Math.abs(contributionValue(c) ?? 0),
      render: c => {
        const v = contributionValue(c) ?? 0;
        return <div className="shap-track" aria-hidden="true">
          <span className={v < 0 ? 'decrease' : 'increase'} style={{width: Math.abs(v) / maxMagnitude * 50 + '%'}}/>
        </div>;
      },
    },
    {
      key: 'value', header: 'SHAP', align: 'right', sortValue: contributionValue,
      render: c => {
        const v = contributionValue(c);
        if (v === null) return '—';
        return <b className={v < 0 ? 'decrease' : v > 0 ? 'increase' : ''}>
          {v > 0 ? '+' : ''}{num(v, 4)}
        </b>;
      },
    },
  ];

  return (
    <div role="tabpanel" id={`panel-${riskKey}`} aria-labelledby={`tab-${riskKey}`}>
      <div className="result-hero compact">
        <div className={`grade-big grade-${local.grade}`}>{local.grade}</div>
        <div className="result-hero-main">
          <div className="result-pd">{pct(local.pd, 2)}</div>
          <div className="muted">PD · điểm {fmtScore(local.score)} · hàng {local.row}</div>
        </div>
        <Badge tone={local.decision === 'APPROVE' ? 'good' : local.decision === 'DECLINE' ? 'bad' : 'warn'}>{local.decision}</Badge>
      </div>

      <section className="local-shap">
        <div className="shap-header">
          <h3>Đóng góp SHAP cục bộ</h3>
          <div className="shap-key"><span className="decrease">← Giảm rủi ro</span><span className="increase">Tăng rủi ro →</span></div>
        </div>
        <DataTable caption="Đóng góp SHAP theo biến" rows={sorted} rowKey={c => c.feature}
          columns={cols} emptyText="Chưa có dữ liệu đóng góp." />
        <div className="local-meta">
          <span>Giá trị nền <strong>{num(local.base_value, 4)}</strong></span>
          <span>Đầu ra gốc <strong>{num(local.raw_output, 4)}</strong></span>
        </div>
      </section>

      {local.adverse_reason_codes_shap?.length > 0 && (
        <div className="reason-chips">
          <span className="muted">Biến làm tăng rủi ro:</span>
          {local.adverse_reason_codes_shap.map((code) => (
            <Badge key={code} tone="bad">
              {code}
            </Badge>
          ))}
        </div>
      )}

      {scorecardReasons.length > 0 && (
        <>
          <h3 className="sub-title">Lý do bất lợi từ WoE scorecard</h3>
          <DataTable
            caption="Bảng lý do bất lợi từ scorecard"
            rows={scorecardReasons}
            rowKey={(r) => `${r.feature}-${r.bin}`}
            columns={[
              { key: 'feature', header: 'Biến', render: (r) => <span className="mono">{r.feature}</span> },
              { key: 'bin', header: 'Bin', render: (r) => <span className="mono">{r.bin}</span> },
              { key: 'points', header: 'Điểm', align: 'right', render: (r) => num(r.points, 2), sortValue: (r) => r.points },
              {
                key: 'lost',
                header: 'Mất điểm so với bin tốt nhất',
                align: 'right',
                render: (r) => <span className="text-bad">{num(r.points_lost_vs_best_bin, 2)}</span>,
                sortValue: (r) => r.points_lost_vs_best_bin,
              },
            ]}
            initialSort={{ key: 'lost', dir: 'desc' }}
          />
        </>
      )}
    </div>
  );
}

export function XaiPage({ data }: { data: DashboardData }) {
  const xai = data.xai;
  const [riskKey, setRiskKey] = useState<LocalKey>('highest_risk');
  const local = xai.local?.[riskKey];
  const globalTop = [...xai.global].sort((a, b) => b.mean_abs_shap - a.mean_abs_shap).slice(0, 15);
  const permTop = [...xai.permutation].sort((a, b) => b.importance_mean - a.importance_mean).slice(0, 15);

  return (
    <>
      <PageHeader
        title="Giải thích mô hình"
        subtitle={`SHAP toàn cục, permutation importance và giải thích cục bộ · mẫu ${num(xai.sample_size)} hồ sơ`}
      />

      <div className="grid-2">
        <Card title="Global SHAP" subtitle="Top 15 biến theo mean |SHAP|">
          <Chart
            ariaLabel="Biểu đồ cột ngang top 15 biến theo mean absolute SHAP"
            height={420}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: globalTop.map((r) => r.mean_abs_shap),
                y: globalTop.map((r) => r.feature),
                text: globalTop.map((r) => num(r.mean_abs_shap, 4)),
                textposition: 'outside',
                cliponaxis: false,
                marker: { color: '#535bd6' },
                hovertemplate: '%{y}: %{x:.4f}<extra></extra>',
              },
            ]}
            layout={{
              xaxis: { title: { text: 'Mean |SHAP|' }, gridcolor: '#e7edf5' },
              yaxis: { autorange: 'reversed', automargin: true },
              margin: { l: 160, r: 60, t: 8, b: 48 },
              showlegend: false,
            }}
          />
        </Card>

        <Card title="Permutation importance" subtitle="Top 15 biến · mean ± std">
          <Chart
            ariaLabel="Biểu đồ cột ngang top 15 biến theo permutation importance"
            height={420}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: permTop.map((r) => r.importance_mean),
                y: permTop.map((r) => r.feature),
                error_x: {
                  type: 'data',
                  array: permTop.map((r) => r.importance_std),
                  visible: true,
                  color: '#64748b',
                },
                marker: { color: '#118b85' },
                hovertemplate: '%{y}: %{x:.4f}<extra></extra>',
              },
            ]}
            layout={{
              xaxis: { title: { text: 'Giảm ROC-AUC khi hoán vị' }, gridcolor: '#e7edf5' },
              yaxis: { autorange: 'reversed', automargin: true },
              margin: { l: 160, r: 60, t: 8, b: 48 },
              showlegend: false,
            }}
          />
        </Card>
      </div>

      <Card
        title="Giải thích cục bộ"
        subtitle={`Thang đo SHAP: ${xai.scale === "probability" ? "xác suất" : "log-odds"} · Chọn hồ sơ để xem từng biến tác động ra sao.`}
        actions={<Badge tone="info">{xai.sample_size} hồ sơ mẫu</Badge>}
      >
        <Tabs tabs={LOCAL_TABS} value={riskKey} onChange={setRiskKey} ariaLabel="Chọn hồ sơ giải thích cục bộ" />
        {local ? (
          <LocalPanel local={local} riskKey={riskKey} />
        ) : (
          <EmptyState title="Không có giải thích cục bộ">Payload không chứa hồ sơ cho nhóm này.</EmptyState>
        )}
        <p className="note">
          SHAP giải thích <strong>đầu ra của mô hình trước hiệu chỉnh</strong>, không phải quan hệ nhân quả và không phải lý do tín dụng được pháp lý
          công nhận. Cần kết hợp scorecard reason codes và chính sách trước khi giải thích cho khách hàng.
        </p>
      </Card>

      <Card title="Partial dependence (PDP)" subtitle={xai.pdp ? `Biến ${xai.pdp.feature}` : 'Không có PDP'}>
        {xai.pdp && xai.pdp.curve.length > 0 ? (
          <>
            <Chart
              ariaLabel={`Biểu đồ partial dependence của ${xai.pdp.feature}`}
              height={320}
              data={[
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  x: xai.pdp.curve.map((p) => p.feature_value),
                  y: xai.pdp.curve.map((p) => p.avg_pd),
                  marker: { size: 6, color: '#535bd6' },
                  line: { width: 2, color: '#535bd6' },
                  hovertemplate: `${xai.pdp.feature}=%{x:.4f}<br>PD trung bình %{y:.2%}<extra></extra>`,
                },
              ]}
              layout={{
                xaxis: { title: { text: xai.pdp.feature }, gridcolor: '#e7edf5' },
                yaxis: { title: { text: 'PD trung bình' }, tickformat: '.0%', gridcolor: '#e7edf5', rangemode: 'tozero' },
                margin: { l: 60, r: 16, t: 12, b: 52 },
                showlegend: false,
              }}
            />
            <p className="note">PDP là trung bình dự báo khi thay đổi một biến, giữ nguyên các biến khác; có thể che khuất tương tác.</p>
          </>
        ) : (
          <EmptyState title="PDP không khả dụng">Payload không có đường partial dependence cho lần chạy này.</EmptyState>
        )}
      </Card>
    </>
  );
}
