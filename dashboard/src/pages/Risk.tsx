import { LossFormulas } from '../components/Formula';
import { useState } from 'react';
import { Chart } from '../components/Chart';
import { Badge, Callout, Card, DataTable, Kpi, PageHeader, type Column } from '../components/ui';
import { detailsText, int, metric, money, num, pct1, score as fmtScore } from '../lib/format';
import type { DashboardData, StageSummaryRow, StressRow } from '../types';

type GradeMetric = 'grade_counts' | 'grade_exposure' | 'grade_ecl';

const GRADE_METRICS: Array<{ key: GradeMetric; label: string; money: boolean }> = [
  { key: 'grade_counts', label: 'Số hồ sơ', money: false },
  { key: 'grade_exposure', label: 'Dư nợ EAD', money: true },
  { key: 'grade_ecl', label: 'ECL', money: true },
];

export function RiskPage({ data }: { data: DashboardData }) {
  const risk = data.risk;
  const p = risk.portfolio;
  const [gradeMetric, setGradeMetric] = useState<GradeMetric>('grade_exposure');
  const metricDef = GRADE_METRICS.find((m) => m.key === gradeMetric) ?? GRADE_METRICS[0];
  const grades = ['A', 'B', 'C', 'D', 'E', 'F'].filter((g) => p.grade_counts[g] !== undefined || p.grade_exposure[g] !== undefined);
  const values = grades.map((g) => p[gradeMetric][g] ?? 0);

  const stressCols: Array<Column<StressRow>> = [
    { key: 'scenario', header: 'Kịch bản', render: (r) => <strong>{r.scenario}</strong>, sortValue: (r) => r.scenario },
    { key: 'pd', header: 'PD trung bình', align: 'right', render: (r) => pct1(r.mean_pd), sortValue: (r) => r.mean_pd },
    { key: 'ead', header: 'Tổng EAD', align: 'right', render: (r) => money(r.total_ead), sortValue: (r) => r.total_ead },
    { key: 'ecl12', header: 'ECL 12 tháng', align: 'right', render: (r) => money(r.ecl_12m), sortValue: (r) => r.ecl_12m },
    { key: 'eclrec', header: 'ECL ghi nhận', align: 'right', render: (r) => money(r.ecl_recognised), sortValue: (r) => r.ecl_recognised },
    { key: 'el', header: 'EL PD×LGD×EAD', align: 'right', render: (r) => money(r.el_pd_lgd_ead), sortValue: (r) => r.el_pd_lgd_ead },
  ];

  const stageCols: Array<Column<StageSummaryRow>> = [
    { key: 'stage', header: 'Stage', render: (r) => <Badge tone={r.stage === 1 ? 'good' : r.stage === 2 ? 'warn' : 'bad'}>Stage {r.stage}</Badge>, sortValue: (r) => r.stage },
    { key: 'n', header: 'Số hồ sơ', align: 'right', render: (r) => int(r.n), sortValue: (r) => r.n },
    { key: 'exposure', header: 'Dư nợ', align: 'right', render: (r) => money(r.exposure), sortValue: (r) => r.exposure },
    { key: 'pd', header: 'PD trung bình', align: 'right', render: (r) => pct1(r.avg_pd), sortValue: (r) => r.avg_pd },
    { key: 'ecl', header: 'ECL', align: 'right', render: (r) => money(r.ecl), sortValue: (r) => r.ecl },
  ];

  const policy = risk.policy;
  const decisions = [
    { label: 'Phê duyệt', count: policy.count_approve ?? 0, rate: policy.approval_rate, tone: 'good' as const },
    { label: 'Chuyển xem xét', count: policy.count_refer ?? 0, rate: policy.refer_rate, tone: 'warn' as const },
    { label: 'Từ chối', count: policy.count_decline ?? 0, rate: policy.decline_rate, tone: 'bad' as const },
  ];

  return (
    <>
      <PageHeader title="Rủi ro danh mục" subtitle="EL/ECL, stress test, RWA và chính sách tín dụng trên danh mục mô phỏng.">
        <Badge tone="warn">Assumption-based</Badge>
      </PageHeader>

      <Callout tone="bad" title="Không phải IFRS 9 / Basel">
        {risk.disclaimer} Chỉ PD được ước lượng từ dữ liệu; LGD, CCF, EAD, EIR, phân tầng và hệ số rủi ro là giả định mô phỏng, không có phê
        duyệt của cơ quan quản lý.
      </Callout>

      <div className="kpi-grid">
        <Kpi label="Tổng EAD" sublabel={`${int(p.n)} hồ sơ`} value={money(p.total_ead)} hint="Dư nợ mô phỏng" />
        <Kpi label="PD trung bình" sublabel="Portfolio" value={pct1(p.mean_pd)} hint={`Score TB ${fmtScore(p.mean_score)}`} />
        <Kpi label="Nợ xấu quan sát" sublabel="Test split" value={pct1(p.observed_default_rate_test)} />
        <Kpi label="Expected loss" sublabel="PD × LGD × EAD" value={money(p.expected_loss_pd_lgd_ead)} />
        <Kpi label="ECL 12 tháng (base)" sublabel="Stage 1" value={money(p.ecl_12m_base_stage1)} badge={<Badge tone="warn">mô phỏng</Badge>} />
        <Kpi label="Tỷ lệ bao phủ ECL" sublabel="ECL / EAD" value={pct1(p.ecl_coverage_ratio)} />
        <Kpi label="Stage 2 scenario" sublabel="Top 20% PD" value={money(p.ecl_stage2_top20pct)} hint="SICR giả định" />
        <Kpi label="Stage 2+3 scenario" sublabel="Top 2% defaulted (PD=100%)" value={money(p.ecl_stage3_top2pct_defaulted)} hint="Top 2% S3 + 18% S2" />
      </div>

      <div className="grid-2">
        <Card
          title="ECL theo hạng rủi ro"
          subtitle={`${metricDef.label} · PD trung bình và số hồ sơ trong tooltip`}
          actions={
            <label className="inline-field">
              <span>Chỉ số</span>
              <select value={gradeMetric} onChange={(e) => setGradeMetric(e.target.value as GradeMetric)}>
                {GRADE_METRICS.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
          }
        >
          <Chart
            ariaLabel={`Biểu đồ ${metricDef.label} theo hạng rủi ro`}
            height={330}
            data={[
              {
                type: 'bar',
                x: grades,
                y: values,
                customdata: grades.map((g) => [p.grade_counts[g] ?? 0, p.grade_exposure[g] ?? 0, p.grade_ecl[g] ?? 0, p.grade_pd_mean[g] ?? 0]),
                text: values.map((v) => (metricDef.money ? money(v) : int(v))),
                textposition: 'outside',
                cliponaxis: false,
                marker: { color: grades.map((g) => (g === 'F' || g === 'E' ? '#b42318' : g === 'D' ? '#b45309' : '#535bd6')) },
                hovertemplate:
                  'Hạng %{x}<br>' +
                  'Số hồ sơ: %{customdata[0]:,}<br>EAD: %{customdata[1]:,.0f}<br>ECL: %{customdata[2]:,.0f}<br>PD TB: %{customdata[3]:.2%}<extra></extra>',
              },
            ]}
            layout={{
              yaxis: {
                gridcolor: '#e7edf5',
                tickformat: metricDef.money ? '~s' : ',',
                title: { text: metricDef.label },
              },
              xaxis: { title: { text: 'Hạng' } },
              margin: { l: 64, r: 16, t: 24, b: 48 },
              showlegend: false,
            }}
          />
        </Card>

        <Card title="Phân tầng IFRS 9 (base)" subtitle="Stage summary mô phỏng">
          <DataTable caption="Bảng phân tầng IFRS 9" rows={risk.stage_summary_base} rowKey={(r) => String(r.stage)} columns={stageCols} />
          <p className="note">
            Stage 2/3 là kịch bản giả định dựa trên PD và days past due; không phải phân loại IFRS 9 đã kiểm định.
          </p>
        </Card>
      </div>

      <Card title="Stress test" subtitle="Sốc PD/LGD trên cùng danh mục">
        <DataTable caption="Bảng stress test" rows={risk.stress} rowKey={(r) => r.scenario} columns={stressCols} initialSort={{ key: 'ecl12', dir: 'desc' }} />
      </Card>

      <div className="grid-2">
        <Card title="RWA: SA vs IRB" subtitle="So sánh mô phỏng, không phải báo cáo vốn">
          <Chart
            ariaLabel="Biểu đồ so sánh RWA theo phương pháp chuẩn hoá và IRB"
            height={260}
            data={[
              {
                type: 'bar',
                x: ['Standardised (SA)', 'IRB retail-other'],
                y: [risk.rwa.standardised_approach_rwa, risk.rwa.irb_retail_other_rwa],
                text: [money(risk.rwa.standardised_approach_rwa), money(risk.rwa.irb_retail_other_rwa)],
                textposition: 'outside',
                cliponaxis: false,
                marker: { color: ['#535bd6', '#118b85'] },
                hovertemplate: '%{x}: %{y:,.0f}<extra></extra>',
              },
            ]}
            layout={{
              yaxis: { gridcolor: '#e7edf5', tickformat: '~s', title: { text: 'RWA' } },
              margin: { l: 64, r: 16, t: 24, b: 48 },
              showlegend: false,
            }}
          />
          <div className="mini-stat-row">
            <div className="mini-stat">
              <span>Vốn IRB</span>
              <strong>{money(risk.rwa.irb_capital_requirement)}</strong>
            </div>
            <div className="mini-stat">
              <span>Risk weight TB</span>
              <strong>{pct1(risk.rwa.irb_mean_risk_weight)}</strong>
            </div>
          </div>
          {risk.rwa.note && <p className="note">{risk.rwa.note}</p>}
        </Card>

        <Card title="Chính sách tín dụng" subtitle="Quy tắc minh hoạ trên danh mục">
          <div className="decision-row">
            {decisions.map((d) => (
              <div key={d.label} className={`decision-box decision-${d.tone}`}>
                <span>{d.label}</span>
                <strong>{int(d.count)}</strong>
                <span className="muted">{pct1(d.rate)}</span>
              </div>
            ))}
          </div>
          <table className="data-table">
            <caption className="sr-only">Quy tắc chính sách tín dụng</caption>
            <thead>
              <tr>
                <th scope="col">Quy tắc</th>
                <th scope="col" className="align-right">
                  Ngưỡng
                </th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(policy.rules).map(([k, v]) => (
                <tr key={k}>
                  <td className="mono">{k}</td>
                  <td className="align-right">{typeof v === 'number' ? num(v, 3) : String(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {policy.note && <p className="note">{policy.note}</p>}
          {(policy.dti_proxy || policy.lti_proxy) && (
            <p className="note">
              DTI proxy: <span className="mono">{policy.dti_proxy ?? '—'}</span> · LTI proxy:{' '}
              <span className="mono">{policy.lti_proxy ?? '—'}</span>
            </p>
          )}
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Ví dụ tính ECL" subtitle="Một hồ sơ trong danh mục" actions={<Badge tone="info">hàng {risk.worked_example.applicant_position}</Badge>}>
          <dl className="deflist">
            <div>
              <dt>PD</dt>
              <dd>{pct1(risk.worked_example.pd)}</dd>
            </div>
            <div>
              <dt>Điểm / hạng</dt>
              <dd>
                {fmtScore(risk.worked_example.score)} · <Badge tone="neutral">{risk.worked_example.grade}</Badge>
              </dd>
            </div>
            <div>
              <dt>EAD giả định</dt>
              <dd>{money(risk.worked_example.ead_assumed)}</dd>
            </div>
            <div>
              <dt>LGD / CCF / EIR</dt>
              <dd>
                {pct1(risk.worked_example.lgd)} / {pct1(risk.worked_example.ccf)} / {pct1(risk.worked_example.eir)}
              </dd>
            </div>
            <div>
              <dt>ECL 12 tháng</dt>
              <dd>{money(risk.worked_example.ecl_12m)}</dd>
            </div>
            <div>
              <dt>ECL trọn đời</dt>
              <dd>{money(risk.worked_example.ecl_lifetime)}</dd>
            </div>
          </dl>
          <LossFormulas/>
          <p className="note">{risk.worked_example.note}</p>
        </Card>

        <Card title="Giả định mô phỏng" subtitle="Không được ước lượng từ dữ liệu Home Credit">
          <table className="data-table">
            <caption className="sr-only">Bảng giả định mô phỏng</caption>
            <thead>
              <tr>
                <th scope="col">Tham số</th>
                <th scope="col">Giá trị</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(risk.assumptions).map(([k, v]) => (
                <tr key={k}>
                  <td className="mono">{k}</td>
                  <td className="mono tiny">{detailsText(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Mọi con số ECL/RWA trong trang này là minh hoạ kỹ thuật. Không dùng cho báo cáo tài chính, quản trị vốn hay quyết định tín dụng
            thật.
          </p>
        </Card>
      </div>

      <Card title="Risk weights theo hạng (SA)" subtitle="Hệ số rủi ro giả định dùng cho standardised approach">
        <div className="chip-row">
          {Object.entries(risk.rwa.standardised_risk_weights_by_grade).map(([g, w]) => (
            <span key={g} className="weight-chip">
              <strong>{g}</strong> {metric(w, 2)}
            </span>
          ))}
        </div>
      </Card>
    </>
  );
}
