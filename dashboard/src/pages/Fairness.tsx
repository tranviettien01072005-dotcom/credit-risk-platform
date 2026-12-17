import { Chart } from '../components/Chart';
import { Badge, Callout, Card, DataTable, PageHeader, type Column } from '../components/ui';
import { metric, num, pct1 } from '../lib/format';
import type { DashboardData, FairnessGroupRow } from '../types';

const LABELS: Record<string, string> = {
  CODE_GENDER: 'Giới tính (CODE_GENDER)',
  AGE_BAND: 'Nhóm tuổi (AGE_BAND)',
};

const cols: Array<Column<FairnessGroupRow>> = [
  { key: 'group', header: 'Nhóm', render: (r) => <strong>{r.group}</strong>, sortValue: (r) => r.group },
  { key: 'n', header: 'Số hồ sơ', align: 'right', render: (r) => num(r.n), sortValue: (r) => r.n },
  { key: 'share', header: 'Tỷ trọng', align: 'right', render: (r) => pct1(r.share), sortValue: (r) => r.share },
  { key: 'approval', header: 'Tỷ lệ duyệt', align: 'right', render: (r) => pct1(r.approval_rate), sortValue: (r) => r.approval_rate },
  {
    key: 'bad_appr',
    header: 'Bad rate đã duyệt',
    align: 'right',
    render: (r) => pct1(r.bad_rate_approved),
    sortValue: (r) => r.bad_rate_approved,
  },
  {
    key: 'default',
    header: 'Default rate quan sát',
    align: 'right',
    render: (r) => pct1(r.observed_default_rate),
    sortValue: (r) => r.observed_default_rate,
  },
  { key: 'pd', header: 'PD trung bình', align: 'right', render: (r) => pct1(r.mean_pd), sortValue: (r) => r.mean_pd },
  { key: 'auc', header: 'ROC-AUC', align: 'right', render: (r) => metric(r.roc_auc, 3), sortValue: (r) => r.roc_auc },
];

export function FairnessPage({ data }: { data: DashboardData }) {
  const entries = Object.entries(data.fairness);

  return (
    <>
      <PageHeader
        title="Công bằng mô hình"
        subtitle="Tỷ lệ phê duyệt và disparate impact theo giới tính và nhóm tuổi."
      />

      <Callout tone="warn" title="Chẩn đoán, không phải chứng nhận công bằng">
        Quy tắc bốn phần năm (four-fifths): tỷ lệ duyệt của một nhóm chia cho nhóm tham chiếu &lt; 0,80 được gắn cờ. Chỉ quan sát được
        CODE_GENDER và AGE_BAND; nhiều đặc điểm được bảo vệ khác và biến đại diện không có trong dữ liệu. Các chẩn đoán này không chứng minh
        mô hình công bằng hay bất công.
      </Callout>

      {entries.length === 0 && <Card title="Không có dữ liệu công bằng">Payload không chứa fairness diagnostics.</Card>}

      {entries.map(([attr, info]) => {
        const flagged = new Set(info.disparate_impact.flagged_groups);
        const sorted = [...info.table].sort((a, b) => b.approval_rate - a.approval_rate);
        return (
          <section key={attr} className="section-block">
            <h2 className="section-title">{LABELS[attr] ?? attr}</h2>
            <div className="grid-2">
              <Card
                title="Tỷ lệ phê duyệt theo nhóm"
                subtitle={`Tham chiếu: ${info.disparate_impact.reference_group} · min ratio ${num(info.disparate_impact.min_approval_rate_ratio, 3)}`}
              >
                <Chart
                  ariaLabel={`Biểu đồ tỷ lệ phê duyệt theo nhóm ${attr}`}
                  height={300}
                  data={[
                    {
                      type: 'bar',
                      x: sorted.map((r) => r.group),
                      y: sorted.map((r) => r.approval_rate),
                      customdata: sorted.map((r) => r.n),
                      text: sorted.map((r) => pct1(r.approval_rate)),
                      textposition: 'outside',
                      cliponaxis: false,
                      marker: {
                        color: sorted.map((r) => (flagged.has(r.group) ? '#b42318' : '#535bd6')),
                      },
                      hovertemplate: '%{x}<br>Duyệt %{y:.2%}<br>n=%{customdata}<extra></extra>',
                    },
                  ]}
                  layout={{
                    yaxis: {
                      tickformat: '.0%',
                      gridcolor: '#e7edf5',
                      range: [0, Math.max(...sorted.map((r) => r.approval_rate)) * 1.3 || 1],
                    },
                    xaxis: { automargin: true },
                    margin: { l: 56, r: 16, t: 28, b: 48 },
                    showlegend: false,
                  }}
                />
                <p className="note">Cột đỏ = nhóm bị gắn cờ theo quy tắc 4/5.</p>
              </Card>

              <Card title="Disparate impact" subtitle="Tỷ lệ duyệt so với nhóm tham chiếu">
                {info.disparate_impact.flagged_groups.length > 0 ? (
                  <Callout tone="bad" title="Có nhóm dưới ngưỡng 0,80">
                    <div className="chip-row">
                      {info.disparate_impact.flagged_groups.map((g) => (
                        <Badge key={g} tone="bad">
                          {g}
                        </Badge>
                      ))}
                    </div>
                    <p className="note">
                      Nhóm tham chiếu: <strong>{info.disparate_impact.reference_group}</strong>. Đây là tín hiệu cần điều tra, không phải kết
                      luận phân biệt đối xử.
                    </p>
                  </Callout>
                ) : (
                  <Callout tone="good" title="Không nhóm nào dưới ngưỡng 0,80">
                    Tất cả tỷ lệ duyệt tương đối đều ≥ 0,80 so với nhóm tham chiếu {info.disparate_impact.reference_group}.
                  </Callout>
                )}
                <table className="data-table">
                  <caption className="sr-only">Bảng disparate impact</caption>
                  <thead>
                    <tr>
                      <th scope="col">Nhóm</th>
                      <th scope="col" className="align-right">
                        Tỷ lệ duyệt
                      </th>
                      <th scope="col" className="align-right">
                        Ratio vs tham chiếu
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {info.disparate_impact.table.map((r) => (
                      <tr key={r.group} className={flagged.has(r.group) ? 'row-flagged' : undefined}>
                        <td>{r.group}</td>
                        <td className="align-right">{pct1(r.approval_rate)}</td>
                        <td className="align-right">
                          <strong className={r.ratio_vs_reference < 0.8 ? 'text-bad' : undefined}>{num(r.ratio_vs_reference, 3)}</strong>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>
            </div>

            <Card title="Bảng chi tiết theo nhóm" subtitle="Quy mô, tỷ lệ duyệt, nợ xấu và sức mạnh phân biệt">
              <DataTable
                caption={`Bảng công bằng theo ${attr}`}
                rows={info.table}
                rowKey={(r) => r.group}
                initialSort={{ key: 'n', dir: 'desc' }}
                columns={cols}
              />
            </Card>
          </section>
        );
      })}
    </>
  );
}
