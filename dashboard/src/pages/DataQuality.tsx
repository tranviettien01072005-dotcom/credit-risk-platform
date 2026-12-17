import { useMemo, useState } from 'react';
import { Chart } from '../components/Chart';
import { Badge, Callout, Card, DataTable, Kpi, PageHeader, type Column } from '../components/ui';
import { int, num, pct1 } from '../lib/format';
import type { DashboardData, DataQualityCheck } from '../types';

type StatusFilter = 'all' | 'pass' | 'warn' | 'fail';

function statusTone(status: string) {
  if (status === 'pass') return 'good' as const;
  if (status === 'warn') return 'warn' as const;
  if (status === 'fail') return 'bad' as const;
  return 'neutral' as const;
}

export function DataQualityPage({ data }: { data: DashboardData }) {
  const dq = data.data_quality;
  const [status, setStatus] = useState<StatusFilter>('all');
  const [search, setSearch] = useState('');

  const missingRows = useMemo(() => {
    const rows: Array<{ table: string; feature: string; rate: number }> = [];
    for (const [table, cols] of Object.entries(dq.missing)) {
      Object.entries(cols)
        .map(([feature, rate]) => ({ table, feature, rate }))
        .sort((a, b) => b.rate - a.rate)
        .slice(0, 8)
        .forEach((row) => rows.push(row));
    }
    return rows.sort((a, b) => b.rate - a.rate);
  }, [dq.missing]);

  const checks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return dq.checks.filter((c) => {
      const statusOk = status === 'all' || c.status === status;
      const textOk =
        !q ||
        c.id.toLowerCase().includes(q) ||
        c.table.toLowerCase().includes(q) ||
        c.check.toLowerCase().includes(q) ||
        c.detail.toLowerCase().includes(q);
      return statusOk && textOk;
    });
  }, [dq.checks, status, search]);

  const checkCols: Array<Column<DataQualityCheck>> = [
    {
      key: 'status',
      header: 'Trạng thái',
      render: (r) => <Badge tone={statusTone(r.status)}>{r.status}</Badge>,
      sortValue: (r) => r.status,
    },
    { key: 'table', header: 'Bảng', render: (r) => <span className="mono">{r.table}</span>, sortValue: (r) => r.table },
    { key: 'check', header: 'Kiểm tra', render: (r) => r.check, sortValue: (r) => r.check },
    { key: 'detail', header: 'Chi tiết', render: (r) => <span className="muted">{r.detail}</span> },
    { key: 'id', header: 'ID', render: (r) => <span className="mono tiny">{r.id}</span> },
  ];

  const rows = Object.entries(dq.rows).sort((a, b) => b[1] - a[1]);

  return (
    <>
      <PageHeader
        title="Chất lượng dữ liệu"
        subtitle="Kiểm tra schema, tính đầy đủ và tỷ lệ nợ xấu trước khi huấn luyện."
      />

      <div className="kpi-grid">
        <Kpi label="Pass" sublabel="Kiểm tra đạt" value={int(dq.summary.pass)} badge={<Badge tone="good">OK</Badge>} />
        <Kpi label="Warn" sublabel="Cần theo dõi" value={int(dq.summary.warn)} badge={<Badge tone="warn">Xem</Badge>} />
        <Kpi label="Fail" sublabel="Không đạt" value={int(dq.summary.fail)} badge={<Badge tone={dq.summary.fail ? 'bad' : 'good'}>{dq.summary.fail ? 'Lỗi' : 'Sạch'}</Badge>} />
        <Kpi label="Số hồ sơ" sublabel="Application train" value={int(dq.target.rows)} hint={`${int(dq.target.bad)} bad · ${int(dq.target.good)} good`} />
        <Kpi label="Tỷ lệ nợ xấu" sublabel="Target" value={pct1(dq.target.bad_rate)} hint="bad / rows" />
      </div>

      <Callout tone="info" title="Ghi chú dữ liệu Home Credit">
        Bộ dữ liệu Home Credit không có ngày nộp hồ sơ thật, nên không thể kiểm định out-of-time trên dữ liệu thật. Cột{' '}
        <span className="mono">APP_MONTH</span> trong dữ liệu tổng hợp chỉ dùng để minh hoạ vintage/backtest.
      </Callout>

      <div className="grid-2">
        <Card title="Số dòng theo bảng" subtitle="Row counts">
          <Chart
            ariaLabel="Biểu đồ cột số dòng của từng bảng dữ liệu"
            height={320}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: rows.map(([, n]) => n),
                y: rows.map(([name]) => name),
                text: rows.map(([, n]) => int(n)),
                textposition: 'outside',
                cliponaxis: false,
                marker: { color: '#535bd6' },
                hovertemplate: '%{y}: %{x:,} dòng<extra></extra>',
              },
            ]}
            layout={{
              xaxis: { title: { text: 'Số dòng' }, gridcolor: '#e7edf5' },
              yaxis: { autorange: 'reversed' },
              margin: { l: 140, r: 56, t: 12, b: 48 },
              showlegend: false,
            }}
          />
        </Card>

        <Card title="Thiếu dữ liệu nhiều nhất" subtitle="Top 8 cột mỗi bảng, sắp xếp giảm dần">
          <DataTable
            caption="Các cột thiếu dữ liệu nhiều nhất"
            rows={missingRows}
            rowKey={(r) => `${r.table}.${r.feature}`}
            initialSort={{ key: 'rate', dir: 'desc' }}
            maxHeight={360}
            columns={[
              { key: 'table', header: 'Bảng', render: (r) => <span className="mono">{r.table}</span>, sortValue: (r) => r.table },
              { key: 'feature', header: 'Cột', render: (r) => <span className="mono">{r.feature}</span>, sortValue: (r) => r.feature },
              {
                key: 'rate',
                header: 'Tỷ lệ thiếu',
                align: 'right',
                sortValue: (r) => r.rate,
                render: (r) => (
                  <span className="rate-cell">
                    <span>{pct1(r.rate)}</span>
                    <span className="rate-bar" aria-hidden="true">
                      <span style={{ width: `${Math.min(100, r.rate * 100)}%` }} />
                    </span>
                  </span>
                ),
              },
            ]}
          />
        </Card>
      </div>

      <Card
        title="Kiểm tra dữ liệu"
        subtitle={`${checks.length} / ${dq.checks.length} kiểm tra khớp bộ lọc`}
        actions={
          <div className="filter-row">
            <label className="inline-field">
              <span>Trạng thái</span>
              <select value={status} onChange={(e) => setStatus(e.target.value as StatusFilter)}>
                <option value="all">Tất cả</option>
                <option value="pass">Pass</option>
                <option value="warn">Warn</option>
                <option value="fail">Fail</option>
              </select>
            </label>
            <label className="inline-field">
              <span>Tìm kiếm</span>
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="bảng, cột, nội dung…"
              />
            </label>
          </div>
        }
      >
        <DataTable
          caption="Bảng kiểm tra chất lượng dữ liệu"
          rows={checks}
          rowKey={(r) => r.id}
          initialSort={{ key: 'status', dir: 'desc' }}
          columns={checkCols}
          emptyText="Không có kiểm tra nào khớp bộ lọc."
          maxHeight={520}
        />
        <p className="note">Tổng hợp: {num(dq.summary.pass)} pass · {num(dq.summary.warn)} warn · {num(dq.summary.fail)} fail.</p>
      </Card>
    </>
  );
}
