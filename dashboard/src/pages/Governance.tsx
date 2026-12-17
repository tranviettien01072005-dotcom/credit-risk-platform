import { Badge, Callout, Card, DataTable, Kpi, PageHeader, type Column } from '../components/ui';
import { detailsText, metric, num } from '../lib/format';
import type { AuditEntry, DashboardData, RegistryEntry } from '../types';

function roleTone(role: string) {
  if (role === 'champion') return 'good' as const;
  if (role === 'retired') return 'neutral' as const;
  return 'info' as const;
}

export function GovernancePage({ data }: { data: DashboardData }) {
  const gov = data.governance;
  const registry = gov.registry ?? [];
  const auditTail = [...(gov.audit_log_tail ?? [])].reverse();
  const champion = registry.find((r) => r.role === 'champion');

  const regCols: Array<Column<RegistryEntry>> = [
    {
      key: 'name',
      header: 'Mô hình',
      render: (r) => (
        <span className="model-cell">
          <span className="mono">{r.name}</span>
          <span className="muted tiny">{r.version}</span>
        </span>
      ),
      sortValue: (r) => `${r.name}:${r.version}`,
    },
    {
      key: 'role',
      header: 'Vai trò',
      render: (r) => <Badge tone={roleTone(r.role)}>{r.role}</Badge>,
      sortValue: (r) => r.role,
    },
    {
      key: 'source',
      header: 'Nguồn dữ liệu',
      render: (r) => (
        <Badge tone={r.synthetic ? 'warn' : 'good'}>
          {r.data_source} · {r.synthetic ? 'synthetic' : 'real'}
        </Badge>
      ),
      sortValue: (r) => r.data_source,
    },
    { key: 'auc', header: 'Test AUC', align: 'right', render: (r) => metric(r.roc_auc, 4), sortValue: (r) => r.roc_auc },
    { key: 'gini', header: 'Gini', align: 'right', render: (r) => metric(r.gini, 4), sortValue: (r) => r.gini },
    { key: 'ks', header: 'KS', align: 'right', render: (r) => metric(r.ks, 4), sortValue: (r) => r.ks },
    { key: 'brier', header: 'Brier', align: 'right', render: (r) => metric(r.brier, 4), sortValue: (r) => r.brier },
    {
      key: 'created',
      header: 'Thời điểm',
      render: (r) => <span className="mono tiny">{r.created_at}</span>,
      sortValue: (r) => r.created_at,
    },
  ];

  const auditCols: Array<Column<AuditEntry>> = [
    { key: 'ts', header: 'Thời điểm', render: (r) => <span className="mono tiny">{r.timestamp}</span>, sortValue: (r) => r.timestamp },
    { key: 'actor', header: 'Tác nhân', render: (r) => <span className="mono">{r.actor}</span>, sortValue: (r) => r.actor },
    { key: 'action', header: 'Hành động', render: (r) => <Badge tone="neutral">{r.action}</Badge>, sortValue: (r) => r.action },
    { key: 'details', header: 'Chi tiết', render: (r) => <span className="mono tiny muted">{detailsText(r.details)}</span> },
  ];

  return (
    <>
      <PageHeader
        title="Quản trị mô hình"
        subtitle="Model Registry, nhật ký kiểm toán và Model Card tự sinh của mô hình đang phục vụ."
      >
        <Badge tone={data.meta.synthetic ? 'warn' : 'good'}>
          {data.meta.synthetic ? 'Dữ liệu giả lập' : 'Dữ liệu thật'}
        </Badge>
      </PageHeader>

      <div className="kpi-grid">
        <Kpi label="Champion hiện tại" sublabel="Đang phục vụ API" value={<span className="mono">{data.meta.champion}</span>} badge={<Badge tone="good">champion</Badge>} />
        <Kpi label="Phiên bản đã đăng ký" sublabel="Model registry" value={num(registry.length)} />
        <Kpi label="Test ROC-AUC" sublabel="Champion" value={metric(champion?.roc_auc, 4)} hint={`Brier ${metric(champion?.brier, 4)}`} />
        <Kpi label="Dấu vân tay dữ liệu" sublabel="SHA-256[:16]" value={<span className="mono">{data.meta.fingerprint}</span>} />
      </div>

      <Callout tone="info" title="Truy xuất nguồn gốc & kiểm toán">
        Mọi phiên bản mô hình lưu kèm mã băm SHA-256 tệp artifact, dấu vân tay tập dữ liệu, siêu tham số và nhật ký ghi nối (`audit_log.jsonl`).
      </Callout>

      <Card title="Model Registry" subtitle={`${registry.length} phiên bản đã đăng ký trong kho cục bộ`}>
        <DataTable
          caption="Danh sách các phiên bản mô hình trong registry"
          rows={registry}
          rowKey={(r) => `${r.name}:${r.version}:${r.created_at}`}
          initialSort={{ key: 'created', dir: 'desc' }}
          columns={regCols}
          maxHeight={420}
        />
      </Card>

      <div className="grid-2">
        <Card title="Model Card (auto-generated)" subtitle={`Champion ${data.meta.champion}`}>
          <pre
            className="mono tiny"
            style={{
              whiteSpace: 'pre-wrap',
              maxHeight: 460,
              overflowY: 'auto',
              margin: 0,
              padding: '12px 14px',
              background: 'var(--bg-soft, #f8fafc)',
              borderRadius: 10,
              lineHeight: 1.55,
            }}
          >
            {gov.model_card}
          </pre>
        </Card>

        <Card title="Nhật ký kiểm toán (Audit Log)" subtitle={`${auditTail.length} sự kiện gần nhất`}>
          <DataTable
            caption="Nhật ký kiểm toán registry"
            rows={auditTail}
            rowKey={(r, i) => `${r.timestamp}-${r.action}-${i}`}
            columns={auditCols}
            maxHeight={460}
            emptyText="Chưa có sự kiện nào trong nhật ký."
          />
        </Card>
      </div>
    </>
  );
}
