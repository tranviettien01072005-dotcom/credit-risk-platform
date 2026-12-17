import { LossFormulas } from '../components/Formula';
import { useState, type FormEvent } from 'react';
import { Badge, Callout, Card, EmptyState, Kpi, LoadingBlock, PageHeader } from '../components/ui';
import { postEcl } from '../lib/api';
import { money, num, pct, pct1 } from '../lib/format';
import type { EclResponse } from '../types';

export function EclSimulatorPage() {
  const [pd, setPd] = useState('0.05');
  const [drawn, setDrawn] = useState('200000000');
  const [undrawn, setUndrawn] = useState('0');
  const [contractType, setContractType] = useState('Cash loans');
  const [pdOrigination, setPdOrigination] = useState('');
  const [daysPastDue, setDaysPastDue] = useState('0');
  const [defaultFlag, setDefaultFlag] = useState(false);
  const [result, setResult] = useState<EclResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const payload = {
        pd: Number(pd),
        drawn: Number(drawn),
        undrawn: Number(undrawn || 0),
        contract_type: contractType,
        ...(pdOrigination.trim() !== '' ? { pd_origination: Number(pdOrigination) } : {}),
        days_past_due: Number(daysPastDue || 0),
        default_flag: defaultFlag,
      };
      if (!Number.isFinite(payload.pd) || payload.pd < 0 || payload.pd > 1) {
        throw new Error('PD phải nằm trong khoảng 0 – 1.');
      }
      setResult(await postEcl(payload));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi không xác định');
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <PageHeader title="Mô phỏng tổn thất tín dụng" subtitle="Mô phỏng ECL một khoản vay theo PD, EAD, LGD và các giả định IFRS 9.">
        <Badge tone="warn">Giả định mô phỏng</Badge>
      </PageHeader>

      <Callout tone="warn" title="Kết quả mô phỏng">
        LGD, CCF, EIR, thời hạn và ngưỡng phân tầng là giả định mô phỏng, không được ước lượng hay kiểm định trên dữ liệu Home Credit.
        Không dùng cho báo cáo IFRS 9 thật.
      </Callout>

      <div className="grid-2">
        <Card title="Tham số khoản vay" subtitle="POST /ecl">
          <form inert={loading} onChange={() => { setResult(null); setError(null); }} onSubmit={submit} className="form-grid single">
            <div className="field">
              <label htmlFor="ecl-pd">PD (0 – 1)</label>
              <input id="ecl-pd" type="number" min={0} max={1} step={0.0001} value={pd} onChange={(e) => setPd(e.target.value)} required />
            </div>
            <div className="field">
              <label htmlFor="ecl-drawn">Dư nợ đã rút (drawn)</label>
              <input id="ecl-drawn" type="number" min={0} step="any" value={drawn} onChange={(e) => setDrawn(e.target.value)} required />
            </div>
            <div className="field">
              <label htmlFor="ecl-undrawn">Hạn mức chưa rút (undrawn)</label>
              <input id="ecl-undrawn" type="number" min={0} step="any" value={undrawn} onChange={(e) => setUndrawn(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="ecl-contract">Loại hợp đồng</label>
              <select id="ecl-contract" value={contractType} onChange={(e) => setContractType(e.target.value)}>
                <option value="Cash loans">Cash loans</option>
                <option value="Revolving loans">Revolving loans</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="ecl-pd-orig">
                PD gốc (tuỳ chọn) <span className="field-hint">dùng cho SICR</span>
              </label>
              <input
                id="ecl-pd-orig"
                type="number"
                min={0}
                max={1}
                step={0.0001}
                value={pdOrigination}
                onChange={(e) => setPdOrigination(e.target.value)}
                placeholder="mặc định = PD hiện tại"
              />
            </div>
            <div className="field">
              <label htmlFor="ecl-dpd">Days past due</label>
              <input id="ecl-dpd" type="number" min={0} step={1} value={daysPastDue} onChange={(e) => setDaysPastDue(e.target.value)} />
            </div>
            <div className="field field-check">
              <label htmlFor="ecl-default">
                <input id="ecl-default" type="checkbox" checked={defaultFlag} onChange={(e) => setDefaultFlag(e.target.checked)} /> Đã vỡ nợ
                (default)
              </label>
            </div>
            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={loading}>
                {loading ? 'Đang tính…' : 'Tính ECL'}
              </button>
            </div>
          </form>
        </Card>

        <Card title="Kết quả mô phỏng" subtitle="Đầu ra của risk engine">
          {loading && <LoadingBlock label="Đang tính ECL…" />}
          {error && (
            <Callout tone="bad" title="Không tính được ECL">
              <p>{error}</p>
              <p className="note">Kiểm tra tham số và API /ecl.</p>
            </Callout>
          )}
          {!loading && !error && !result && (
            <EmptyState title="Chưa có kết quả">Nhập tham số và bấm <strong>Tính ECL</strong>.</EmptyState>
          )}
          {result && !loading && (
            <>
              <div className="result-hero compact">
                <div className={`stage-badge stage-${result.stage}`}>Stage {result.stage}</div>
                <div className="result-hero-main">
                  <div className="result-pd">{money(result.ecl_recognised)}</div>
                  <div className="muted">ECL ghi nhận</div>
                </div>
                {result.assumption_based && <Badge tone="warn">assumption-based</Badge>}
              </div>
              <div className="kpi-grid tight">
                <Kpi label="PD" sublabel="đầu vào" value={pct(result.pd, 2)} />
                <Kpi label="LGD" sublabel="giả định" value={pct1(result.lgd)} />
                <Kpi label="EAD" sublabel="drawn + CCF × undrawn" value={money(result.ead)} />
                <Kpi label="CCF" sublabel="giả định" value={pct1(result.ccf)} />
                <Kpi label="EIR" sublabel="chiết khấu" value={pct1(result.eir)} />
                <Kpi label="ECL 12 tháng" sublabel="stage 1" value={money(result.ecl_12m)} />
                <Kpi label="ECL trọn đời" sublabel="lifetime" value={money(result.ecl_lifetime)} />
                <Kpi label="ECL ghi nhận" sublabel={`stage ${result.stage}`} value={money(result.ecl_recognised)} />
              </div>
              <p className="note">{result.note}</p>
            </>
          )}
        </Card>
      </div>

      <Card title="Công thức" subtitle="Minh hoạ cách engine tính">
        <LossFormulas/>
        <p className="note">
          Stage 1 ghi nhận ECL 12 tháng; Stage 2 ghi nhận ECL trọn đời; Stage 3 (đã vỡ nợ) ghi nhận PD = 100% (LGD × EAD). Số liệu chỉ để minh
          hoạ pipeline, không phải ước tính kế toán.
        </p>
        {result && (
          <p className="note">
            Kết quả gần nhất: Stage {result.stage} · tỷ lệ bao phủ {pct(result.ead > 0 ? result.ecl_recognised / result.ead : 0, 2)} trên EAD {money(result.ead)} (LGD {num(result.lgd * 100, 1)}%).
          </p>
        )}
      </Card>
    </>
  );
}
