import { useState, type FormEvent } from 'react';
import { Badge, Callout, Card, EmptyState, LoadingBlock, PageHeader } from '../components/ui';
import { postScore } from '../lib/api';
import { metric, num, pct, score as fmtScore } from '../lib/format';
import type { ScoreResponse } from '../types';

const EXAMPLE_APP: Record<string, string | number> = {
  SK_ID_CURR: '',
  NAME_CONTRACT_TYPE: 'Cash loans',
  CODE_GENDER: 'F',
  FLAG_OWN_CAR: 'N',
  FLAG_OWN_REALTY: 'Y',
  CNT_CHILDREN: 1,
  AMT_INCOME_TOTAL: 135000,
  AMT_CREDIT: 405000,
  AMT_ANNUITY: 20250,
  AMT_GOODS_PRICE: 364500,
  NAME_INCOME_TYPE: 'Working',
  NAME_EDUCATION_TYPE: 'Secondary / secondary special',
  NAME_FAMILY_STATUS: 'Married',
  NAME_HOUSING_TYPE: 'House / apartment',
  DAYS_BIRTH: -13500,
  DAYS_EMPLOYED: -1800,
  DAYS_REGISTRATION: -4000,
  DAYS_ID_PUBLISH: -1200,
  OCCUPATION_TYPE: 'Laborers',
  CNT_FAM_MEMBERS: 3,
  REGION_RATING_CLIENT: 2,
  REGION_RATING_CLIENT_W_CITY: 2,
  EXT_SOURCE_1: 0.31,
  EXT_SOURCE_2: 0.45,
  EXT_SOURCE_3: 0.28,
  FLAG_DOCUMENT_3: 1,
  AMT_REQ_CREDIT_BUREAU_YEAR: 2,
};

const LABELS: Record<string, string> = {
  SK_ID_CURR: "Mã hồ sơ (tùy chọn)",
  NAME_CONTRACT_TYPE: 'Loại hợp đồng',
  CODE_GENDER: 'Giới tính',
  FLAG_OWN_CAR: 'Sở hữu ô tô',
  FLAG_OWN_REALTY: 'Sở hữu bất động sản',
  CNT_CHILDREN: 'Số con',
  AMT_INCOME_TOTAL: 'Thu nhập',
  AMT_CREDIT: 'Khoản vay',
  AMT_ANNUITY: 'Niên kim',
  AMT_GOODS_PRICE: 'Giá trị hàng hoá',
  NAME_INCOME_TYPE: 'Nguồn thu nhập',
  NAME_EDUCATION_TYPE: 'Trình độ học vấn',
  NAME_FAMILY_STATUS: 'Tình trạng hôn nhân',
  NAME_HOUSING_TYPE: 'Hình thức nhà ở',
  DAYS_BIRTH: 'Ngày sinh (âm, ngày)',
  DAYS_EMPLOYED: 'Thời gian làm việc (âm, ngày)',
  DAYS_REGISTRATION: 'Đăng ký (âm, ngày)',
  DAYS_ID_PUBLISH: 'Ngày cấp ID (âm, ngày)',
  OCCUPATION_TYPE: 'Nghề nghiệp',
  CNT_FAM_MEMBERS: 'Số thành viên gia đình',
  REGION_RATING_CLIENT: 'Xếp hạng vùng',
  REGION_RATING_CLIENT_W_CITY: 'Xếp hạng vùng (có thành phố)',
  EXT_SOURCE_1: 'Điểm nguồn ngoài 1',
  EXT_SOURCE_2: 'Điểm nguồn ngoài 2',
  EXT_SOURCE_3: 'Điểm nguồn ngoài 3',
  FLAG_DOCUMENT_3: 'Có tài liệu 3',
  AMT_REQ_CREDIT_BUREAU_YEAR: 'Số lần hỏi CIC / năm',
};

const NUMERIC = new Set([
  'CNT_CHILDREN',
  'AMT_INCOME_TOTAL',
  'AMT_CREDIT',
  'AMT_ANNUITY',
  'AMT_GOODS_PRICE',
  'DAYS_BIRTH',
  'DAYS_EMPLOYED',
  'SK_ID_CURR',
  'DAYS_REGISTRATION',
  'DAYS_ID_PUBLISH',
  'CNT_FAM_MEMBERS',
  'REGION_RATING_CLIENT',
  'REGION_RATING_CLIENT_W_CITY',
  'EXT_SOURCE_1',
  'EXT_SOURCE_2',
  'EXT_SOURCE_3',
  'FLAG_DOCUMENT_3',
  'AMT_REQ_CREDIT_BUREAU_YEAR',
]);

const SELECT_OPTIONS: Record<string, string[]> = {
  NAME_CONTRACT_TYPE: ['Cash loans', 'Revolving loans'],
  CODE_GENDER: ['F', 'M', 'XNA'],
  FLAG_OWN_CAR: ['N', 'Y'],
  FLAG_OWN_REALTY: ['N', 'Y'],
  NAME_INCOME_TYPE: ['Working', 'Commercial associate', 'Pensioner', 'State servant', 'Unemployed', 'Student', 'Businessman'],
  NAME_EDUCATION_TYPE: ['Secondary / secondary special', 'Higher education', 'Incomplete higher', 'Lower secondary', 'Academic degree'],
  NAME_FAMILY_STATUS: ['Married', 'Single / not married', 'Civil marriage', 'Separated', 'Widow'],
  NAME_HOUSING_TYPE: ['House / apartment', 'Rented apartment', 'With parents', 'Municipal apartment', 'Office apartment', 'Co-op apartment'],
  OCCUPATION_TYPE: ['Laborers', 'Sales staff', 'Core staff', 'Managers', 'Drivers', 'High skill tech staff', 'Accountants', 'Medicine staff', 'Security staff', 'Cooking staff', 'Low-skill Laborers', 'IT staff', 'HR staff'],
};

const GROUPS: Array<{ title: string; fields: string[] }> = [
  {
    title: 'Khoản vay',
    fields: ['SK_ID_CURR', 'NAME_CONTRACT_TYPE', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE', 'AMT_INCOME_TOTAL'],
  },
  {
    title: 'Hồ sơ cá nhân',
    fields: ['CODE_GENDER', 'DAYS_BIRTH', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS', 'NAME_FAMILY_STATUS', 'NAME_EDUCATION_TYPE', 'NAME_INCOME_TYPE', 'OCCUPATION_TYPE', 'DAYS_EMPLOYED'],
  },
  {
    title: 'Tài sản & nhà ở',
    fields: ['FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'NAME_HOUSING_TYPE', 'REGION_RATING_CLIENT', 'REGION_RATING_CLIENT_W_CITY'],
  },
  {
    title: 'Tín dụng & xác minh',
    fields: ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'FLAG_DOCUMENT_3', 'AMT_REQ_CREDIT_BUREAU_YEAR'],
  },
];

function initialForm(): Record<string, string> {
  return Object.fromEntries(Object.entries(EXAMPLE_APP).map(([k, v]) => [k, String(v)]));
}

function decisionTone(decision: string) {
  const d = decision.toUpperCase();
  if (d === 'APPROVE') return 'good' as const;
  if (d === 'DECLINE') return 'bad' as const;
  return 'warn' as const;
}

interface ReasonView {
  feature: string;
  method: string;
  detail: string;
  value: string;
  tone: 'good' | 'bad' | 'neutral';
}

function reasonViews(reasons: Array<Record<string, unknown>>): ReasonView[] {
  return reasons.map((r) => {
    const feature = String(r.feature ?? '—');
    if (typeof r.points_lost_vs_best_bin === 'number') {
      const lost = r.points_lost_vs_best_bin;
      const binLabel = typeof r.interval === 'string' && r.interval ? `${r.interval} (${String(r.bin ?? '—')})` : `bin ${String(r.bin ?? '—')}`;
      return {
        feature,
        method: 'WoE scorecard',
        detail: `${binLabel} · ${num(typeof r.points === 'number' ? r.points : null, 2)} điểm`,
        value: `−${num(lost, 2)} điểm`,
        tone: 'bad',
      };
    }
    if (typeof r.contribution_probability === 'number') {
      return { feature, method: 'SHAP', detail: 'Xác suất trước hiệu chỉnh',
               value: '+' + pct(r.contribution_probability, 3), tone: 'bad' };
    }
    const contribution =
      typeof r.contribution_logodds === 'number'
        ? r.contribution_logodds
        : typeof r.shap_logodds === 'number'
          ? r.shap_logodds
          : null;
    const method = typeof r.method === 'string' ? r.method : 'SHAP';
    const direction = typeof r.direction === 'string' ? r.direction : '';
    return {
      feature,
      method,
      detail: direction || '—',
      value: contribution === null ? '—' : `${contribution > 0 ? '+' : ''}${num(contribution, 4)} log-odds`,
      tone: contribution === null ? 'neutral' : contribution > 0 ? 'bad' : 'good',
    };
  });
}

export function LoanAssessmentPage() {
  const [form, setForm] = useState<Record<string, string>>(initialForm);
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function update(field: string, value: string) {
    setForm((prev) => ({ ...prev, [field]: value }));
  }

  function reset() {
    setForm(initialForm());
    setResult(null);
    setError(null);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError(null);
    const application: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(form)) {
      if (NUMERIC.has(key)) {
        if (value.trim() === '') continue;
        const parsed = Number(value);
        if (Number.isFinite(parsed)) application[key] = parsed;
      } else if (value.trim() !== '') {
        application[key] = value;
      }
    }
    try {
      setResult(await postScore(application));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi không xác định');
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  const reasons = result ? reasonViews(result.reasons) : [];

  return (
    <>
      <PageHeader
        title="Chấm điểm khoản vay"
        subtitle="Nhập thông tin khoản vay để xem xác suất vỡ nợ, hạng và các yếu tố ảnh hưởng."
      >
        <button type="button" className="btn btn-ghost" onClick={reset} disabled={loading}>
          Nạp ví dụ
        </button>
      </PageHeader>

      <div className="assessment-layout">
        <Card title="Thông tin người vay" subtitle="Mở từng mục để kiểm tra và điều chỉnh dữ liệu mẫu.">
          <form inert={loading} onChange={() => { setResult(null); setError(null); }} onSubmit={submit}>
            {GROUPS.map((group, index) => (
              <details key={group.title} open={index===0} className="loan-group">
                <summary><b>0{index+1}</b>{group.title}</summary>
                <div className="form-grid">
                  {group.fields.map((field) => {
                    const id = `app-${field}`;
                    const options = SELECT_OPTIONS[field];
                    return (
                      <div className="field" key={field}>
                        <label htmlFor={id}>
                          {LABELS[field] ?? field}
                          <span className="field-code">{field}</span>
                        </label>
                        {options ? (
                          <select id={id} value={form[field] ?? ''} onChange={(e) => update(field, e.target.value)}>
                            {options.map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            id={id}
                            type={NUMERIC.has(field) ? 'number' : 'text'}
                            step="any"
                            value={form[field] ?? ''}
                            onChange={(e) => update(field, e.target.value)}
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              </details>
            ))}
            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={loading}>
                {loading ? 'Đang chấm điểm…' : 'Chấm điểm'}
              </button>
              <button type="button" className="btn btn-ghost" onClick={reset} disabled={loading}>
                Nạp ví dụ
              </button>
              
            </div>
          </form>
        </Card>

        <div className="assessment-result">
          <Card title="Kết quả" subtitle="Kết quả từ mô hình đang phục vụ">
            {loading && <LoadingBlock label="Đang chấm điểm hồ sơ…" />}
            {error && (
              <Callout tone="bad" title="Không chấm được điểm">
                <p>{error}</p>
                <p className="note">Kiểm tra API đang chạy và champion model đã được đăng ký.</p>
              </Callout>
            )}
            {!loading && !error && !result && (
              <EmptyState title="Chưa có kết quả">
                Nhập hồ sơ và bấm <strong>Chấm điểm</strong> để xem kết quả.
              </EmptyState>
            )}
            {result && !loading && (
              <>
                {!result.history_available && <p className="callout callout-warn">Thiếu lịch sử tín dụng. Kết quả chỉ dùng để minh họa.</p>}
                <div className="result-hero">
                  <div className={`grade-big grade-${result.grade}`}>{result.grade}</div>
                  <div className="result-hero-main">
                    <div className="result-pd">{pct(result.pd, 2)}</div>
                    <div className="muted">PD · điểm {fmtScore(result.score)}</div>
                  </div>
                  <Badge tone={decisionTone(result.decision)}>{result.decision}</Badge>
                </div>
                <dl className="deflist compact">
                  <div>
                    <dt>Model</dt>
                    <dd className="mono">{result.model} · {result.synthetic ? 'Dữ liệu giả lập' : 'Dữ liệu thật'}</dd>
                  </div>
                  <div>
                    <dt>Điểm</dt>
                    <dd>{fmtScore(result.score)}</dd>
                  </div>
                  <div>
                    <dt>PD</dt>
                    <dd>{pct(result.pd, 3)}</dd>
                  </div>
                  <div>
                    <dt>Threshold</dt>
                    <dd>{metric(result.threshold, 4)}</dd>
                  </div>
                  <div>
                    <dt>Quyết định</dt>
                    <dd>{result.decision}</dd>
                  </div>
                  <div>
                    <dt>Hạng</dt>
                    <dd>{result.grade}</dd>
                  </div>
                </dl>

                <h3 className="sub-title">Lý do chính</h3>
                {reasons.length === 0 ? (
                  <p className="note">Không có lý do nào được trả về cho hồ sơ này.</p>
                ) : (
                  <ul className="reason-list">
                    {reasons.map((r, i) => (
                      <li key={`${r.feature}-${i}`}>
                        <span className={`reason-dot reason-${r.tone}`} aria-hidden="true" />
                        <div>
                          <div className="reason-head">
                            <span className="mono">{r.feature}</span>
                            <Badge tone="neutral">{r.method}</Badge>
                          </div>
                          <div className="reason-detail">
                            {r.detail} · <strong>{r.value}</strong>
                          </div>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="note">
                  Lý do có thể đến từ WoE scorecard (điểm mất so với bin tốt nhất) hoặc SHAP hoặc hệ số tuyến tính. Không phải quan hệ nhân quả.
                </p>
              </>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}
