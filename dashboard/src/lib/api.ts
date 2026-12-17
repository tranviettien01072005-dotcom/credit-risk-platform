import type { DashboardData, EclRequest, EclResponse, ScoreResponse } from '../types';

export const LOAD_ERROR_MESSAGE =
  'Không tải được dữ liệu. Chạy `python -m crip train` rồi `python -m crip analyze` và khởi động API bằng `python -m crip serve`.';

async function readError(res: Response): Promise<string> {
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === 'string') return detail;
      return JSON.stringify(detail);
    }
  } catch {
    // fall through to status text
  }
  return `HTTP ${res.status} ${res.statusText}`;
}

export async function fetchDashboard(signal?: AbortSignal): Promise<DashboardData> {
  const res = await fetch('/dashboard/summary', { signal, headers: { Accept: 'application/json' } });
  if (res.status === 409) throw new Error('Báo cáo chưa khớp mô hình hiện tại. Hãy chạy lại monitor và analyze.');
  if (!res.ok) throw new Error(LOAD_ERROR_MESSAGE);
  return (await res.json()) as DashboardData;
}

export async function postScore(application: Record<string, unknown>): Promise<ScoreResponse> {
  const res = await fetch('/score', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({ application, top_k_reasons: 5 }),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as ScoreResponse;
}

export async function postEcl(payload: EclRequest): Promise<EclResponse> {
  const res = await fetch('/ecl', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await readError(res));
  return (await res.json()) as EclResponse;
}
