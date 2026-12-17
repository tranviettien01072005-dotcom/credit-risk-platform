const DASH = '—';

export function isNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

export function num(v: number | null | undefined, digits = 0): string {
  if (!isNum(v)) return DASH;
  return v.toLocaleString('vi-VN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function pct(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH;
  return `${(v * 100).toLocaleString('vi-VN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}%`;
}

export function pct1(v: number | null | undefined): string {
  return pct(v, 1);
}

export function score(v: number | null | undefined): string {
  return isNum(v) ? num(v, 1) : DASH;
}

export function metric(v: number | null | undefined, digits = 3): string {
  return isNum(v) ? num(v, digits) : DASH;
}

export function money(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${num(v / 1e9, 2)} tỷ`;
  if (abs >= 1e6) return `${num(v / 1e6, 1)} tr`;
  if (abs >= 1e3) return `${num(v / 1e3, 0)} ng`;
  return num(v, 0);
}

export function int(v: number | null | undefined): string {
  return num(v, 0);
}

export function dateTime(v: string | null | undefined): string {
  if (!v) return DASH;
  const d = new Date(v);
  if (Number.isNaN(d.getTime())) return v;
  return d.toLocaleString('vi-VN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function shortDate(v: string | null | undefined): string {
  if (!v) return DASH;
  const d = new Date(v);
  if (Number.isNaN(d.getTime())) return v;
  return d.toLocaleDateString('vi-VN', { year: 'numeric', month: '2-digit', day: '2-digit' });
}

export function binLabel(left: number, right: number): string {
  return `${num(left, 2)} – ${num(right, 2)}`;
}

export function gradeForPd(pd: number): string {
  if (pd < 0.01) return 'A';
  if (pd < 0.025) return 'B';
  if (pd < 0.05) return 'C';
  if (pd < 0.1) return 'D';
  if (pd < 0.2) return 'E';
  return 'F';
}

export function bandTone(band: string): 'good' | 'warn' | 'bad' | 'neutral' {
  const b = band.toLowerCase();
  if (b === 'stable' || b === 'pass' || b === 'ok' || b === 'low') return 'good';
  if (b === 'monitor' || b === 'warn' || b === 'medium') return 'warn';
  if (b === 'shift' || b === 'fail' || b === 'high') return 'bad';
  return 'neutral';
}

export function truncate(v: string, max = 42): string {
  return v.length > max ? `${v.slice(0, max - 1)}…` : v;
}

export function titleCase(v: string): string {
  return v
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function detailsText(v: unknown): string {
  if (v === null || v === undefined) return DASH;
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}
