export interface MonthlyPoint {
  date: string; // YYYY-MM-01
  year: number;
  month: number; // 1..12
  close: number;
}

const MONTH_NAMES = [
  'Jan',
  'Feb',
  'Mar',
  'Apr',
  'May',
  'Jun',
  'Jul',
  'Aug',
  'Sep',
  'Oct',
  'Nov',
  'Dec',
];

function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

function monthIndex(year: number, month: number): number {
  return year * 12 + (month - 1);
}

function fromMonthIndex(idx: number): { year: number; month: number; date: string } {
  const year = Math.floor(idx / 12);
  const month = (idx % 12) + 1;
  return {
    year,
    month,
    date: `${year}-${String(month).padStart(2, '0')}-01`,
  };
}

export function addMonths(year: number, month: number, offset: number): {
  year: number;
  month: number;
  date: string;
} {
  return fromMonthIndex(monthIndex(year, month) + offset);
}

export function formatMonthYear(dateStr: string): string {
  const parts = dateStr.split('-');
  if (parts.length < 2) return dateStr;
  const year = parts[0];
  const m = Number(parts[1]);
  return `${MONTH_NAMES[m - 1] ?? parts[1]} ${year}`;
}

export function formatCurrency(value: number, decimals = 2): string {
  return (
    '$' +
    value.toLocaleString('en-US', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    })
  );
}

function parseDateToYearMonth(raw: string): { year: number; month: number; ts: number } | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  const isoMatch = /^(\d{4})-(\d{1,2})(?:-(\d{1,2}))?/.exec(trimmed);
  if (isoMatch) {
    const year = Number(isoMatch[1]);
    const month = Number(isoMatch[2]);
    const day = isoMatch[3] ? Number(isoMatch[3]) : 1;
    if (month >= 1 && month <= 12 && day >= 1 && day <= 31) {
      return { year, month, ts: Date.UTC(year, month - 1, day) };
    }
  }

  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) return null;
  return {
    year: parsed.getUTCFullYear(),
    month: parsed.getUTCMonth() + 1,
    ts: parsed.getTime(),
  };
}

export function parseMonthlyCsv(csvText: string): MonthlyPoint[] {
  const cleaned = csvText.replace(/^\uFEFF/, '');
  const lines = cleaned
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 2) {
    throw new Error('CSV tidak memiliki cukup baris data.');
  }

  const headers = parseCsvLine(lines[0]);
  if (headers.length < 2) {
    throw new Error('CSV harus memiliki minimal 2 kolom (Date, Close).');
  }

  const lowerHeaders = headers.map((h) => h.toLowerCase());
  const dateIdx = lowerHeaders.indexOf('date') !== -1 ? lowerHeaders.indexOf('date') : 0;
  const closeIdx = lowerHeaders.indexOf('close') !== -1 ? lowerHeaders.indexOf('close') : 1;

  const rawRows: { year: number; month: number; ts: number; close: number }[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = parseCsvLine(lines[i]);
    if (cols.length <= Math.max(dateIdx, closeIdx)) continue;
    const dateInfo = parseDateToYearMonth(cols[dateIdx]);
    const closeVal = Number(cols[closeIdx]);
    if (!dateInfo || !Number.isFinite(closeVal)) continue;
    rawRows.push({ ...dateInfo, close: closeVal });
  }

  if (rawRows.length === 0) {
    throw new Error('Tidak ada baris data Date/Close yang valid pada CSV.');
  }

  rawRows.sort((a, b) => a.ts - b.ts);

  const byMonth = new Map<number, number>();
  for (const row of rawRows) {
    byMonth.set(monthIndex(row.year, row.month), row.close);
  }

  const keys = Array.from(byMonth.keys()).sort((a, b) => a - b);
  const startIdx = keys[0];
  const endIdx = keys[keys.length - 1];

  const series: MonthlyPoint[] = [];
  const knownIndices: number[] = [];

  for (let idx = startIdx; idx <= endIdx; idx++) {
    const info = fromMonthIndex(idx);
    const val = byMonth.get(idx);
    if (val !== undefined) {
      knownIndices.push(idx - startIdx);
      series.push({ ...info, close: val });
    } else {
      series.push({ ...info, close: NaN });
    }
  }

  for (let k = 0; k < knownIndices.length - 1; k++) {
    const left = knownIndices[k];
    const right = knownIndices[k + 1];
    if (right - left <= 1) continue;
    const vLeft = series[left].close;
    const vRight = series[right].close;
    const span = right - left;
    for (let j = left + 1; j < right; j++) {
      series[j].close = vLeft + ((vRight - vLeft) * (j - left)) / span;
    }
  }

  return series;
}

export function buildForecastCsv(rows: { date: string; forecast: number }[]): string {
  const header = 'Date,Forecast';
  const body = rows.map((r) => `${r.date},${r.forecast.toFixed(2)}`);
  return [header, ...body].join('\n');
}
