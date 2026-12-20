import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatCurrency, formatMonthYear } from '../lib/data';

// Maksimal 3 warna untuk chart sesuai arah desain terminal
const ACCENT = '#00e676';
const ACTUAL = '#cfd8d3';
const MUTED_LINE = '#566960';
const GRID = '#19241f';
const AXIS_TEXT = '#7f948a';
const BORDER = '#1e2a24';

export interface ForecastChartPoint {
  date: string;
  actual?: number;
  forecast?: number;
  band?: [number, number];
}

export interface EvalChartPoint {
  date: string;
  train?: number;
  test?: number;
  pred?: number;
}

export interface RegressionChartPoint {
  date: string;
  actual: number;
  fitted: number;
}

interface TooltipPayloadEntry {
  dataKey?: string;
  name?: string;
  value?: number | [number, number];
  color?: string;
}

function CustomTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: TooltipPayloadEntry[];
  label?: string;
}) {
  if (!active || !payload || payload.length === 0) return null;

  const visible = payload.filter(
    (entry) =>
      entry.dataKey !== 'band' &&
      entry.value !== undefined &&
      typeof entry.value === 'number'
  );
  if (visible.length === 0) return null;

  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">{label ? formatMonthYear(label) : ''}</div>
      {visible.map((entry) => (
        <div key={String(entry.dataKey)} className="chart-tooltip-row">
          <span style={{ color: entry.color || ACTUAL }}>{entry.name}</span>
          <span>{formatCurrency(entry.value as number)}</span>
        </div>
      ))}
    </div>
  );
}

export function ForecastChart({
  data,
  showBand,
}: {
  data: ForecastChartPoint[];
  showBand: boolean;
}) {
  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-line" style={{ borderTopColor: ACTUAL }} />
          Aktual
        </span>
        {showBand && (
          <span className="legend-item">
            <span className="legend-swatch" />
            Interval +/-1,96 sigma
          </span>
        )}
        <span className="legend-item">
          <span className="legend-line dashed" style={{ borderTopColor: ACCENT }} />
          Forecast
        </span>
      </div>

      <ResponsiveContainer width="100%" height={440}>
        <ComposedChart data={data} margin={{ top: 12, right: 12, left: 6, bottom: 8 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="2 3" />
          <XAxis
            dataKey="date"
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={formatMonthYear}
            minTickGap={48}
          />
          <YAxis
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={(v: number) => `$${v.toFixed(0)}`}
            domain={['auto', 'auto']}
          />
          <Tooltip content={<CustomTooltip />} />
          {showBand && (
            <Area
              type="linear"
              dataKey="band"
              name="Interval +/-1,96 sigma"
              fill="rgba(0, 230, 118, 0.08)"
              stroke="rgba(0,0,0,0)"
              isAnimationActive={false}
              connectNulls={false}
              activeDot={false}
            />
          )}
          <Line
            type="linear"
            dataKey="actual"
            name="Aktual"
            stroke={ACTUAL}
            strokeWidth={1.6}
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
          <Line
            type="linear"
            dataKey="forecast"
            name="Forecast"
            stroke={ACCENT}
            strokeWidth={1.8}
            strokeDasharray="6 4"
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function EvaluationChart({ data }: { data: EvalChartPoint[] }) {
  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-line" style={{ borderTopColor: MUTED_LINE }} />
          Train
        </span>
        <span className="legend-item">
          <span className="legend-line" style={{ borderTopColor: ACTUAL }} />
          Test (aktual)
        </span>
        <span className="legend-item">
          <span className="legend-line dashed" style={{ borderTopColor: ACCENT }} />
          Prediksi
        </span>
      </div>

      <ResponsiveContainer width="100%" height={380}>
        <LineChart data={data} margin={{ top: 12, right: 12, left: 6, bottom: 8 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="2 3" />
          <XAxis
            dataKey="date"
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={formatMonthYear}
            minTickGap={48}
          />
          <YAxis
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={(v: number) => `$${v.toFixed(0)}`}
            domain={['auto', 'auto']}
          />
          <Tooltip content={<CustomTooltip />} />
          <Line
            type="linear"
            dataKey="train"
            name="Train"
            stroke={MUTED_LINE}
            strokeWidth={1.4}
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
          <Line
            type="linear"
            dataKey="test"
            name="Test (aktual)"
            stroke={ACTUAL}
            strokeWidth={1.8}
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
          <Line
            type="linear"
            dataKey="pred"
            name="Prediksi"
            stroke={ACCENT}
            strokeWidth={1.8}
            strokeDasharray="6 4"
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function RegressionChart({ data }: { data: RegressionChartPoint[] }) {
  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-line" style={{ borderTopColor: ACTUAL }} />
          Aktual
        </span>
        <span className="legend-item">
          <span className="legend-line dashed" style={{ borderTopColor: ACCENT }} />
          Regresi
        </span>
      </div>

      <ResponsiveContainer width="100%" height={380}>
        <LineChart data={data} margin={{ top: 12, right: 12, left: 6, bottom: 8 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="2 3" />
          <XAxis
            dataKey="date"
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={formatMonthYear}
            minTickGap={48}
          />
          <YAxis
            tick={{ fill: AXIS_TEXT, fontSize: 11 }}
            stroke={BORDER}
            tickFormatter={(v: number) => `$${v.toFixed(0)}`}
            domain={['auto', 'auto']}
          />
          <Tooltip content={<CustomTooltip />} />
          <Line
            type="linear"
            dataKey="actual"
            name="Aktual"
            stroke={ACTUAL}
            strokeWidth={1.6}
            dot={false}
            isAnimationActive={false}
          />
          <Line
            type="linear"
            dataKey="fitted"
            name="Regresi"
            stroke={ACCENT}
            strokeWidth={1.8}
            strokeDasharray="6 4"
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
