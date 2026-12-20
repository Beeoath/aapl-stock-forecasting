export type ModelMode = 'add' | 'mul';

export interface HoltWintersResult {
  fittedValues: number[];
  forecast: number[];
  residualStd: number;
}

export interface EvalMetrics {
  mape: number;
  rmse: number;
  mae: number;
}

export interface OlsResult {
  intercept: number;
  slope: number;
  rSquared: number;
  fittedValues: number[];
}

const SEASONAL_PERIODS = 12;

function mean(arr: number[]): number {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

function popStd(arr: number[]): number {
  const m = mean(arr);
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / arr.length);
}

export function fitOLS(values: number[]): OlsResult {
  const n = values.length;
  if (n === 0) return { intercept: 0, slope: 0, rSquared: 0, fittedValues: [] };
  if (n === 1) return { intercept: values[0], slope: 0, rSquared: 1, fittedValues: [values[0]] };

  const xMean = (n - 1) / 2;
  const yMean = mean(values);

  let sxx = 0;
  let sxy = 0;
  let sst = 0;
  for (let t = 0; t < n; t++) {
    const dx = t - xMean;
    const dy = values[t] - yMean;
    sxx += dx * dx;
    sxy += dx * dy;
    sst += dy * dy;
  }

  const slope = sxx === 0 ? 0 : sxy / sxx;
  const intercept = yMean - slope * xMean;
  const fittedValues = new Array<number>(n);
  let sse = 0;

  for (let t = 0; t < n; t++) {
    const pred = intercept + slope * t;
    fittedValues[t] = pred;
    const err = values[t] - pred;
    sse += err * err;
  }

  const rSquared = sst === 0 ? 1 : 1 - sse / sst;
  return { intercept, slope, rSquared, fittedValues };
}

function estimateInitialState(
  data: number[],
  trend: ModelMode,
  seasonal: ModelMode,
  m: number
): { l0: number; b0: number; s0: number[] } {
  const n = data.length;
  const fullCycles = Math.floor(n / m);

  if (fullCycles >= 2) {
    const cycleMeans: number[] = [];
    for (let c = 0; c < fullCycles; c++) {
      let sum = 0;
      for (let j = 0; j < m; j++) sum += data[c * m + j];
      cycleMeans.push(sum / m);
    }

    const firstMean = cycleMeans[0];
    const secondMean = cycleMeans[1];
    const b0 =
      trend === 'add'
        ? (secondMean - firstMean) / m
        : firstMean > 0 && secondMean > 0
          ? Math.pow(secondMean / firstMean, 1 / m)
          : 1;

    const l0 =
      trend === 'add'
        ? firstMean - ((m + 1) / 2) * b0
        : firstMean / Math.pow(Math.max(b0, 1e-6), (m + 1) / 2);

    const s0 = new Array<number>(m).fill(seasonal === 'add' ? 0 : 1);
    const cyclesToUse = Math.min(fullCycles, 3);
    for (let j = 0; j < m; j++) {
      let acc = 0;
      for (let c = 0; c < cyclesToUse; c++) {
        const y = data[c * m + j];
        const cm = cycleMeans[c];
        acc += seasonal === 'add' ? y - cm : cm === 0 ? 1 : y / cm;
      }
      s0[j] = acc / cyclesToUse;
    }

    if (seasonal === 'add') {
      const avgS = mean(s0);
      for (let j = 0; j < m; j++) s0[j] -= avgS;
    } else {
      const avgS = mean(s0);
      if (avgS !== 0) {
        for (let j = 0; j < m; j++) s0[j] /= avgS;
      }
    }

    return { l0, b0, s0 };
  }

  const yMean = mean(data);
  const s0 = new Array<number>(m).fill(seasonal === 'add' ? 0 : 1);
  for (let j = 0; j < Math.min(m, n); j++) {
    s0[j] = seasonal === 'add' ? data[j] - yMean : yMean === 0 ? 1 : data[j] / yMean;
  }
  return { l0: yMean, b0: trend === 'add' ? 0 : 1, s0 };
}

export function fitHoltWinters(
  data: number[],
  alpha: number,
  beta: number,
  gamma: number,
  trend: ModelMode,
  seasonal: ModelMode,
  horizon: number,
  seasonalPeriods = SEASONAL_PERIODS
): HoltWintersResult {
  const n = data.length;
  if (n < seasonalPeriods) {
    throw new Error(
      `Data minimal membutuhkan ${seasonalPeriods} bulan untuk model Holt-Winters musiman.`
    );
  }

  if (trend === 'mul' || seasonal === 'mul') {
    for (let i = 0; i < n; i++) {
      if (data[i] <= 0) {
        throw new Error(
          'Mode multiplicative membutuhkan seluruh nilai harga Close bernilai positif (> 0).'
        );
      }
    }
  }

  const m = seasonalPeriods;
  const init = estimateInitialState(data, trend, seasonal, m);

  let l = init.l0;
  let b = init.b0;
  const s = init.s0.slice();

  const fittedValues = new Array<number>(n);

  for (let t = 0; t < n; t++) {
    const y = data[t];
    const sIdx = t % m;
    const sPrev = s[sIdx];
    const safeS = seasonal === 'mul' && Math.abs(sPrev) < 1e-8 ? 1e-8 : sPrev;

    const levelTrend = trend === 'add' ? l + b : l * b;
    const yHat = seasonal === 'add' ? levelTrend + sPrev : levelTrend * safeS;
    fittedValues[t] = yHat;

    const deseasonalized = seasonal === 'add' ? y - sPrev : y / safeS;
    const newL = alpha * deseasonalized + (1 - alpha) * levelTrend;
    const safeOldL = Math.abs(l) < 1e-8 ? 1e-8 : l;
    const safeNewL = Math.abs(newL) < 1e-8 ? 1e-8 : newL;

    const newB =
      trend === 'add'
        ? beta * (newL - l) + (1 - beta) * b
        : beta * (newL / safeOldL) + (1 - beta) * b;

    const newS =
      seasonal === 'add'
        ? gamma * (y - newL) + (1 - gamma) * sPrev
        : gamma * (y / safeNewL) + (1 - gamma) * safeS;

    l = newL;
    b = newB;
    s[sIdx] = newS;
  }

  const forecast = new Array<number>(horizon);
  for (let h = 1; h <= horizon; h++) {
    const sVal = s[(n + h - 1) % m];
    const lt = trend === 'add' ? l + h * b : l * Math.pow(b, h);
    forecast[h - 1] = seasonal === 'add' ? lt + sVal : lt * sVal;
  }

  const residuals = new Array<number>(n);
  for (let t = 0; t < n; t++) residuals[t] = data[t] - fittedValues[t];

  return { fittedValues, forecast, residualStd: popStd(residuals) };
}

export function computeMetrics(actual: number[], predicted: number[]): EvalMetrics {
  const n = Math.min(actual.length, predicted.length);
  if (n === 0) return { mape: 0, rmse: 0, mae: 0 };

  let sumApe = 0;
  let sumSq = 0;
  let sumAbs = 0;

  for (let i = 0; i < n; i++) {
    const a = actual[i];
    const p = predicted[i];
    const err = a - p;
    sumApe += a !== 0 ? Math.abs(err / a) : 0;
    sumSq += err * err;
    sumAbs += Math.abs(err);
  }

  return {
    mape: (sumApe / n) * 100,
    rmse: Math.sqrt(sumSq / n),
    mae: sumAbs / n,
  };
}
