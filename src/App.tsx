import { ChangeEvent, useMemo, useRef, useState } from 'react';
import defaultCsvText from '../aapl_monthly.csv?raw';
import {
  EvaluationChart,
  EvalChartPoint,
  ForecastChart,
  ForecastChartPoint,
  RegressionChart,
  RegressionChartPoint,
} from './components/ForecastCharts';
import {
  addMonths,
  buildForecastCsv,
  formatCurrency,
  formatMonthYear,
  MonthlyPoint,
  parseMonthlyCsv,
} from './lib/data';
import { computeMetrics, fitHoltWinters, fitOLS, ModelMode } from './lib/forecasting';

type TabKey = 'forecast' | 'eval' | 'regression' | 'data';

function NavIcon({ name }: { name: 'show_chart' | 'target' | 'trending_up' | 'table_chart' | 'download' }) {
  const common = {
    width: 15,
    height: 15,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.9,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  };
  switch (name) {
    case 'show_chart':
      return (
        <svg {...common}>
          <path d="M3 17l6-6 4 4 8-8" />
        </svg>
      );
    case 'target':
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" />
          <circle cx="12" cy="12" r="5" />
          <circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none" />
        </svg>
      );
    case 'trending_up':
      return (
        <svg {...common}>
          <path d="M3 17l6-6 4 4 7-7" />
          <path d="M14 8h6v6" />
        </svg>
      );
    case 'table_chart':
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="16" rx="2" />
          <path d="M3 10h18" />
          <path d="M9 10v10" />
        </svg>
      );
    case 'download':
      return (
        <svg {...common}>
          <path d="M12 4v11" />
          <path d="M7 11l5 5 5-5" />
          <path d="M5 20h14" />
        </svg>
      );
  }
}

function KpiCard({
  label,
  value,
  sub = '',
  cls = 'neutral',
}: {
  label: string;
  value: string;
  sub?: string;
  cls?: 'up' | 'down' | 'neutral';
}) {
  return (
    <div className="kpi-card">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className={`kpi-sub ${cls}`}>{sub}</div>}
    </div>
  );
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<TabKey>('forecast');

  const defaultSeries = useMemo(() => {
    try {
      return { ok: true as const, data: parseMonthlyCsv(defaultCsvText) };
    } catch {
      return {
        ok: false as const,
        error: 'File aapl_monthly.csv tidak ditemukan atau tidak valid.',
      };
    }
  }, []);

  const [uploadedSeries, setUploadedSeries] = useState<MonthlyPoint[] | null>(null);
  const [uploadedName, setUploadedName] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [alpha, setAlpha] = useState(0.05);
  const [beta, setBeta] = useState(0.1);
  const [gamma, setGamma] = useState(0.1);
  const [trend, setTrend] = useState<ModelMode>('add');
  const [seasonal, setSeasonal] = useState<ModelMode>('add');
  const [testSize, setTestSize] = useState(12);
  const [horizon, setHorizon] = useState(12);
  const [showBand, setShowBand] = useState(true);

  const series = uploadedSeries ?? (defaultSeries.ok ? defaultSeries.data : null);
  const activeSource = uploadedName ?? 'aapl_monthly.csv';
  const loadError = uploadError ?? (!defaultSeries.ok ? defaultSeries.error : null);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseMonthlyCsv(String(reader.result ?? ''));
        setUploadedSeries(parsed);
        setUploadedName(file.name);
        setUploadError(null);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Gagal membaca file CSV.');
      }
    };
    reader.readAsText(file);
  };

  const handleClearUpload = () => {
    setUploadedSeries(null);
    setUploadedName(null);
    setUploadError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const analysis = useMemo(() => {
    if (!series || series.length === 0) return null;
    try {
      const values = series.map((p) => p.close);
      const effectiveTestSize = Math.min(testSize, Math.max(1, values.length - 12));
      const trainSeries = series.slice(0, -effectiveTestSize);
      const testSeries = series.slice(-effectiveTestSize);

      const evalModel = fitHoltWinters(
        trainSeries.map((p) => p.close),
        alpha,
        beta,
        gamma,
        trend,
        seasonal,
        effectiveTestSize
      );
      const testPred = evalModel.forecast;
      const metrics = computeMetrics(
        testSeries.map((p) => p.close),
        testPred
      );

      const fullModel = fitHoltWinters(
        values,
        alpha,
        beta,
        gamma,
        trend,
        seasonal,
        horizon
      );
      const lastPoint = series[series.length - 1];
      const futureRows = fullModel.forecast.map((val, i) => {
        const step = i + 1;
        const band = 1.96 * fullModel.residualStd * Math.sqrt(step);
        return {
          date: addMonths(lastPoint.year, lastPoint.month, step).date,
          forecast: val,
          lower: val - band,
          upper: val + band,
        };
      });

      const last = lastPoint.close;
      const endForecast = fullModel.forecast[fullModel.forecast.length - 1];
      const changePct = (endForecast / last - 1) * 100;
      const quality =
        metrics.mape < 10
          ? 'Sangat akurat'
          : metrics.mape < 20
            ? 'Cukup akurat'
            : 'Kurang akurat';
      const qcls: 'up' | 'down' | 'neutral' =
        metrics.mape < 10 ? 'up' : metrics.mape < 20 ? 'neutral' : 'down';

      const ols = fitOLS(values);

      const forecastChartData: ForecastChartPoint[] = [
        ...series.map((p) => ({ date: p.date, actual: p.close })),
        ...futureRows.map((r) => ({
          date: r.date,
          forecast: r.forecast,
          band: [r.lower, r.upper] as [number, number],
        })),
      ];

      const evalChartData: EvalChartPoint[] = [
        ...trainSeries.map((p) => ({ date: p.date, train: p.close })),
        ...testSeries.map((p, idx) => ({
          date: p.date,
          test: p.close,
          pred: testPred[idx],
        })),
      ];

      const errorTableRows = testSeries.map((p, idx) => {
        const pred = testPred[idx];
        const errPct = p.close !== 0 ? (Math.abs(p.close - pred) / p.close) * 100 : 0;
        return { date: p.date, actual: p.close, pred, errPct };
      });

      const regressionChartData: RegressionChartPoint[] = series.map((p, idx) => ({
        date: p.date,
        actual: p.close,
        fitted: ols.fittedValues[idx],
      }));

      return {
        ok: true as const,
        last,
        lastDate: lastPoint.date,
        firstDate: series[0].date,
        endForecast,
        changePct,
        metrics,
        quality,
        qcls,
        futureRows,
        ols,
        forecastChartData,
        evalChartData,
        errorTableRows,
        regressionChartData,
      };
    } catch (err) {
      return {
        ok: false as const,
        error: err instanceof Error ? err.message : 'Gagal menghitung model Holt-Winters.',
      };
    }
  }, [series, alpha, beta, gamma, trend, seasonal, testSize, horizon]);

  const handleDownloadCsv = () => {
    if (!analysis || !analysis.ok) return;
    const csv = buildForecastCsv(analysis.futureRows);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'aapl_forecast.csv';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-shell">
      {!sidebarOpen && (
        <button
          type="button"
          className="sidebar-open-btn"
          onClick={() => setSidebarOpen(true)}
          aria-label="Buka sidebar parameter"
        >
          Parameter
        </button>
      )}

      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-top-row">
          <button
            type="button"
            className="sidebar-hide-btn"
            onClick={() => setSidebarOpen(false)}
            aria-label="Sembunyikan sidebar"
          >
            Tutup
          </button>
        </div>

        <div className="sidebar-section-title">Sumber data</div>
        <div className="control-group">
          <span className="control-label">Upload CSV (Date, Close)</span>
          <div className="uploader-box">
            <span className="uploader-hint">
              Gunakan CSV dengan kolom Date dan Close untuk mengganti dataset bawaan.
            </span>
            <div className="uploader-actions">
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                className="file-input-hidden"
                onChange={handleFileChange}
              />
              <button
                type="button"
                className="btn-flat"
                onClick={() => fileInputRef.current?.click()}
              >
                Pilih file
              </button>
              {uploadedName && (
                <button
                  type="button"
                  className="btn-flat btn-reset"
                  onClick={handleClearUpload}
                >
                  Reset
                </button>
              )}
            </div>
          </div>
          <div className="sidebar-file-note">
            Aktif: <strong>{activeSource}</strong>
          </div>
        </div>

        <hr className="sidebar-divider" />

        <div className="sidebar-section-title">Parameter model</div>

        <div className="control-group">
          <div className="control-label">
            <span>Alpha (level)</span>
            <span className="control-value">{alpha.toFixed(2)}</span>
          </div>
          <input
            type="range"
            className="slider"
            min={0.01}
            max={1}
            step={0.01}
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
          <div className="slider-bounds">
            <span>0.01</span>
            <span>1.00</span>
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Beta (trend)</span>
            <span className="control-value">{beta.toFixed(2)}</span>
          </div>
          <input
            type="range"
            className="slider"
            min={0.01}
            max={1}
            step={0.01}
            value={beta}
            onChange={(e) => setBeta(Number(e.target.value))}
          />
          <div className="slider-bounds">
            <span>0.01</span>
            <span>1.00</span>
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Gamma (seasonal)</span>
            <span className="control-value">{gamma.toFixed(2)}</span>
          </div>
          <input
            type="range"
            className="slider"
            min={0.01}
            max={1}
            step={0.01}
            value={gamma}
            onChange={(e) => setGamma(Number(e.target.value))}
          />
          <div className="slider-bounds">
            <span>0.01</span>
            <span>1.00</span>
          </div>
        </div>

        <div className="control-group">
          <label htmlFor="trend-select" className="control-label">
            Trend
          </label>
          <select
            id="trend-select"
            className="select-input"
            value={trend}
            onChange={(e) => setTrend(e.target.value as ModelMode)}
          >
            <option value="add">add</option>
            <option value="mul">mul</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="seasonal-select" className="control-label">
            Seasonal
          </label>
          <select
            id="seasonal-select"
            className="select-input"
            value={seasonal}
            onChange={(e) => setSeasonal(e.target.value as ModelMode)}
          >
            <option value="add">add</option>
            <option value="mul">mul</option>
          </select>
        </div>

        <hr className="sidebar-divider" />

        <div className="sidebar-section-title">Evaluasi dan proyeksi</div>

        <div className="control-group">
          <div className="control-label">
            <span>Bulan untuk data uji</span>
            <span className="control-value">{testSize}</span>
          </div>
          <input
            type="range"
            className="slider"
            min={6}
            max={24}
            step={1}
            value={testSize}
            onChange={(e) => setTestSize(Number(e.target.value))}
          />
          <div className="slider-bounds">
            <span>6</span>
            <span>24</span>
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Forecast ke depan (bulan)</span>
            <span className="control-value">{horizon}</span>
          </div>
          <input
            type="range"
            className="slider"
            min={3}
            max={24}
            step={1}
            value={horizon}
            onChange={(e) => setHorizon(Number(e.target.value))}
          />
          <div className="slider-bounds">
            <span>3</span>
            <span>24</span>
          </div>
        </div>

        <div
          className="toggle-row"
          role="switch"
          aria-checked={showBand}
          tabIndex={0}
          onClick={() => setShowBand((v) => !v)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              setShowBand((v) => !v);
            }
          }}
        >
          <span className={`toggle-track ${showBand ? 'on' : ''}`}>
            <span className="toggle-knob" />
          </span>
          <span>Tampilkan interval perkiraan</span>
        </div>
      </aside>

      <main className={`main-content ${sidebarOpen ? '' : 'sidebar-closed'}`}>
        <div className="container">
          <header className="app-header">
            <div className="app-path">
              aapl <span className="slash">/</span> holt-winters
            </div>
            <h1>AAPL Stock Forecasting</h1>
            <p>
              Peramalan harga penutupan bulanan saham Apple menggunakan Holt-Winters (triple
              exponential smoothing).
            </p>
            <div className="meta-line">
              <span>statsmodels</span> &middot; Holt-Winters &middot; MAPE &middot; Regresi
              linear
            </div>
          </header>

          {loadError && <div className="error-banner">{loadError}</div>}

          {series && analysis && !analysis.ok && (
            <div className="error-banner">{analysis.error}</div>
          )}

          {series && analysis && analysis.ok && (
            <>
              <div className="kpi-grid kpi-grid-4">
                <KpiCard
                  label="Harga terakhir"
                  value={formatCurrency(analysis.last)}
                  sub={formatMonthYear(analysis.lastDate)}
                />
                <KpiCard
                  label="MAPE (data uji)"
                  value={`${analysis.metrics.mape.toFixed(2)}%`}
                  sub={analysis.quality}
                  cls={analysis.qcls}
                />
                <KpiCard
                  label={`Prediksi +${horizon} bulan`}
                  value={formatCurrency(analysis.endForecast)}
                  sub={`${analysis.changePct >= 0 ? '+' : ''}${analysis.changePct.toFixed(
                    1
                  )}% dari sekarang`}
                  cls={analysis.changePct >= 0 ? 'up' : 'down'}
                />
                <KpiCard
                  label="Periode data"
                  value={`${series.length} bulan`}
                  sub={`${formatMonthYear(analysis.firstDate)} - ${formatMonthYear(
                    analysis.lastDate
                  )}`}
                />
              </div>

              <div className="tabs-bar" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'forecast'}
                  className={`tab-btn ${activeTab === 'forecast' ? 'active' : ''}`}
                  onClick={() => setActiveTab('forecast')}
                >
                  <NavIcon name="show_chart" />
                  Forecast
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'eval'}
                  className={`tab-btn ${activeTab === 'eval' ? 'active' : ''}`}
                  onClick={() => setActiveTab('eval')}
                >
                  <NavIcon name="target" />
                  Evaluasi
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'regression'}
                  className={`tab-btn ${activeTab === 'regression' ? 'active' : ''}`}
                  onClick={() => setActiveTab('regression')}
                >
                  <NavIcon name="trending_up" />
                  Regresi
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'data'}
                  className={`tab-btn ${activeTab === 'data' ? 'active' : ''}`}
                  onClick={() => setActiveTab('data')}
                >
                  <NavIcon name="table_chart" />
                  Data
                </button>
              </div>

              {activeTab === 'forecast' && (
                <section>
                  <p className="chart-caption">
                    Harga penutupan historis dan proyeksi ke depan dengan model penuh.
                  </p>
                  <ForecastChart data={analysis.forecastChartData} showBand={showBand} />
                  <button
                    type="button"
                    className="download-btn"
                    onClick={handleDownloadCsv}
                  >
                    <NavIcon name="download" />
                    Unduh hasil forecast (CSV)
                  </button>
                </section>
              )}

              {activeTab === 'eval' && (
                <section>
                  <p className="chart-caption">
                    Pengujian akurasi pada {testSize} bulan terakhir yang dipisahkan dari data
                    latih.
                  </p>
                  <div className="kpi-grid kpi-grid-3">
                    <KpiCard label="MAPE" value={`${analysis.metrics.mape.toFixed(2)}%`} />
                    <KpiCard label="RMSE" value={formatCurrency(analysis.metrics.rmse)} />
                    <KpiCard label="MAE" value={formatCurrency(analysis.metrics.mae)} />
                  </div>
                  <EvaluationChart data={analysis.evalChartData} />
                  <div className="table-container">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th className="num">Aktual</th>
                          <th className="num">Prediksi</th>
                          <th className="num">Error (%)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analysis.errorTableRows.map((row) => (
                          <tr key={row.date}>
                            <td>{row.date}</td>
                            <td className="num">{formatCurrency(row.actual)}</td>
                            <td className="num">{formatCurrency(row.pred)}</td>
                            <td className="num">{row.errPct.toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {activeTab === 'regression' && (
                <section>
                  <div className="formula-box">
                    <p className="formula-note">
                      Regresi linear harga terhadap waktu (indeks bulan, t = 0 di bulan
                      pertama).
                    </p>
                  </div>
                  <div className="latex-box">
                    Y&#770; = {analysis.ols.intercept.toFixed(2)} +{' '}
                    {analysis.ols.slope.toFixed(3)}&thinsp;<em>t</em>
                  </div>
                  <div className="kpi-grid kpi-grid-2">
                    <KpiCard label="R-squared" value={analysis.ols.rSquared.toFixed(3)} />
                    <KpiCard
                      label="Kenaikan rata-rata"
                      value={`${formatCurrency(analysis.ols.slope)}/bulan`}
                    />
                  </div>
                  <RegressionChart data={analysis.regressionChartData} />
                </section>
              )}

              {activeTab === 'data' && (
                <section>
                  <p className="chart-caption">
                    Deret harga penutupan bulanan setelah penyesuaian frekuensi awal bulan dan
                    interpolasi.
                  </p>
                  <div className="table-container data-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th className="num">Close</th>
                        </tr>
                      </thead>
                      <tbody>
                        {series.map((row) => (
                          <tr key={row.date}>
                            <td>{row.date}</td>
                            <td className="num">{formatCurrency(row.close)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          )}

          <section className="about-section">
            <h2 className="about-title">Tentang project</h2>
            <div className="about-grid">
              <div className="about-card">
                <h3>Tujuan</h3>
                <p>
                  Menyediakan antarmuka sederhana untuk mempelajari dan menguji peramalan
                  harga penutupan bulanan saham Apple dengan parameter yang bisa diatur
                  langsung.
                </p>
              </div>
              <div className="about-card">
                <h3>Data</h3>
                <p>
                  Menggunakan harga penutupan bulanan AAPL dari file{' '}
                  <code>aapl_monthly.csv</code> atau file CSV lain yang diunggah dengan kolom
                  Date dan Close.
                </p>
              </div>
              <div className="about-card">
                <h3>Metode</h3>
                <p>
                  Holt-Winters (triple exponential smoothing) dengan periode musiman 12 bulan
                  untuk proyeksi, evaluasi MAPE/RMSE/MAE pada data uji, dan regresi linear OLS
                  untuk tren jangka panjang.
                </p>
              </div>
              <div className="about-card">
                <h3>Keterbatasan</h3>
                <p>
                  Model statistik ini hanya mengandalkan pola historis harga dan tidak
                  memperhitungkan berita, laporan keuangan, atau kondisi makroekonomi.
                  Hasilnya bukan saran investasi.
                </p>
              </div>
            </div>
          </section>

          <footer className="app-footer">
            <div>Dibuat dengan Python, pandas, statsmodels, Plotly, dan Streamlit.</div>
            <div className="footer-links">
              <a
                href="https://github.com/username/aapl-stock-forecasting"
                target="_blank"
                rel="noopener noreferrer"
              >
                GitHub
              </a>
              <a
                href="https://linkedin.com/in/username"
                target="_blank"
                rel="noopener noreferrer"
              >
                LinkedIn
              </a>
            </div>
          </footer>
        </div>
      </main>
    </div>
  );
}
