import type { CurvePoint } from "./types";
import { money } from "./format";

type Hover = { i: number; x: number; y: number };

function pathFrom(points: { x: number; y: number }[]): string {
  return points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
}

export function EquityChart({ curve }: { curve: CurvePoint[] }) {
  const width = 760;
  const logH = 250;
  const linH = 132;
  const pad = { l: 58, r: 16, t: 16, b: 22 };
  const innerW = width - pad.l - pad.r;
  if (curve.length < 2) return <div className="empty">Waiting for the first day.</div>;

  const research = curve.map((p) => p.research);
  const funded = curve.map((p) => p.funded);
  const stretch = curve.map((p) => p.stretch);
  const logMin = Math.min(...research, ...funded) * 0.985;
  const logMax = Math.max(...stretch, ...research) * 1.02;
  const linMin = Math.min(...research);
  const linMax = Math.max(...research);
  const linPad = Math.max((linMax - linMin) * 0.25, linMin * 0.0015);

  const xOf = (i: number) => pad.l + (i / (curve.length - 1)) * innerW;
  const yLog = (v: number) => {
    const lo = Math.log(Math.max(logMin, 1));
    const hi = Math.log(Math.max(logMax, logMin * 1.01));
    const t = (Math.log(Math.max(v, 1)) - lo) / (hi - lo || 1);
    return pad.t + (1 - t) * (logH - pad.t - pad.b);
  };
  const yLin = (v: number) => {
    const lo = linMin - linPad;
    const hi = linMax + linPad;
    const t = (v - lo) / (hi - lo || 1);
    return 12 + (1 - t) * (linH - 28);
  };

  const holdStart = curve.findIndex((p) => p.holdout);
  const logLine = (values: number[]) => pathFrom(values.map((v, i) => ({ x: xOf(i), y: yLog(v) })));
  const linLine = pathFrom(research.map((v, i) => ({ x: xOf(i), y: yLin(v) })));
  const ticks = 4;
  const logTicks = Array.from({ length: ticks }, (_, i) => {
    const t = i / (ticks - 1);
    const v = Math.exp(Math.log(logMin) + t * (Math.log(logMax) - Math.log(logMin)));
    return v;
  });

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${logH}`} role="img" aria-label="Walk-forward equity against the stretch path, log scale">
        {logTicks.map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={width - pad.r} y1={yLog(v)} y2={yLog(v)} className="grid" />
            <text x={pad.l - 8} y={yLog(v) + 3} className="axis" textAnchor="end">
              {v >= 1000 ? `${Math.round(v / 1000)}k` : Math.round(v).toString()}
            </text>
          </g>
        ))}
        {holdStart > 0 && (
          <rect x={xOf(holdStart)} y={pad.t} width={Math.max(0, width - pad.r - xOf(holdStart))} height={logH - pad.t - pad.b} className="holdout" />
        )}
        <path d={logLine(stretch)} className="line stretch" />
        <path d={logLine(funded)} className="line funded" />
        <path d={logLine(research)} className="line research" />
        <text x={width - pad.r} y={yLog(stretch[stretch.length - 1]) - 6} className="tag gold" textAnchor="end">
          stretch
        </text>
      </svg>
      <div className="chart-caption">Log scale. A constant 2% per trading day is the straight gold stretch. The shaded band is the untouched holdout.</div>
      <svg viewBox={`0 0 ${width} ${linH}`} role="img" aria-label="Research book equity on a linear scale">
        <text x={pad.l} y={14} className="axis">
          Research book, linear — so a few hundred dollars of path is visible
        </text>
        <path d={linLine} className="line research" />
        <text x={pad.l} y={linH - 6} className="axis">
          {money(linMin)} – {money(linMax)}
        </text>
      </svg>
    </div>
  );
}

export function Spark({ values }: { values: number[] }) {
  if (!values.length) return null;
  const w = 72;
  const h = 22;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const d = values
    .map((v, i) => {
      const x = (i / Math.max(values.length - 1, 1)) * w;
      const y = h - ((v - min) / (max - min || 1)) * (h - 2) - 1;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg className="spark" viewBox={`0 0 ${w} ${h}`} width={w} height={h} aria-hidden>
      <path d={d} />
    </svg>
  );
}

export function Histogram({ returns, mark }: { returns: number[]; mark: number }) {
  if (!returns.length) return null;
  const bins = 24;
  const lo = Math.min(...returns, -0.01);
  const hi = Math.max(...returns, mark, 0.01);
  const width = (hi - lo) / bins || 1;
  const counts = Array(bins).fill(0);
  for (const value of returns) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((value - lo) / width)));
    counts[idx] += 1;
  }
  const peak = Math.max(...counts, 1);
  const w = 280;
  const h = 72;
  const markX = ((mark - lo) / (hi - lo)) * w;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="hist" role="img" aria-label="Distribution of 24-hour research returns">
      {counts.map((count, i) => {
        const bh = (count / peak) * (h - 16);
        const x = (i / bins) * w;
        return <rect key={i} x={x + 1} y={h - 14 - bh} width={w / bins - 2} height={bh} className={lo + (i + 0.5) * width >= mark ? "hit" : ""} />;
      })}
      <line x1={markX} x2={markX} y1={0} y2={h - 12} className="mark" />
      <text x={Math.min(w - 36, markX + 4)} y={12} className="axis">
        2%
      </text>
    </svg>
  );
}

void (0 as unknown as Hover);
