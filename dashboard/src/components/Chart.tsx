import createPlotlyComponent from 'react-plotly.js/factory';
import { lazy, Suspense } from 'react';

const Plot = lazy(async () => {
  const {default: plotly} = await import('plotly.js-basic-dist-min');
  return {default: createPlotlyComponent(plotly)};
});

export type PlotTrace = Record<string, unknown>;
export type PlotLayout = Record<string, unknown>;

interface ChartProps {
  data: PlotTrace[];
  layout?: PlotLayout;
  height?: number;
  ariaLabel: string;
  className?: string;
}

const BASE_LAYOUT: PlotLayout = {
  autosize: true,
  barcornerradius: 5,
  margin: { l: 56, r: 20, t: 16, b: 48 },
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: {
    family: 'Inter Variable, sans-serif',
    size: 12,
    color: '#334155',
  },
  colorway: ['#535bd6', '#0f766e', '#c2410c', '#6d28d9', '#b45309', '#475569'],
  hoverlabel: { bgcolor: '#0f2744', font: { color: '#ffffff', size: 12 } },
  legend: { orientation: 'h', y: -0.22, x: 0 },
};

const BASE_CONFIG: Record<string, unknown> = {
  responsive: true,
  displaylogo: false,
  displayModeBar: false,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
  toImageButtonOptions: { format: 'png', filename: 'crip-dashboard' },
};

export function Chart({ data, layout, height = 340, ariaLabel, className }: ChartProps) {
  const mergedLayout: PlotLayout = {
    ...BASE_LAYOUT,
    ...layout,
    height,
    margin: { ...(BASE_LAYOUT.margin as Record<string, number>), ...((layout?.margin as Record<string, number>) ?? {}) },
    font: { ...(BASE_LAYOUT.font as Record<string, unknown>), ...((layout?.font as Record<string, unknown>) ?? {}) },
  };
  return (
    <div className={className ? `chart ${className}` : 'chart'} role="img" aria-label={ariaLabel}>
      <Suspense fallback={<div role="status" style={{height}}>Đang tải biểu đồ…</div>}>
      <Plot
        data={data}
        layout={mergedLayout}
        config={BASE_CONFIG}
        style={{ width: '100%', height: `${height}px` }}
        useResizeHandler
      />
      </Suspense>
    </div>
  );
}
