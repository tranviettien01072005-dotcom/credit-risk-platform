declare module 'plotly.js-basic-dist-min' {
  const Plotly: Record<string, unknown>;
  export default Plotly;
}

declare module 'react-plotly.js/factory' {
  import type { ComponentType, CSSProperties } from 'react';

  export interface PlotParams {
    data: Array<Record<string, unknown>>;
    layout?: Record<string, unknown>;
    config?: Record<string, unknown>;
    style?: CSSProperties;
    className?: string;
    useResizeHandler?: boolean;
    onInitialized?: (...args: unknown[]) => void;
    onUpdate?: (...args: unknown[]) => void;
  }

  export default function createPlotlyComponent(plotly: unknown): ComponentType<PlotParams>;
}
