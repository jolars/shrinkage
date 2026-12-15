import * as Plot from "@observablehq/plot";
import curves from "../../../packages/python/docs/figures/lasso-curves.json";

const colors = {
  shrinkage: "var(--lasso-shrinkage)",
  "scikit-learn": "var(--lasso-scikit-learn)",
  skglm: "var(--lasso-skglm)",
  celer: "var(--lasso-celer)",
};
const symbols = ["circle", "square", "triangle", "diamond"];
const gap = ({ relative_gap }) => Math.max(relative_gap, Number.EPSILON);
const gaps = Object.values(curves).flatMap(({ target, series }) => [
  target,
  ...series.flatMap(({ points }) => points.map(gap)),
]);
const firstDecade = Math.floor(Math.log10(Math.min(...gaps)));
const lastDecade = Math.max(
  firstDecade + 1,
  Math.ceil(Math.log10(Math.max(...gaps))),
);
const gapDomain = [10 ** firstDecade, 10 ** lastDecade];
const gapTicks = Array.from(
  { length: lastDecade - firstDecade + 1 },
  (_, index) => firstDecade + index,
)
  .filter((exponent) => exponent % 2 === 0)
  .map((exponent) => 10 ** exponent);
const formatTime = (time) => `${Number(time.toPrecision(4))} ms`;

export function mount(root, { props }) {
  const { title, target, series } = curves[props.dataset];
  const methods = series.map(({ method }) => method);
  const labels = new Map(
    series.map(({ method, version }) => [
      method,
      version ? `${method} ${version}` : method,
    ]),
  );
  const points = series.flatMap(({ method, points }) =>
    points.map((point) => ({ method, ...point })),
  );
  const maxTime = Math.max(
    0,
    ...points.map(({ time_upper_ms }) => time_upper_ms),
  );
  const figure = document.createElement("figure");
  figure.className = "lasso-convergence";
  const censored = series.filter(({ censored }) => censored > 0);
  const caption = document.createElement("figcaption");
  caption.textContent = censored
    .map(
      ({ method, censored, repetitions }) =>
        `${method} reached the time limit in ${censored} of ${repetitions} repetitions.`,
    )
    .join(" ");
  root.append(figure);

  let plottedWidth;
  const draw = (width) => {
    width = Math.floor(width);
    if (width <= 0 || width === plottedWidth) return;
    plottedWidth = width;
    const plot = Plot.plot({
      ariaLabel: `Lasso convergence on ${title}`,
      ariaDescription:
        "Median Python fit time against relative duality gap on a logarithmic scale. The horizontal bars show the interquartile range of fit times.",
      width,
      height: Math.max(256, Math.min(350, Math.round(width * 0.47))),
      marginLeft: 61,
      marginRight: 20,
      marginTop: 16,
      marginBottom: 45,
      style: {
        background: "transparent",
        color: "var(--ink)",
        fontFamily: "inherit",
        fontSize: "12px",
      },
      x: {
        label: "Python fit time (ms)",
        labelAnchor: "center",
        labelArrow: false,
        domain: [0, maxTime * 1.04 || 1],
        ticks: width < 500 ? 4 : 7,
        grid: true,
      },
      y: {
        label: "Relative duality gap",
        labelAnchor: "center",
        labelArrow: false,
        type: "log",
        domain: gapDomain,
        ticks: gapTicks,
        tickFormat: (value) => value.toExponential(),
        grid: true,
      },
      color: {
        domain: methods,
        range: methods.map((method) => colors[method]),
      },
      symbol: { domain: methods, range: symbols },
      marks: [
        Plot.ruleY([target], {
          stroke: "var(--muted)",
          strokeDasharray: "4,4",
        }),
        Plot.ruleY(points, {
          x1: "time_lower_ms",
          x2: "time_upper_ms",
          y: gap,
          stroke: "method",
          strokeOpacity: 0.55,
          strokeWidth: 2,
        }),
        Plot.line(points, {
          x: "time_ms",
          y: gap,
          z: "method",
          stroke: "method",
          strokeWidth: 1.6,
        }),
        Plot.dot(points, {
          x: "time_ms",
          y: gap,
          fill: "method",
          symbol: "method",
          r: 3.6,
        }),
        Plot.tip(
          points,
          Plot.pointer({
            x: "time_ms",
            y: gap,
            title: (point) =>
              `${labels.get(point.method)}\nFit time: ${formatTime(point.time_ms)}\nMiddle half: ${formatTime(point.time_lower_ms)}–${formatTime(point.time_upper_ms)}\nRelative gap: ${point.relative_gap.toExponential(2)}\nIteration limit: ${point.iteration_limit}`,
            fill: "var(--surface)",
            stroke: "var(--border)",
            pathFilter: "none",
          }),
        ),
      ],
    });
    const legend = plot.legend("symbol", {
      fill: "color",
      tickFormat: (method) => labels.get(method),
    });
    figure.replaceChildren(legend, plot);
    if (censored.length) figure.append(caption);
  };

  draw(root.parentElement.clientWidth);
  const observer = new ResizeObserver(([entry]) =>
    draw(entry.contentRect.width),
  );
  observer.observe(root);
  return () => observer.disconnect();
}
