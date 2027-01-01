import type { AnchorHTMLAttributes, ReactNode } from "react";
import type { ApiError } from "./api";
import { go } from "./hooks";
import { ADVANCE_FROM, bandHeights, INTELLIGENCES, percent } from "./learning";

export function Link({ to, ...rest }: { to: string } & AnchorHTMLAttributes<HTMLAnchorElement>) {
  return (
    <a
      {...rest}
      href={to}
      onClick={(event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button) return;
        event.preventDefault();
        go(to);
      }}
    />
  );
}

export const Problem = ({ children }: { children: ReactNode }) => (
  <p className="problem" role="alert">
    {children}
  </p>
);

export function Failure({ error, retry }: { error: ApiError; retry: () => void }) {
  return (
    <div className="failure" role="alert">
      <p>{error.message}</p>
      <button type="button" className="quiet" onClick={retry}>
        Try again
      </button>
    </div>
  );
}

export const Waiting = ({ children }: { children: ReactNode }) => (
  <p className="waiting" role="status">
    <span className="beam" aria-hidden />
    {children}
  </p>
);

/** Mastery from 0 to 100%, with a mark where the next level opens. */
export function Mastery({ value, label }: { value: number; label: string }) {
  return (
    <div className="mastery">
      <div
        className="track"
        role="meter"
        aria-label={`Mastery of ${label}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value * 100)}
      >
        <div
          className={value >= ADVANCE_FROM ? "fill done" : value < 0.6 ? "fill low" : "fill"}
          style={{ width: percent(value) }}
        />
        <div className="mark" style={{ left: percent(ADVANCE_FROM) }} />
      </div>
      <span>{percent(value)}</span>
    </div>
  );
}

/** One ray in, nine bands out: the wider the band, the stronger the intelligence. */
export function Spectrum({
  scores,
  play = false,
  gardner = false,
}: {
  scores?: number[];
  play?: boolean;
  gardner?: boolean;
}) {
  const H = 432;
  const heights = bandHeights(scores ?? INTELLIGENCES.map(() => 0.5), H, 30);
  const described = INTELLIGENCES.map((i, n) =>
    scores ? `${i.gardner} ${percent(scores[n] ?? 0)}` : i.gardner,
  ).join(", ");
  let top = 0;
  const bands = INTELLIGENCES.map((item, n) => {
    const y = top;
    const height = heights[n] ?? 0;
    top += height;
    // Leaves the glass as a thin ray, opens up, then runs level so the name sits on its colour.
    const x = 170 + n * 3.6;
    const from = 178 + n * 8;
    const points = [
      [x, from],
      [385, y],
      [640, y],
      [640, y + height],
      [385, y + height],
      [x + 3.6, from + 8],
    ];
    return { item, points: points.join(" "), middle: y + height / 2 };
  });
  return (
    <svg
      className={play ? "spectrum play" : "spectrum"}
      viewBox="0 0 640 432"
      role="img"
      aria-label={`${scores ? "Profile" : "The nine intelligences"}: ${described}`}
    >
      <polygon className="ray" points="0,222 128,208 128,216 0,234" />
      <g className="bands">
        {bands.map(({ item, points }) => (
          <polygon key={item.id} fill={item.color} points={points} />
        ))}
        {bands.map(({ item, middle }) => (
          <text key={item.id} x="626" y={middle + 7} textAnchor="end">
            {gardner ? item.gardner : item.name}
          </text>
        ))}
      </g>
      <polygon className="prism" points="150,96 232,318 68,318" />
    </svg>
  );
}
