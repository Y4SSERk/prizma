import type { AnchorHTMLAttributes, ReactNode } from "react";
import type { ApiError } from "./api";
import { go } from "./hooks";
import { ADVANCE_FROM, INTELLIGENCES, percent, rayWidth } from "./learning";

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
/** What a page says while the lesson model writes, and why when it has to wait. */
/** Above a page the smaller local model wrote while the free AI limit was used up. */
export function DraftNote() {
  return (
    <p className="note">
      Short version, written on this computer while the free AI limit is used up. A fuller one
      replaces it the next time you open this page after the limit is back.
    </p>
  );
}

export function Writing({ until, children }: { until?: string | null; children: ReactNode }) {
  if (!until) return <Waiting>{children}</Waiting>;
  const time = new Date(until).toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
  });
  return (
    <Waiting>
      The free AI limit is used up for now. Writing continues at about {time}, and this page
      updates by itself.
    </Waiting>
  );
}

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

/** One beam in, nine rays out: the thicker the ray, the stronger the intelligence. */
export function Spectrum({
  scores,
  play = false,
  gardner = false,
}: {
  scores?: number[];
  play?: boolean;
  gardner?: boolean;
}) {
  const described = INTELLIGENCES.map((i, n) =>
    scores ? `${i.gardner} ${percent(scores[n] ?? 0)}` : i.gardner,
  ).join(", ");
  return (
    <svg
      className={play ? "spectrum play" : "spectrum"}
      viewBox="0 0 600 400"
      role="img"
      aria-label={`${scores ? "Profile" : "The nine intelligences"}: ${described}`}
    >
      <defs>
        <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#ffffff" />
          <stop offset="1" stopColor="#e3ded2" />
        </linearGradient>
      </defs>
      <line className="source" x1="4" y1="210" x2="112" y2="210" pathLength={1} />
      <g className="rays">
        {INTELLIGENCES.map((item, n) => {
          const from = 205 + (n - 4) * 5;
          const edge = 159 + ((from - 88) * 90) / 230; // on the slanted side of the glass
          const to = 24 + n * 44;
          return (
            <g key={item.id} style={{ "--n": n } as never}>
              <path
                d={`M${edge} ${from}C270 ${from} 280 ${to} 345 ${to}`}
                pathLength={1}
                stroke={item.color}
                strokeWidth={scores ? rayWidth(scores[n] ?? 0) : 3}
              />
              <text x="362" y={to + 6}>
                {gardner ? item.gardner : item.name}
                {scores && ` ${percent(scores[n] ?? 0)}`}
              </text>
            </g>
          );
        })}
      </g>
      <path className="glass" d="M158 88 248 318H68Z" />
    </svg>
  );
}
