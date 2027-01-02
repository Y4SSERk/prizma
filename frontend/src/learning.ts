import type { Level, NextStep, OpenAnswer, Progress } from "./types";

export interface Intelligence {
  id: string;
  name: string; // what the learner reads
  gardner: string;
  color: string;
}

// In the order core-service and content-service use; the colours follow the spectrum.
export const INTELLIGENCES: Intelligence[] = [
  { id: "linguistic", name: "Words", gardner: "Linguistic", color: "#d4573b" },
  { id: "logical_mathematical", name: "Logic", gardner: "Logical-mathematical", color: "#e08a3c" },
  { id: "spatial", name: "Pictures", gardner: "Spatial", color: "#c9a33e" },
  { id: "bodily_kinesthetic", name: "Movement", gardner: "Bodily-kinesthetic", color: "#7fa052" },
  { id: "musical", name: "Rhythm", gardner: "Musical", color: "#3e9484" },
  { id: "interpersonal", name: "People", gardner: "Interpersonal", color: "#4a7faf" },
  { id: "intrapersonal", name: "Reflection", gardner: "Intrapersonal", color: "#5d5fae" },
  { id: "naturalistic", name: "Nature", gardner: "Naturalistic", color: "#8d62a8" },
  { id: "existential", name: "Big questions", gardner: "Existential", color: "#b05a82" },
];

export const intelligence = (id: string): Intelligence =>
  INTELLIGENCES.find((i) => i.id === id) ?? { id, name: id, gardner: id, color: "#1e1d1b" };

export const LEVELS: { id: Level; name: string; hint: string }[] = [
  { id: "data", name: "Data", hint: "The facts" },
  { id: "information", name: "Information", hint: "How they connect" },
  { id: "knowledge", name: "Knowledge", hint: "Putting them to use" },
  { id: "wisdom", name: "Wisdom", hint: "Judging with them" },
];
export const levelName = (id: Level) => LEVELS.find((l) => l.id === id)!.name;
export const isLevel = (id: string | undefined): id is Level => LEVELS.some((l) => l.id === id);

export const ADVANCE_FROM = 0.85;

/** The levels to pass before this one: empty when the learner is ready, or not known yet.
 * Data and Information are open from the start, as in core's `level_unlocked`. */
export function missingBefore(level: Level, progress: Progress | undefined): Level[] {
  const at = LEVELS.findIndex((l) => l.id === level);
  if (!progress || at < 2) return [];
  const mastered = new Set(progress.levels.filter((l) => l.mastered).map((l) => l.level));
  return LEVELS.slice(0, at)
    .map((l) => l.id)
    .filter((id) => !mastered.has(id));
}

/** "Data", "Data and Information", "Data, Information and Knowledge" */
export function levelList(ids: Level[]): string {
  const names = ids.map(levelName);
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

export const OPEN_TEXT: Record<OpenAnswer["grade"], string> = {
  right: "This says it.",
  partial: "Part of it is there.",
  wrong: "This does not match the answer yet.",
};

export const STEP_TEXT: Record<NextStep, string> = {
  remediate: "Read again",
  review: "Practise",
  advance: "Mastered",
};

/** "Friday 3 April, 14:30" in the reader's own time zone. */
export const moment = (iso: string) =>
  new Date(iso).toLocaleString(undefined, {
    weekday: "long",
    day: "numeric",
    month: "long",
    hour: "2-digit",
    minute: "2-digit",
  });

/** The value of a datetime-local field: local time without a zone. */
export function localInput(date: Date): string {
  const shifted = new Date(date.getTime() - date.getTimezoneOffset() * 60_000);
  return shifted.toISOString().slice(0, 16);
}

/** "2 days", "3 hours", "12 minutes": the largest unit that fits, rounded down. */
export function timeLeft(iso: string, now = Date.now()): string {
  const minutes = Math.floor((Date.parse(iso) - now) / 60_000);
  if (minutes < 1) return "less than a minute";
  const [n, unit] =
    minutes >= 2880
      ? [Math.floor(minutes / 1440), "day"]
      : minutes >= 120
        ? [Math.floor(minutes / 60), "hour"]
        : [minutes, "minute"];
  return `${n} ${unit}${n === 1 ? "" : "s"}`;
}

/** The three strongest ways of learning in a profile, as the lessons use them. */
export function topThree(scores: number[]): Intelligence[] {
  return INTELLIGENCES.map((item, n) => ({ item, score: scores[n] ?? 0 }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .map(({ item }) => item);
}

export const percent = (value: number) => `${Math.round(value * 100)}%`;

/** Thickness of a ray: a strong score clearly stands out, a weak one is still visible. */
export const rayWidth = (score: number) => 2 + 12 * score * score;

/** "a | b" rows from the generator; short rows are padded to the header's width. */
export function tableRows(items: string[]): string[][] {
  const rows = items.map((row) => row.split("|").map((cell) => cell.trim()));
  const width = Math.max(...rows.map((r) => r.length), 1);
  return rows.map((r) => [...r, ...Array<string>(width - r.length).fill("")]);
}

export function pages(start: number, end: number): string {
  return start === end ? `Page ${start}` : `Pages ${start} to ${end}`;
}

/**
 * Models write mind maps with habits Mermaid refuses: bare quoted labels, flowchart subgraphs, and
 * topics as far left as the root (a mind map has one root). Repair those, leave the rest alone.
 */
export function diagramCode(code: string): string {
  if (!code.trimStart().startsWith("mindmap")) return code;
  let n = 0;
  const lines = code
    .split("\n")
    .filter((line) => line.trim() && line.trim() !== "end")
    .map((line) =>
      line
        .replace(/^(\s*)subgraph\s+(?:\w+\s*\[)?"?([^"\]\n]*)"?\]?\s*$/, '$1"$2"')
        .replace(/^(\s+)"([^"]*)"\s*$/, (_, indent: string, label: string) => {
          return `${indent}n${n++}["${label}"]`;
        }),
    );
  const [head = "", root = "", ...topics] = lines;
  const depth = (line: string) => line.length - line.trimStart().length;
  const missing = depth(root) + 1 - Math.min(...topics.map(depth));
  const shift = topics.length && missing > 0 ? " ".repeat(missing) : "";
  return [head, root, ...topics.map((line) => shift + line)].join("\n");
}

const ASIDE =
  /^(note|tip|hint|remember|example|question|answer|task|step|part|summary|warning)s?( \d+)?$/i;

/** "Sara", "Student 2" or "Dr. Lee", not "Note" or the start of a sentence with a colon in it. */
const isSpeaker = (who: string) =>
  /^\p{Lu}[\p{L}\p{M}\d.'’-]*( [\p{Lu}\d][\p{L}\p{M}\d.'’-]*){0,2}$/u.test(who) && !ASIDE.test(who);

/** Speakers alternate sides. A line without "Name:" has no speaker and stays on the first side. */
export function dialogueTurns(items: string[]): { who: string; text: string; second: boolean }[] {
  const speakers: string[] = [];
  return items.map((line) => {
    const at = line.search(/:(?!\d)/); // not the colon of 2:30 or 3:1
    const who = line.slice(0, Math.max(at, 0)).trim();
    if (!isSpeaker(who)) return { who: "", text: line.replace(/^\s*:/, "").trim(), second: false };
    if (!speakers.includes(who)) speakers.push(who);
    return { who, text: line.slice(at + 1).trim(), second: speakers.indexOf(who) % 2 === 1 };
  });
}

const RTL = /[\u0590-\u08ff\ufb1d-\ufefc]/g;

/** The side a text starts on. By most of its letters: an Arabic lesson may open with an English
 * term, and the browser's own "auto" only looks at the first letter. */
export function direction(text: string): "rtl" | "ltr" {
  const right = text.match(RTL)?.length ?? 0;
  return right > (text.match(/\p{L}/gu)?.length ?? 0) / 2 ? "rtl" : "ltr";
}
