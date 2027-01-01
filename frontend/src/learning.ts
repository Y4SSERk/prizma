import type { Level, NextStep } from "./types";

export interface Intelligence {
  id: string;
  name: string; // what the learner reads
  gardner: string;
  color: string;
}

// In the order core-service and content-service use; the colours follow the spectrum.
export const INTELLIGENCES: Intelligence[] = [
  { id: "linguistic", name: "Words", gardner: "Linguistic", color: "#b92c46" },
  { id: "logical_mathematical", name: "Logic", gardner: "Logical-mathematical", color: "#b4500b" },
  { id: "spatial", name: "Pictures", gardner: "Spatial", color: "#8a6500" },
  { id: "bodily_kinesthetic", name: "Movement", gardner: "Bodily-kinesthetic", color: "#4a7612" },
  { id: "musical", name: "Rhythm", gardner: "Musical", color: "#0a7a50" },
  { id: "interpersonal", name: "People", gardner: "Interpersonal", color: "#09738a" },
  { id: "intrapersonal", name: "Reflection", gardner: "Intrapersonal", color: "#245dbd" },
  { id: "naturalistic", name: "Nature", gardner: "Naturalistic", color: "#6443c0" },
  { id: "existential", name: "Big questions", gardner: "Existential", color: "#97349c" },
];

export const intelligence = (id: string): Intelligence =>
  INTELLIGENCES.find((i) => i.id === id) ?? { id, name: id, gardner: id, color: "#20235a" };

export const LEVELS: { id: Level; name: string; hint: string }[] = [
  { id: "data", name: "Data", hint: "The facts" },
  { id: "information", name: "Information", hint: "How they connect" },
  { id: "knowledge", name: "Knowledge", hint: "Putting them to use" },
  { id: "wisdom", name: "Wisdom", hint: "Judging with them" },
];
export const levelName = (id: Level) => LEVELS.find((l) => l.id === id)!.name;
export const isLevel = (id: string | undefined): id is Level => LEVELS.some((l) => l.id === id);

export const ADVANCE_FROM = 0.85;

export const STEP_TEXT: Record<NextStep, string> = {
  remediate: "Read again",
  review: "Practise",
  advance: "Mastered",
};

export const percent = (value: number) => `${Math.round(value * 100)}%`;

/** Heights of the nine bands: a strong score is clearly wider, a weak one still readable. */
export function bandHeights(scores: number[], total: number, smallest: number): number[] {
  const weights = scores.map((s) => s * s);
  const sum = weights.reduce((a, b) => a + b, 0);
  const free = total - smallest * scores.length;
  return weights.map((w) => smallest + free * (sum ? w / sum : 1 / scores.length));
}

/** "a | b" rows from the generator; short rows are padded to the header's width. */
export function tableRows(items: string[]): string[][] {
  const rows = items.map((row) => row.split("|").map((cell) => cell.trim()));
  const width = Math.max(...rows.map((r) => r.length), 1);
  return rows.map((r) => [...r, ...Array<string>(width - r.length).fill("")]);
}

export function pages(start: number, end: number): string {
  return start === end ? `Page ${start}` : `Pages ${start} to ${end}`;
}

/** Mermaid draws the quotes of a quoted mind map label, unless the label is inside a shape. */
export function diagramCode(code: string): string {
  if (!code.trimStart().startsWith("mindmap")) return code;
  let n = 0;
  return code.replace(
    /^([ \t]+)"([^"\n]*)"[ \t]*$/gm,
    (_, indent: string, label: string) => `${indent}n${n++}["${label}"]`,
  );
}
