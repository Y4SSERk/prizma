import { describe, expect, it } from "vitest";
import {
  diagramCode,
  dialogueTurns,
  INTELLIGENCES,
  intelligence,
  isLevel,
  pages,
  rayWidth,
  tableRows,
} from "./learning";

describe("rayWidth", () => {
  it("makes strong scores stand out and keeps weak ones visible", () => {
    expect(rayWidth(0)).toBeGreaterThanOrEqual(2);
    expect(rayWidth(1)).toBeGreaterThan(2 * rayWidth(0.5));
  });
});

describe("generated content", () => {
  it("puts quoted mind map labels in a shape and leaves flowcharts alone", () => {
    expect(diagramCode('mindmap\n  root((Water))\n    "Rain (fast)"')).toBe(
      'mindmap\n  root((Water))\n    n0["Rain (fast)"]',
    );
    const flow = 'flowchart TD\n  A["Sun"] --> B["Sea"]';
    expect(diagramCode(flow)).toBe(flow);
  });
  it("pads short table rows to the header's width", () => {
    expect(tableRows(["Term | Meaning", "ATP"])).toEqual([
      ["Term", "Meaning"],
      ["ATP", ""],
    ]);
    expect(tableRows([])).toEqual([]);
  });
  it("keeps speakers on their side around a line without a speaker", () => {
    const lines = ["Sara: Hi.", "They look at the sea.", "Karim: Hello.", "Sara: So?"];
    expect(dialogueTurns(lines).map((t) => [t.who, t.second])).toEqual([
      ["Sara", false],
      ["", false],
      ["Karim", true],
      ["Sara", false],
    ]);
  });
  it("survives an unknown intelligence", () => {
    expect(intelligence("new_one").name).toBe("new_one");
  });
});

it("has nine intelligences, and only real levels pass as routes", () => {
  expect(INTELLIGENCES).toHaveLength(9);
  expect(isLevel("wisdom")).toBe(true);
  expect(isLevel("../admin")).toBe(false);
  expect(isLevel(undefined)).toBe(false);
});

it("names pages", () => {
  expect(pages(3, 3)).toBe("Page 3");
  expect(pages(3, 5)).toBe("Pages 3 to 5");
});
