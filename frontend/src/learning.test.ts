import { describe, expect, it } from "vitest";
import { bandHeights, diagramCode, INTELLIGENCES, intelligence, isLevel, pages, tableRows } from "./learning";

describe("bandHeights", () => {
  it("fills the picture and keeps weak bands readable", () => {
    const heights = bandHeights([1, 0, 0.5, 0, 0, 0, 0, 0, 0], 432, 30);
    expect(heights.reduce((a, b) => a + b)).toBeCloseTo(432);
    expect(Math.min(...heights)).toBe(30);
    expect(heights[0]).toBeGreaterThan(heights[2]!);
  });
  it("is flat when every score is zero", () => {
    expect(new Set(bandHeights(Array(9).fill(0), 432, 30)).size).toBe(1);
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
    expect(tableRows(["Term | Meaning", "ATP"])).toEqual([["Term", "Meaning"], ["ATP", ""]]);
    expect(tableRows([])).toEqual([]);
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
