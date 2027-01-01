import { describe, expect, it } from "vitest";
import {
  diagramCode,
  dialogueTurns,
  levelList,
  LEVELS,
  missingBefore,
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
  it("repairs mind maps written with subgraphs or several roots", () => {
    const groups = 'mindmap\n  root((Lesson))\n    subgraph Tools\n      A["Video"]\n    end';
    expect(diagramCode(groups)).toBe(
      'mindmap\n  root((Lesson))\n    n0["Tools"]\n      A["Video"]',
    );
    const roots = 'mindmap\n  root("Setup")\n  sub("Plants")\n    leaf("Ivy")';
    expect(diagramCode(roots)).toBe(
      'mindmap\n  root("Setup")\n   sub("Plants")\n     leaf("Ivy")',
    );
    const named = 'mindmap\n  root((A))\n    subgraph one["Big idea"]\n    end';
    expect(diagramCode(named)).toContain('n0["Big idea"]');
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
  it("does not take a note or a sentence with a colon for a speaker", () => {
    const lines = ["Dr. Lee: Hi.", "Note: a tip.", "They need two things: sun and water.", "Bo: Yes."];
    expect(dialogueTurns(lines)).toEqual([
      { who: "Dr. Lee", text: "Hi.", second: false },
      { who: "", text: "Note: a tip.", second: false },
      { who: "", text: "They need two things: sun and water.", second: false },
      { who: "Bo", text: "Yes.", second: true },
    ]);
  });
  it("does not take a numbered label for a speaker, but takes a numbered student", () => {
    const turns = dialogueTurns(["Question 1: Why?", "Student 2: The sun.", "Step 3: Look."]);
    expect(turns.map((t) => t.who)).toEqual(["", "Student 2", ""]);
    expect(turns[0]!.text).toBe("Question 1: Why?");
  });
  it("does not take a time or a ratio for a speaker", () => {
    const lines = ["At 2:30, the water boiled.", "Mix 3:1 with water.", "Ana: At 2:30?", "Bo: Yes."];
    expect(dialogueTurns(lines)).toEqual([
      { who: "", text: "At 2:30, the water boiled.", second: false },
      { who: "", text: "Mix 3:1 with water.", second: false },
      { who: "Ana", text: "At 2:30?", second: false },
      { who: "Bo", text: "Yes.", second: true },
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

describe("levels read ahead of time", () => {
  const passed = (...done: string[]) => ({
    course_id: "c",
    answered: 0,
    correct: 0,
    levels: LEVELS.map(({ id }) => ({
      level: id,
      unlocked: false,
      mastered: done.includes(id),
      mastery: null,
      next_step: null,
      concepts: [],
    })),
  });
  it("names every earlier level that is not passed", () => {
    expect(missingBefore("knowledge", passed())).toEqual(["data", "information"]);
    expect(missingBefore("knowledge", passed("information"))).toEqual(["data"]);
    expect(missingBefore("knowledge", passed("data", "information"))).toEqual([]);
    expect(missingBefore("wisdom", passed("data", "information"))).toEqual(["knowledge"]);
    expect(missingBefore("information", passed())).toEqual([]);
    expect(missingBefore("wisdom", undefined)).toEqual([]); // still loading: no false alarm
  });
  it("lists them in words", () => {
    expect(levelList(["data"])).toBe("Data");
    expect(levelList(["data", "information", "knowledge"])).toBe("Data, Information and Knowledge");
  });
});
