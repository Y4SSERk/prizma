import { useEffect, useId, useState } from "react";
import { diagramCode, tableRows } from "./learning";
import type { Block } from "./types";

// Everything here is text from a model that read an untrusted PDF: it is only ever rendered as
// text. Diagrams go through Mermaid's strict mode, which escapes labels and drops links.

// Mermaid gives each branch of a mind map a loud hue of its own: keep them all quiet.
const MIND_MAP = Object.fromEntries(
  Array.from({ length: 12 }, (_, i) => [
    [`cScale${i}`, "#e3e9f8"],
    [`cScaleLabel${i}`, "#20235a"],
    [`cScaleInv${i}`, "#7f8bc4"],
  ]).flat(),
);

function Diagram({ code }: { code: string }) {
  const id = `d${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const [svg, setSvg] = useState<string>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    setSvg(undefined);
    setFailed(false);
    void (async () => {
      try {
        const { default: mermaid } = await import("mermaid");
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          suppressErrorRendering: true,
          theme: "base",
          themeVariables: {
            fontFamily: "Atkinson Hyperlegible Next Variable, sans-serif",
            fontSize: "16px",
            primaryColor: "#e3e9f8",
            primaryTextColor: "#20235a",
            primaryBorderColor: "#7f8bc4",
            lineColor: "#5b64a0",
            ...MIND_MAP,
          },
        });
        const drawn = await mermaid.render(id, diagramCode(code));
        if (live) setSvg(drawn.svg);
      } catch {
        if (live) setFailed(true);
      }
    })();
    return () => {
      live = false;
    };
  }, [code, id]);
  if (failed) {
    // The labels still carry the content when the drawing does not parse.
    const labels = [...code.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
    return (
      <ul>
        {[...new Set(labels)].map((label) => (
          <li key={label}>{label}</li>
        ))}
      </ul>
    );
  }
  return svg ? (
    <div className="diagram" dangerouslySetInnerHTML={{ __html: svg }} />
  ) : (
    <div className="diagram empty" />
  );
}

function Table({ items }: { items: string[] }) {
  const [head = [], ...rows] = tableRows(items);
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {head.map((cell, i) => (
              <th key={i} scope="col">
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r}>
              {row.map((cell, i) => (
                <td key={i}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Dialogue({ items }: { items: string[] }) {
  const speakers = [...new Set(items.map((line) => line.split(":")[0]))];
  return (
    <dl className="dialogue">
      {items.map((line, i) => {
        const at = line.indexOf(":");
        const who = at > 0 ? line.slice(0, at) : "";
        return (
          <div key={i} className={speakers.indexOf(who) % 2 ? "turn second" : "turn"}>
            <dt>{who}</dt>
            <dd>{line.slice(at + 1).trim()}</dd>
          </div>
        );
      })}
    </dl>
  );
}

function Body({ block }: { block: Block }) {
  const list = block.items.map((item, i) => <li key={i}>{item}</li>);
  switch (block.kind) {
    case "diagram":
      return <Diagram code={block.text} />;
    case "table":
      return <Table items={block.items} />;
    case "dialogue":
      return <Dialogue items={block.items} />;
    case "steps":
    case "activity":
      return <ol>{list}</ol>;
    case "question":
      return <div className="ask">{block.items.map((q, i) => <p key={i}>{q}</p>)}</div>;
    case "mnemonic":
      return <p className="verse">{block.text}</p>;
    default:
      return (
        <>
          {block.text && <p>{block.text}</p>}
          {list.length > 0 && <ul>{list}</ul>}
        </>
      );
  }
}

export const Blocks = ({ blocks }: { blocks: Block[] }) =>
  blocks.map((block, i) => (
    <section key={i} className={`block ${block.kind}`}>
      {block.heading && <h3>{block.heading}</h3>}
      <Body block={block} />
    </section>
  ));
