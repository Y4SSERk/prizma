import { useState } from "react";
import { api } from "../api";
import { Blocks } from "../blocks";
import { useLoad } from "../hooks";
import { direction, intelligence, levelName, pages } from "../learning";
import type { Chunk, Explanation, Level } from "../types";
import { DraftNote, Failure, Link, Problem, Waiting, Writing } from "../ui";

/** One concept the learner has not got yet, in a format the lesson did not use. */
export function ExplainPage({
  courseId,
  level,
  conceptId,
}: {
  courseId: string;
  level: Level;
  conceptId: string;
}) {
  const [way, setWay] = useState(0);
  const page = useLoad(
    `explain ${conceptId} ${level} ${way}`,
    (signal) =>
      api.get<Explanation>(
        `/content/courses/${courseId}/concepts/${conceptId}/explanation?level=${level}&way=${way}`,
        signal,
      ),
    (e) => (e.status === "generating" ? 2000 : null),
    `/content/courses/${courseId}/events`,
  );
  const chunks = useLoad(`chunks ${courseId} true`, (signal) =>
    api.get<Chunk[]>(`/content/courses/${courseId}/chunks`, signal),
  );
  const back = <Link to={`/lesson/${courseId}/${level}`}>Back to the lesson</Link>;
  if (page.error && !page.data) return <Failure error={page.error} retry={page.reload} />;
  if (!page.data) return <Waiting>Opening the explanation</Waiting>;
  const e = page.data;
  const kind = intelligence(e.intelligence);
  const format = e.format;
  const used = (chunks.data ?? []).filter((c) => format?.source_chunks.includes(c.ord));
  const [first, last] = [used[0], used[used.length - 1]];
  return (
    <div className="lesson explain">
      <p>{back}</p>
      <h1>{e.concept}</h1>
      <p className="lead">
        The {levelName(level)} lesson again, for this idea only, through{" "}
        {kind.name.toLowerCase()}.
      </p>
      {e.status === "failed" ? (
        <Problem>This explanation could not be written. Try again in five minutes.</Problem>
      ) : !format ? (
        <Writing until={e.waits_until}>Writing it for you, this takes a few seconds</Writing>
      ) : (
        <article style={{ "--band": kind.color } as never}>
          <div className="page" key={e.intelligence}>
            <p className="eyebrow">{kind.gardner}</p>
            <h2 dir={direction(format.title)}>{format.title}</h2>
            {format.draft && <DraftNote />}
            <Blocks blocks={format.blocks} />
          </div>
          {format.flagged && (
            <Problem>
              Some sentences here could not be found in the PDF. Compare them with{" "}
              {first && last ? pages(first.page_start, last.page_end) : "the lesson"}.
            </Problem>
          )}
          <div className="row ends">
            {way + 1 < e.ways ? (
              <button type="button" className="quiet" onClick={() => setWay(way + 1)}>
                Try another way
              </button>
            ) : (
              <span />
            )}
            <Link to={`/lesson/${courseId}/quiz/${level}/${conceptId}`} className="button">
              Practise this idea
            </Link>
          </div>
        </article>
      )}
    </div>
  );
}
