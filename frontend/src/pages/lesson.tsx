import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Blocks } from "../blocks";
import { go, useAction, useLoad } from "../hooks";
import { direction, intelligence, levelList, levelName, LEVELS, missingBefore, pages } from "../learning";
import type { Chunk, Course, Format, Level, LevelLesson, Progress, User } from "../types";
import { DraftNote, Failure, Link, Mastery, Problem, Waiting, Writing } from "../ui";

function LevelSteps({
  courseId,
  level,
  progress,
  preview,
}: {
  courseId: string;
  level: Level;
  progress?: Progress;
  preview: boolean;
}) {
  return (
    <nav className="levels" aria-label="Levels">
      <ol>
        {LEVELS.map((step) => {
          const state = progress?.levels.find((l) => l.level === step.id);
          const missing = preview ? [] : missingBefore(step.id, progress);
          const kind = state?.mastered ? "mastered" : missing.length ? "early" : undefined;
          return (
            <li key={step.id} className={kind}>
              <Link
                to={`/lesson/${courseId}/${step.id}`}
                aria-current={step.id === level ? "step" : undefined}
              >
                <strong>{step.name}</strong>
                <span>
                  {kind === "mastered"
                    ? "Mastered"
                    : kind === "early"
                      ? `Not ready yet: pass ${levelList(missing)} first`
                      : step.hint}
                </span>
              </Link>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

function Source({ chunks, format }: { chunks: Chunk[] | undefined; format: Format }) {
  const used = (chunks ?? []).filter((c) => format.source_chunks.includes(c.ord));
  return (
    <aside className="source" aria-label="Source in your PDF">
      <h3>In your PDF</h3>
      {format.flagged ? (
        <Problem>
          Some sentences here could not be found in the PDF. Compare them with the text below.
        </Problem>
      ) : (
        format.faithfulness !== null && (
          <p className="note">This text was checked against the passages below.</p>
        )
      )}
      {used.map((c) => (
        <blockquote key={c.ord} dir={direction(c.text)}>
          <cite>{pages(c.page_start, c.page_end)}</cite>
          {c.text}
        </blockquote>
      ))}
    </aside>
  );
}

/** A long book has over a hundred parts: the list scrolls by itself and follows the reader. */
function Sections({
  sections,
  current,
  open,
}: {
  sections: LevelLesson["sections"];
  current: number;
  open: (ord: number) => void;
}) {
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    const item = list.current?.querySelector<HTMLElement>("[aria-current]")?.parentElement;
    if (!item || !list.current) return;
    const { clientHeight, clientWidth } = list.current;
    // Not scrollIntoView, which would move the whole page too.
    list.current.scrollTo({
      top: item.offsetTop - clientHeight / 2,
      left: item.offsetLeft - clientWidth / 4,
    });
  }, [current]);
  return (
    <nav className="sections" aria-label="Sections">
      <ol ref={list}>
        {sections.map((s) => (
          <li key={s.ord}>
            <button
              type="button"
              aria-current={s.ord === current ? "true" : undefined}
              onClick={() => open(s.ord)}
            >
              {s.heading ?? pages(s.page_start, s.page_end)}
            </button>
          </li>
        ))}
      </ol>
    </nav>
  );
}

export function LessonPage({
  courseId,
  level,
  user,
}: {
  courseId: string;
  level: Level;
  user: User;
}) {
  const [picked, setPicked] = useState(0);
  const [tab, setTab] = useState<string>();
  const [group, setGroup] = useState(0); // a teacher can read as each group of the class does
  const { busy, error: deleteError, run } = useAction();

  const course = useLoad(
    `course ${courseId}`,
    (signal) => api.get<Course>(`/content/courses/${courseId}`, signal),
    (c) => (c.status === "queued" || c.status === "processing" ? 1500 : null),
    `/content/courses/${courseId}/events`,
  );
  const ready = course.data?.status === "ready";
  const lesson = useLoad(
    `lesson ${courseId} ${level} ${ready} ${group}`,
    (signal) =>
      ready
        ? api.get<LevelLesson>(
            `/content/lessons/${courseId}/levels/${level}?section=${picked}&group=${group}`,
            signal,
          )
        : Promise.resolve(undefined),
    (l) => (l?.status === "generating" || l?.status === "pending" ? 2000 : null),
    `/content/courses/${courseId}/events`,
  );
  const chunks = useLoad(`chunks ${courseId} ${ready}`, (signal) =>
    ready
      ? api.get<Chunk[]>(`/content/courses/${courseId}/chunks`, signal)
      : Promise.resolve(undefined),
  );
  const progress = useLoad(`progress ${courseId}`, (signal) =>
    api.get<Progress>(`/core/progress/${courseId}`, signal),
  );

  if (course.error && !course.data) return <Failure error={course.error} retry={course.reload} />;
  if (!course.data) return <Waiting>Opening the lesson</Waiting>;
  const c = course.data;
  const remove = () =>
    run(async () => {
      if (!window.confirm(`Delete “${c.title}” and everything made from it?`)) return;
      await api.remove(`/content/courses/${courseId}`);
      go("/");
    });

  if (c.status === "failed") {
    return (
      <div className="narrow">
        <h1>{c.title}</h1>
        <Problem>
          This PDF could not be turned into a lesson: {c.error ?? "unknown reason"}.
        </Problem>
        {c.error?.includes("no readable text") && (
          <p>
            Scanned pages are read too, if they are straight, sharp and in print. Try a better scan,
            or the original file.
          </p>
        )}
        <div className="row">
          <Link to="/" className="button">
            Upload another PDF
          </Link>
          <button type="button" className="quiet" disabled={busy} onClick={() => void remove()}>
            Delete this one
          </button>
        </div>
      </div>
    );
  }

  const state = progress.data?.levels.find((l) => l.level === level);
  const preview = user.role === "teacher" && c.class_id !== null;
  const missing = preview ? [] : missingBefore(level, progress.data);
  const quizLevel = missing[0] ?? level;
  const data = lesson.data;
  const sections = data?.sections ?? [];
  const section = sections.find((s) => s.ord === picked) ?? sections[0];
  const order = data?.intelligences ?? c.top_intelligences;
  const formats = order.flatMap(
    (id) => section?.formats.filter((f) => f.intelligence === id) ?? [],
  );
  const format = formats.find((f) => f.intelligence === tab) ?? formats[0];
  const position = section ? sections.indexOf(section) : 0;
  const next = sections[position + 1];
  const open = (ord: number) => {
    setPicked(ord);
    lesson.reload(); // the server writes this section and the next ones if they are missing
    window.scrollTo(0, 0);
  };

  return (
    <div className="lesson">
      <header>
        <h1>{c.title}</h1>
        {state?.mastery != null && (
          <Mastery value={state.mastery} label={`${levelName(level)} in this lesson`} />
        )}
      </header>
      <LevelSteps courseId={courseId} level={level} progress={progress.data} preview={preview} />

      {missing.length > 0 && (
        <aside className="early-note">
          <p>
            <strong>You are not ready for {levelName(level)} yet.</strong> You can read ahead, but
            pass the {levelList(missing)} {missing.length === 1 ? "quiz" : "quizzes"} first: the{" "}
            {levelName(level)} quiz opens after that.
          </p>
        </aside>
      )}

      {preview && (c.groups?.length ?? 0) > 1 && (
        <label className="as-group">
          Read as
          <select value={group} onChange={(event) => setGroup(Number(event.target.value))}>
            {c.groups!.map((ids, n) => (
              <option key={n} value={n}>
                Group {n + 1}: {ids.map((id) => intelligence(id).name).join(", ")}
              </option>
            ))}
          </select>
        </label>
      )}

      {lesson.error && !data ? (
        <Failure error={lesson.error} retry={lesson.reload} />
      ) : !section ? (
        <Waiting>
          {c.status === "queued"
            ? "Waiting to start"
            : c.status === "processing"
              ? "Reading your PDF and finding its main ideas"
              : "Opening the first section"}
        </Waiting>
      ) : (
        <div className="reader">
          <Sections sections={sections} current={section.ord} open={open} />
          {!format ? (
            <article>
              <Writing until={data?.waits_until}>
                Writing this section for you, this takes a few seconds
              </Writing>
            </article>
          ) : (
            <article style={{ "--band": intelligence(format.intelligence).color } as never}>
              <div className="tabs" role="group" aria-label="Ways to learn this section">
                {formats.map((f) => {
                  const kind = intelligence(f.intelligence);
                  return (
                    <button
                      key={f.intelligence}
                      type="button"
                      aria-pressed={f === format}
                      style={{ "--band": kind.color } as never}
                      onClick={() => setTab(f.intelligence)}
                    >
                      {kind.name}
                    </button>
                  );
                })}
              </div>
              <div className="page" key={`${section.ord} ${format.intelligence} ${level}`}>
                <p className="eyebrow">{intelligence(format.intelligence).gardner}</p>
                <h2 dir={direction(format.title)}>{format.title}</h2>
                {format.draft && <DraftNote />}
                <Blocks blocks={format.blocks} />
              </div>
              <div className="row ends">
                {next ? (
                  <button type="button" className="quiet" onClick={() => open(next.ord)}>
                    Next: {next.heading ?? pages(next.page_start, next.page_end)}
                  </button>
                ) : (
                  <span />
                )}
                <Link to={`/lesson/${courseId}/quiz/${quizLevel}`} className="button">
                  Take the {levelName(quizLevel)} quiz
                </Link>
              </div>
            </article>
          )}
          {format && <Source chunks={chunks.data} format={format} />}
        </div>
      )}
      {deleteError && <Problem>{deleteError}</Problem>}
      {(c.class_id === null || preview) && (
        <p className="apart">
          <button
            type="button"
            className="text danger"
            disabled={busy}
            onClick={() => void remove()}
          >
            Delete this lesson
          </button>
        </p>
      )}
    </div>
  );
}
