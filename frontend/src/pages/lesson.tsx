import { useState } from "react";
import { api, ApiError } from "../api";
import { Blocks } from "../blocks";
import { go, useAction, useLoad } from "../hooks";
import { intelligence, LEVELS, levelName, pages } from "../learning";
import type {
  Chunk,
  Course,
  Format,
  Level,
  LevelLesson,
  Progress,
  User,
} from "../types";
import { Failure, Link, Mastery, Problem, Waiting } from "../ui";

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
        {LEVELS.map((step, i) => {
          const state = progress?.levels.find((l) => l.level === step.id);
          const open = i < 2 || preview || state?.unlocked;
          const inside = (
            <>
              <strong>{step.name}</strong>
              <span>
                {state?.mastered
                  ? "Mastered"
                  : open
                    ? step.hint
                    : `Opens when ${levelName(LEVELS[i - 1]!.id)} is mastered`}
              </span>
            </>
          );
          return (
            <li
              key={step.id}
              className={state?.mastered ? "mastered" : undefined}
            >
              {open ? (
                <Link
                  to={`/lesson/${courseId}/${step.id}`}
                  aria-current={step.id === level ? "step" : undefined}
                >
                  {inside}
                </Link>
              ) : (
                <span className="locked">{inside}</span>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

function Source({
  chunks,
  format,
}: {
  chunks: Chunk[] | undefined;
  format: Format;
}) {
  const used = (chunks ?? []).filter((c) =>
    format.source_chunks.includes(c.ord),
  );
  return (
    <aside className="source" aria-label="Source in your PDF">
      <h3>In your PDF</h3>
      {format.flagged ? (
        <Problem>
          Some sentences here could not be found in the PDF. Compare them with
          the text below.
        </Problem>
      ) : (
        format.faithfulness !== null && (
          <p className="note">
            This text was checked against the passages below.
          </p>
        )
      )}
      {used.map((c) => (
        <blockquote key={c.ord}>
          <cite>{pages(c.page_start, c.page_end)}</cite>
          {c.text}
        </blockquote>
      ))}
    </aside>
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
  const { busy, error: deleteError, run } = useAction();

  const course = useLoad(
    `course ${courseId}`,
    (signal) => api.get<Course>(`/content/courses/${courseId}`, signal),
    (c) => (c.status === "queued" || c.status === "processing" ? 1500 : null),
  );
  const ready = course.data?.status === "ready";
  const lesson = useLoad(
    `lesson ${courseId} ${level} ${ready}`,
    (signal) =>
      ready
        ? api.get<LevelLesson>(
            `/content/lessons/${courseId}/levels/${level}?section=${picked}`,
            signal,
          )
        : Promise.resolve(undefined),
    (l) =>
      l?.status === "generating" || l?.status === "pending" ? 2000 : null,
  );
  const chunks = useLoad(`chunks ${courseId} ${ready}`, (signal) =>
    ready
      ? api.get<Chunk[]>(`/content/courses/${courseId}/chunks`, signal)
      : Promise.resolve(undefined),
  );
  const progress = useLoad(`progress ${courseId}`, (signal) =>
    api.get<Progress>(`/core/progress/${courseId}`, signal),
  );

  if (course.error && !course.data)
    return <Failure error={course.error} retry={course.reload} />;
  if (!course.data) return <Waiting>Opening the lesson</Waiting>;
  const c = course.data;
  const remove = () =>
    run(async () => {
      if (!window.confirm(`Delete “${c.title}” and everything made from it?`))
        return;
      await api.remove(`/content/courses/${courseId}`);
      go("/");
    });

  if (c.status === "failed") {
    return (
      <div className="narrow">
        <h1>{c.title}</h1>
        <Problem>
          This PDF could not be turned into a lesson:{" "}
          {c.error ?? "unknown reason"}.
        </Problem>
        <p>
          Scanned pages are read too, if they are straight, sharp and in print.
          Try a better scan, or the original file.
        </p>
        <div className="row">
          <Link to="/" className="button">
            Upload another PDF
          </Link>
          <button
            type="button"
            className="quiet"
            disabled={busy}
            onClick={() => void remove()}
          >
            Delete this one
          </button>
        </div>
      </div>
    );
  }

  const state = progress.data?.levels.find((l) => l.level === level);
  const preview = user.role === "teacher" && c.class_id !== null;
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
          <Mastery
            value={state.mastery}
            label={`${levelName(level)} in this lesson`}
          />
        )}
      </header>
      <LevelSteps
        courseId={courseId}
        level={level}
        progress={progress.data}
        preview={preview}
      />

      {lesson.error && !data ? (
        lesson.error instanceof ApiError && lesson.error.status === 403 ? (
          <div className="failure">
            <p>
              This level is still locked. Master the level before it with its
              quiz.
            </p>
          </div>
        ) : (
          <Failure error={lesson.error} retry={lesson.reload} />
        )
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
          <nav className="sections" aria-label="Sections">
            <ol>
              {sections.map((s) => (
                <li key={s.ord}>
                  <button
                    type="button"
                    aria-current={s === section ? "true" : undefined}
                    onClick={() => open(s.ord)}
                  >
                    {s.heading ?? pages(s.page_start, s.page_end)}
                  </button>
                </li>
              ))}
            </ol>
          </nav>
          {!format ? (
            <article>
              <Waiting>
                Writing this section for you, this takes a few seconds
              </Waiting>
            </article>
          ) : (
            <article
              style={
                { "--band": intelligence(format.intelligence).color } as never
              }
            >
              <div
                className="tabs"
                role="group"
                aria-label="Ways to learn this section"
              >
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
              <div
                className="page"
                key={`${section.ord} ${format.intelligence} ${level}`}
              >
                <h2>{format.title}</h2>
                <Blocks blocks={format.blocks} />
              </div>
              <div className="row ends">
                {next ? (
                  <button
                    type="button"
                    className="quiet"
                    onClick={() => open(next.ord)}
                  >
                    Next:{" "}
                    {next.heading ?? pages(next.page_start, next.page_end)}
                  </button>
                ) : (
                  <span />
                )}
                <Link
                  to={`/lesson/${courseId}/quiz/${level}`}
                  className="button"
                >
                  Take the {levelName(level)} quiz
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
