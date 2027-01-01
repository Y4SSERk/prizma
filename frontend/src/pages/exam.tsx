import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api";
import { go, useAction, useLoad } from "../hooks";
import { direction, levelList, levelName, LEVELS, localInput, moment, percent, timeLeft } from "../learning";
import type { Course, Exam, ExamDetail, ExamQuestion, Level, User } from "../types";
import { Failure, Link, Problem, Waiting } from "../ui";

const DAY = 86_400_000;

export function NewExam({ classId, courses }: { classId: string; courses: Course[] }) {
  const { busy, error, run } = useAction();
  return (
    <form
      className="sheet"
      onSubmit={(event) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        void run(async () => {
          const exam = await api.post<Exam>(`/core/classes/${classId}/exams`, {
            title: form.get("title"),
            course_id: form.get("course"),
            levels: form.getAll("level"),
          });
          go(`/exam/${exam.id}`);
        });
      }}
    >
      <h2>New exam</h2>
      <label>
        Title
        <input name="title" maxLength={200} placeholder="Chapter 1" required />
      </label>
      <label>
        Lesson
        <select name="course">
          {courses.map((c) => (
            <option key={c.id} value={c.id}>
              {c.title}
            </option>
          ))}
        </select>
      </label>
      <fieldset className="picks">
        <legend>Levels</legend>
        {LEVELS.map((l, n) => (
          <label key={l.id}>
            <input type="checkbox" name="level" value={l.id} defaultChecked={n < 2} />
            <span>{l.name}</span>
          </label>
        ))}
      </fieldset>
      <p className="note">
        New questions are written for it. You read them before your students do.
      </p>
      {error && <Problem>{error}</Problem>}
      <button type="submit" disabled={busy}>
        {busy ? "Starting" : "Write the questions"}
      </button>
    </form>
  );
}

/** A question with its answer: for the teacher, and for everybody after the deadline. */
function Solved({ q, children }: { q: ExamQuestion; children?: ReactNode }) {
  const mark = q.choice === null ? undefined : q.choice === q.correct ? "right" : "wrong";
  return (
    <li className={mark}>
      <h3 dir={direction(q.stem)}>{q.stem}</h3>
      <ul className="options">
        {q.options.map((option, n) => (
          <li key={n} className={n === q.correct ? "key" : undefined}>
            {option}
            {n === q.correct && <span className="note"> (right answer)</span>}
            {n === q.choice && n !== q.correct && <span className="note"> (your answer)</span>}
          </li>
        ))}
      </ul>
      <p className="verdict">
        {q.explanation} <span className="note">Page {q.page} of the PDF.</span>
      </p>
      {children}
    </li>
  );
}

function Deadline({ exam, dropped = [], done }: { exam: Exam; dropped?: string[]; done: () => void }) {
  const { busy, error, run } = useAction();
  const first = exam.due_at === null;
  const start = first ? new Date(Date.now() + 7 * DAY) : new Date(exam.due_at!);
  return (
    <form
      className="sheet"
      onSubmit={(event) => {
        event.preventDefault();
        const due = new Date(String(new FormData(event.currentTarget).get("due")));
        void run(async () => {
          await api.post(`/core/exams/${exam.id}/publish`, { due_at: due.toISOString(), dropped });
          done();
        });
      }}
    >
      <label>
        Deadline
        <input
          type="datetime-local"
          name="due"
          defaultValue={localInput(start)}
          min={localInput(new Date())}
          required
        />
      </label>
      {first && (
        <p className="note">
          Every student gets one attempt. Scores and answers appear after the deadline.
        </p>
      )}
      {error && <Problem>{error}</Problem>}
      <button type="submit" disabled={busy}>
        {first ? "Publish to the class" : "Move the deadline"}
      </button>
    </form>
  );
}

function TeacherView({ exam, reload }: { exam: ExamDetail; reload: () => void }) {
  const [dropped, setDropped] = useState<string[]>([]);
  const { busy, error, run } = useAction();
  const results = exam.results ?? [];
  const remove = () =>
    run(async () => {
      if (!window.confirm(`Delete “${exam.title}” and its results?`)) return;
      await api.remove(`/core/exams/${exam.id}`);
      go(`/classes/${exam.class_id}`, true);
    });
  const mean = results.reduce((sum, r) => sum + r.score, 0) / (results.length * exam.total);
  return (
    <div className="home">
      <div className="quiz">
        <p>
          <Link to={`/classes/${exam.class_id}`}>Back to the class</Link>
        </p>
        <h1>{exam.title}</h1>
        {exam.status === "draft" ? (
          exam.writing === "writing" ? (
            <Waiting>Writing the {levelList(exam.levels)} questions from the PDF</Waiting>
          ) : exam.writing === "failed" ? (
            <>
              <Problem>Some questions could not be written.</Problem>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run(async () => {
                    await api.send(`/core/exams/${exam.id}/retry`);
                    reload();
                  })
                }
              >
                Write them again
              </button>
            </>
          ) : (
            <p className="lead">
              Read the questions, leave out those you do not want, then publish the exam.
            </p>
          )
        ) : (
          <>
            <p className="lead">
              {exam.status === "open" ? "Open until" : "Ended on"} {moment(exam.due_at!)}.{" "}
              {results.length
                ? `${results.length} handed in, ${percent(mean)} right on average.`
                : "Nobody has handed it in yet."}
            </p>
            {results.length > 0 && (
              <ul className="members">
                {results.map((r) => (
                  <li key={r.user_id}>
                    <strong>{r.email}</strong>
                    <span className="note">{moment(r.submitted_at)}</span>
                    <span className="end">
                      {r.score} of {exam.total}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
        {exam.levels.map((level) => {
          const found = exam.questions.filter((q) => q.level === level);
          return (
            found.length > 0 && (
              <section key={level}>
                <h2>{levelName(level)}</h2>
                <ol className="questions">
                  {found.map((q) => (
                    <Solved key={q.id} q={q}>
                      {exam.status === "draft" ? (
                        <label className="keep">
                          <input
                            type="checkbox"
                            checked={!dropped.includes(q.id)}
                            onChange={(event) =>
                              setDropped((old) =>
                                event.target.checked
                                  ? old.filter((id) => id !== q.id)
                                  : [...old, q.id],
                              )
                            }
                          />
                          <span>Keep this question</span>
                        </label>
                      ) : (
                        results.length > 0 && (
                          <p className="note">
                            {q.right} of {results.length} had it right.
                          </p>
                        )
                      )}
                    </Solved>
                  ))}
                </ol>
              </section>
            )
          );
        })}
        {error && <Problem>{error}</Problem>}
        <p className="apart">
          <button
            type="button"
            className="text danger"
            disabled={busy}
            onClick={() => void remove()}
          >
            Delete this exam
          </button>
        </p>
      </div>
      {exam.status !== "closed" && (exam.status === "open" || exam.writing === "ready") && (
        <div className="stack sticky">
          {exam.status === "draft" && (
            <p className="note">{exam.questions.length - dropped.length} questions kept</p>
          )}
          <Deadline exam={exam} dropped={dropped} done={reload} />
        </div>
      )}
    </div>
  );
}

const saved = (id: string) => `exam ${id}`;

/** Answers survive a closed tab or a reload until they are handed in. */
function readSaved(id: string): Record<string, number> {
  try {
    return JSON.parse(localStorage.getItem(saved(id)) ?? "{}");
  } catch {
    return {};
  }
}

function Paper({ exam, reload }: { exam: ExamDetail; reload: () => void }) {
  const [choices, setChoices] = useState(() => readSaved(exam.id));
  const [left, setLeft] = useState(() => timeLeft(exam.due_at!));
  const { busy, error, run } = useAction();
  const blank = exam.questions.filter((q) => choices[q.id] === undefined).length;

  const send = () =>
    run(async () => {
      await api.post(`/core/exams/${exam.id}/submission`, {
        answers: exam.questions
          .filter((q) => choices[q.id] !== undefined)
          .map((q) => ({ question_id: q.id, choice: choices[q.id] })),
      });
      localStorage.removeItem(saved(exam.id));
      reload();
      window.scrollTo(0, 0);
    });
  const latest = useRef(send);
  latest.current = send;

  useEffect(() => {
    const clock = window.setInterval(() => setLeft(timeLeft(exam.due_at!)), 15_000);
    // Handed in as it is when the time is up. Timers cannot wait longer than 24 days.
    const rest = Date.parse(exam.due_at!) - Date.now();
    const end = rest < DAY ? window.setTimeout(() => void latest.current(), rest) : undefined;
    return () => {
      window.clearInterval(clock);
      window.clearTimeout(end);
    };
  }, [exam.due_at]);

  const choose = (id: string, n: number) => {
    const next = { ...choices, [id]: n };
    setChoices(next);
    try {
      localStorage.setItem(saved(exam.id), JSON.stringify(next));
    } catch {
      // Private mode: the answers stay in this page.
    }
  };

  return (
    <form
      className="quiz"
      onSubmit={(event) => {
        event.preventDefault();
        const warning = `${blank} ${blank === 1 ? "question is" : "questions are"} blank. Hand in anyway?`;
        if (blank && !window.confirm(warning)) return;
        void send();
      }}
    >
      <h1>{exam.title}</h1>
      <p className="lead">
        You have one attempt and {left}. Scores and answers appear after{" "}
        {moment(exam.due_at!)}.
      </p>
      <ol className="questions">
        {exam.questions.map((q) => (
          <li key={q.id}>
            <fieldset disabled={busy}>
              <legend dir={direction(q.stem)}>{q.stem}</legend>
              {q.options.map((option, n) => (
                <label key={n}>
                  <input
                    type="radio"
                    name={q.id}
                    checked={choices[q.id] === n}
                    onChange={() => choose(q.id, n)}
                  />
                  <span>{option}</span>
                </label>
              ))}
            </fieldset>
          </li>
        ))}
      </ol>
      {error && <Problem>{error}</Problem>}
      <div className="row">
        <button type="submit" disabled={busy}>
          {busy ? "Handing in" : "Hand in"}
        </button>
        {blank > 0 && (
          <span className="note">
            {blank} {blank === 1 ? "question" : "questions"} left
          </span>
        )}
      </div>
    </form>
  );
}

function StudentView({ exam, reload }: { exam: ExamDetail; reload: () => void }) {
  if (exam.status === "open") return <Paper exam={exam} reload={reload} />;
  const back = <Link to={`/classes/${exam.class_id}`}>Back to the class</Link>;
  if (exam.status === "submitted") {
    return (
      <div className="narrow">
        <h1>Your exam is handed in</h1>
        <p className="lead">
          Your score and the answers appear here after {moment(exam.due_at!)}.
        </p>
        <p>{back}</p>
      </div>
    );
  }
  const wrong = exam.questions.filter((q) => q.choice !== q.correct);
  const weak = [...new Set(wrong.map((q) => q.concept))];
  const level = exam.levels.find((l: Level) => wrong.some((q) => q.level === l));
  return (
    <div className="quiz">
      <p>{back}</p>
      <h1>
        {exam.score === null ? exam.title : `${exam.score} of ${exam.total} right`}
      </h1>
      <p className="lead">
        {exam.score === null
          ? "You did not hand this exam in. Here are its questions and answers."
          : weak.length
            ? `Read again: ${weak.join(", ")}.`
            : "Everything right."}{" "}
        {level && <Link to={`/lesson/${exam.course_id}/${level}`}>Open the lesson</Link>}
      </p>
      <ol className="questions">
        {exam.questions.map((q) => (
          <Solved key={q.id} q={q}>
            {exam.score !== null && q.choice === null && <p className="note">You left it blank.</p>}
          </Solved>
        ))}
      </ol>
    </div>
  );
}

export function ExamPage({ id, user }: { id: string; user: User }) {
  const exam = useLoad(
    `exam ${id}`,
    (signal) => api.get<ExamDetail>(`/core/exams/${id}`, signal),
    (e) => (e.status === "draft" && e.writing === "writing" ? 3000 : null),
  );
  if (exam.error && !exam.data) return <Failure error={exam.error} retry={exam.reload} />;
  if (!exam.data) return <Waiting>Opening the exam</Waiting>;
  return user.role === "student" ? (
    <StudentView exam={exam.data} reload={exam.reload} />
  ) : (
    <TeacherView exam={exam.data} reload={exam.reload} />
  );
}
