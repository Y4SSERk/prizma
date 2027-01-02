import { api } from "../api";
import { useLoad } from "../hooks";
import { levelName, percent, STEP_TEXT } from "../learning";
import type { Progress, Review } from "../types";
import { Failure, Link, Mastery, Waiting } from "../ui";
import { loadCourses } from "./home";

const day = (iso: string) =>
  new Date(iso).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });

export function ProgressPage() {
  const all = useLoad("progress", async (signal) => {
    const [progress, reviews, { courses }] = await Promise.all([
      api.get<Progress[]>("/core/progress", signal),
      api.get<Review[]>("/core/reviews?due_only=false", signal),
      loadCourses(signal),
    ]);
    return { progress, reviews, titles: new Map(courses.map((c) => [c.id, c.title])) };
  });
  if (all.error) return <Failure error={all.error} retry={all.reload} />;
  if (!all.data) return <Waiting>Loading your progress</Waiting>;
  const { reviews, titles } = all.data;
  const progress = all.data.progress.filter((p) => titles.has(p.course_id));
  const upcoming = reviews.filter((r) => titles.has(r.course_id));
  if (!progress.length) {
    return (
      <div className="narrow">
        <h1>Your progress</h1>
        <p className="empty">
          Nothing to show yet. Open <Link to="/">a lesson</Link>, read a section, then take its quiz.
        </p>
      </div>
    );
  }
  return (
    <div className="progress">
      <h1>Your progress</h1>
      {progress.map((p) => (
        <section key={p.course_id}>
          <h2>
            <Link to={`/lesson/${p.course_id}`}>{titles.get(p.course_id)}</Link>
          </h2>
          <p className="note">
            {p.correct} of {p.answered} answers right ({percent(p.correct / p.answered)})
          </p>
          {p.levels
            .filter((l) => l.mastery !== null)
            .map((l) => (
              <details key={l.level} open={!l.mastered}>
                <summary>
                  <strong>{levelName(l.level)}</strong>
                  <Mastery value={l.mastery!} label={levelName(l.level)} />
                </summary>
                <ul className="concepts">
                  {l.concepts.map((c) => (
                    <li key={c.concept_id}>
                      <span>{c.concept}</span>
                      <Mastery value={c.mastery} label={c.concept} />
                      <em className={c.next_step}>{STEP_TEXT[c.next_step]}</em>
                      {c.next_step === "remediate" && (
                        <Link to={`/lesson/${p.course_id}/explain/${l.level}/${c.concept_id}`}>
                          Explain it another way
                        </Link>
                      )}
                    </li>
                  ))}
                </ul>
              </details>
            ))}
        </section>
      ))}
      {upcoming.length > 0 && (
        <section>
          <h2>Coming reviews</h2>
          <ul className="reviews">
            {upcoming.map((r) => {
              const due = Date.parse(r.due_at) <= Date.now();
              return (
                <li key={r.concept_id + r.level}>
                  <strong>{r.concept}</strong>
                  <span className="note">{levelName(r.level)}</span>
                  {due ? (
                    <Link to={`/lesson/${r.course_id}/quiz/${r.level}/${r.concept_id}`}>
                      Review now
                    </Link>
                  ) : (
                    <span>{day(r.due_at)}</span>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}
