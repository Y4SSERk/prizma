import { api } from "../api";
import { useLoad } from "../hooks";
import { levelName, LEVELS, moment, percent } from "../learning";
import type { ClassMastery } from "../types";
import { Failure, Link, Mastery, Waiting } from "../ui";

const STATUS = { behind: "Needs help", not_started: "Not started", on_track: "On track" };

/** What a class has mastered in one lesson: per concept and level, then student by student. */
export function MasteryPage({ classId, courseId }: { classId: string; courseId: string }) {
  const page = useLoad(`mastery ${classId} ${courseId}`, (signal) =>
    api.get<ClassMastery>(`/core/classes/${classId}/courses/${courseId}/mastery`, signal),
  );
  if (page.error) return <Failure error={page.error} retry={page.reload} />;
  if (!page.data) return <Waiting>Loading the results</Waiting>;
  const { title, concepts, students } = page.data;
  const started = students.filter((s) => s.status !== "not_started").length;
  const levels = LEVELS.filter((l) => concepts.some((c) => c.levels[l.id]));
  return (
    <div className="progress">
      <p>
        <Link to={`/classes/${classId}`}>Back to the class</Link>
      </p>
      <h1>{title}</h1>
      <p className="lead">
        {started} of {students.length} {students.length === 1 ? "student has" : "students have"}{" "}
        answered questions on this lesson.
      </p>
      {levels.length > 0 && (
        <section>
          <h2>By concept</h2>
          <p className="note">
            The average chance that the students who tried get the next question right.
          </p>
          <div className="scroll">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Concept</th>
                  {levels.map((l) => (
                    <th key={l.id} scope="col">
                      {l.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {concepts.map((c) => (
                  <tr key={c.concept_id}>
                    <th scope="row">{c.concept}</th>
                    {levels.map((l) => {
                      const cell = c.levels[l.id];
                      return (
                        <td key={l.id}>
                          {cell ? (
                            <>
                              <Mastery value={cell.mastery} label={`${c.concept}, ${l.name}`} />
                              <span className="note">{cell.students} tried</span>
                            </>
                          ) : (
                            <span className="note">Nobody yet</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <section>
        <h2>By student</h2>
        <div className="scroll">
          <table className="grid">
            <thead>
              <tr>
                <th scope="col">Student</th>
                <th scope="col">How it goes</th>
                <th scope="col">Mastery</th>
                <th scope="col">Weakest concept</th>
                <th scope="col">Last answer</th>
              </tr>
            </thead>
            <tbody>
              {students.map((s) => (
                <tr key={s.id}>
                  <th scope="row">{s.email}</th>
                  <td>
                    <em className={`state ${s.status}`}>{STATUS[s.status]}</em>
                    {s.mastered.length > 0 && (
                      <span className="note">{s.mastered.map(levelName).join(", ")} mastered</span>
                    )}
                  </td>
                  <td>{s.mastery === null ? "" : percent(s.mastery)}</td>
                  <td>{s.weakest}</td>
                  <td>{s.last_answer && moment(s.last_answer)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
