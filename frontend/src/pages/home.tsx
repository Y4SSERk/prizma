import { useState } from "react";
import { api, ApiError } from "../api";
import { go, useAction, useLoad } from "../hooks";
import { intelligence, levelName, timeLeft } from "../learning";
import type { Classroom, Course, Exam, Profile, Review, User } from "../types";
import { Failure, Link, Problem, Waiting } from "../ui";

const MAX_BYTES = 50 * 1024 * 1024;

export async function loadCourses(signal?: AbortSignal) {
  const [own, classes] = await Promise.all([
    api.get<Course[]>("/content/courses", signal),
    api.get<Classroom[]>("/core/classes", signal),
  ]);
  const shared = await Promise.all(
    classes.map((c) => api.get<Course[]>(`/content/courses?class_id=${c.id}`, signal)),
  );
  const all = new Map([...own, ...shared.flat()].map((c) => [c.id, c]));
  const courses = [...all.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
  return { courses, classes };
}

const loadProfile = (signal: AbortSignal) =>
  api.get<Profile>("/core/mi-test/profile", signal).catch((error) => {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  });

export function UploadForm({ classes, classId }: { classes: Classroom[]; classId?: string }) {
  const [file, setFile] = useState<File>();
  const { busy, error, run } = useAction();
  const tooLarge = file !== undefined && file.size > MAX_BYTES;
  const taught = classes.filter((c) => c.is_teacher);
  const upload = (form: FormData) =>
    run(async () => {
      if (!form.get("class_id")) form.delete("class_id");
      const made = await api.upload<{ course_id: string }>("/content/courses", form);
      go(`/lesson/${made.course_id}`);
    });
  return (
    <form
      className="upload"
      onSubmit={(event) => {
        event.preventDefault();
        void upload(new FormData(event.currentTarget));
      }}
    >
      <label className="drop">
        <input
          type="file"
          name="file"
          accept="application/pdf,.pdf"
          required
          onChange={(event) => setFile(event.target.files?.[0])}
        />
        <strong>{file ? file.name : "Choose a course PDF"}</strong>
        <span>Typed or scanned, up to 50 MB and 600 pages</span>
      </label>
      {classId && <input type="hidden" name="class_id" value={classId} />}
      {!classId && taught.length > 0 && (
        <label>
          Who is it for?
          <select name="class_id" defaultValue="">
            <option value="">Only me</option>
            {taught.map((c) => (
              <option key={c.id} value={c.id}>
                The class {c.name}
              </option>
            ))}
          </select>
        </label>
      )}
      {tooLarge && <Problem>This file is too large. The limit is 50 MB.</Problem>}
      {error && <Problem>{error}</Problem>}
      <button type="submit" disabled={busy || !file || tooLarge}>
        {busy ? "Uploading" : "Create lesson"}
      </button>
    </form>
  );
}

const STATUS = {
  queued: "Waiting to start",
  processing: "Reading the PDF",
  failed: "Could not be read",
  ready: "",
};

export function CourseList({ courses, classes }: { courses: Course[]; classes: Classroom[] }) {
  return (
    <ul className="courses">
      {courses.map((course) => {
        const room = classes.find((c) => c.id === course.class_id);
        return (
          <li key={course.id}>
            <Link to={`/lesson/${course.id}`}>
              <span className="chips" aria-hidden>
                {course.top_intelligences.map((id) => (
                  <i key={id} style={{ background: intelligence(id).color }} />
                ))}
              </span>
              <strong>{course.title}</strong>
              <span className="note">
                {STATUS[course.status] || (course.page_count ? `${course.page_count} ${course.page_count === 1 ? "page" : "pages"}` : "")}
                {room && `, shared with ${room.name}`}
              </span>
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

export function HomePage({ user }: { user: User }) {
  const lessons = useLoad("courses", loadCourses, ({ courses }) =>
    courses.some((c) => c.status === "queued" || c.status === "processing") ? 3000 : null,
  );
  const profile = useLoad("profile", loadProfile);
  const reviews = useLoad("reviews", (signal) => api.get<Review[]>("/core/reviews", signal));

  const exams = useLoad("exams", (signal) =>
    user.role === "student" ? api.get<Exam[]>("/core/exams", signal) : Promise.resolve([]),
  );

  if (lessons.error && !lessons.data) {
    return <Failure error={lessons.error} retry={lessons.reload} />;
  }
  if (!lessons.data) return <Waiting>Loading your lessons</Waiting>;
  const { courses, classes } = lessons.data;
  const due = (reviews.data ?? []).filter((r) => Date.parse(r.due_at) <= Date.now());
  const toSit = (exams.data ?? []).filter((e) => e.status === "open");
  const title = (id: string) => courses.find((c) => c.id === id)?.title;
  return (
    <div className="home">
      <div>
        <h1>Your lessons</h1>
        {profile.data === null && (
          <aside className="nudge">
            <p>
              <strong>Find out how you learn.</strong> Answer 36 short statements before you upload,
              so that your lessons fit you.
            </p>
            <Link to="/profile" className="button">
              Take the test
            </Link>
          </aside>
        )}
        {due.length > 0 && (
          <section className="due">
            <h2>Due for review</h2>
            <ul>
              {due.slice(0, 6).map((r) => (
                <li key={r.concept_id + r.level}>
                  <Link to={`/lesson/${r.course_id}/quiz/${r.level}/${r.concept_id}`}>
                    <strong>{r.concept}</strong>
                    <span className="note">
                      {levelName(r.level)}
                      {title(r.course_id) && ` in ${title(r.course_id)}`}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        )}
        {toSit.length > 0 && (
          <section className="due">
            <h2>Exams to take</h2>
            <ul>
              {toSit.map((e) => (
                <li key={e.id}>
                  <Link to={`/exam/${e.id}`}>
                    <strong>{e.title}</strong>
                    <span className="note">{timeLeft(e.due_at!)} left</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        )}
        {courses.length ? (
          <CourseList courses={courses} classes={classes} />
        ) : (
          <p className="empty">
            No lessons yet. Upload a PDF
            {user.role === "student" && (
              <>
                , or <Link to="/classes">join a class</Link> to see the lessons of your teacher
              </>
            )}
            .
          </p>
        )}
      </div>
      {user.role !== "admin" && (
        <section className="sheet">
          <h2>New lesson</h2>
          <UploadForm classes={classes} />
        </section>
      )}
    </div>
  );
}
