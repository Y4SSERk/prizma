import { useState } from "react";
import { api } from "../api";
import { go, useAction, useLoad } from "../hooks";
import { moment, topThree } from "../learning";
import type { ClassProfile, Classroom, Course, Exam, User } from "../types";
import { Failure, Link, Problem, Spectrum, Waiting } from "../ui";
import { NewExam } from "./exam";
import { CourseList, UploadForm } from "./home";

const shown = (code: string) => `${code.slice(0, 4)}-${code.slice(4)}`;
const students = (n: number) => `${n} ${n === 1 ? "student" : "students"}`;

function JoinForm({ initial = "" }: { initial?: string }) {
  const [code, setCode] = useState(initial);
  const { busy, error, run } = useAction();
  return (
    <form
      className="sheet"
      onSubmit={(event) => {
        event.preventDefault();
        void run(async () => {
          const room = await api.post<Classroom>("/core/classes/join", { code: code.trim() });
          go(`/classes/${room.id}`, true);
        });
      }}
    >
      <h2>Join a class</h2>
      <label>
        Class code
        <input
          className="code"
          value={code}
          onChange={(event) => setCode(event.target.value.toUpperCase())}
          autoComplete="off"
          minLength={8}
          maxLength={12}
          placeholder="ABCD-EFGH"
          required
        />
      </label>
      {error && <Problem>{error}</Problem>}
      <button type="submit" disabled={busy}>
        Join class
      </button>
    </form>
  );
}

export function JoinPage({ user }: { user: User }) {
  const code = new URLSearchParams(location.search).get("code") ?? "";
  if (user.role !== "student") {
    return (
      <div className="narrow">
        <h1>Only students join classes</h1>
        <p>Sign out, then sign in with a student account to use this code.</p>
      </div>
    );
  }
  return (
    <div className="narrow">
      <JoinForm initial={code} />
    </div>
  );
}

export function ClassesPage({ user }: { user: User }) {
  const classes = useLoad("classes", (signal) => api.get<Classroom[]>("/core/classes", signal));
  const { busy, error, run } = useAction();
  if (classes.error) return <Failure error={classes.error} retry={classes.reload} />;
  if (!classes.data) return <Waiting>Loading your classes</Waiting>;
  return (
    <div className="home">
      <div>
        <h1>Your classes</h1>
        {classes.data.length ? (
          <ul className="courses">
            {classes.data.map((c) => (
              <li key={c.id}>
                <Link to={`/classes/${c.id}`}>
                  <strong>{c.name}</strong>
                  <span className="note">{students(c.member_count)}</span>
                </Link>
              </li>
            ))}
          </ul>
        ) : (
          <p className="empty">
            {user.role === "teacher"
              ? "No classes yet. Create one, then share its code with your students."
              : "No classes yet. Ask your teacher for the class code."}
          </p>
        )}
      </div>
      {user.role === "teacher" && (
        <form
          className="sheet"
          onSubmit={(event) => {
            event.preventDefault();
            const name = String(new FormData(event.currentTarget).get("name"));
            void run(async () => {
              const room = await api.post<Classroom>("/core/classes", { name });
              go(`/classes/${room.id}`);
            });
          }}
        >
          <h2>New class</h2>
          <label>
            Name
            <input name="name" maxLength={100} placeholder="Biology, group 2" required />
          </label>
          {error && <Problem>{error}</Problem>}
          <button type="submit" disabled={busy}>
            Create class
          </button>
        </form>
      )}
      {user.role === "student" && <JoinForm />}
    </div>
  );
}

function Invite({ room }: { room: Classroom }) {
  // Fetched with the access token, so a plain <img src> would not work.
  const qr = useLoad(`qr ${room.id}`, () => api.text(`/core/classes/${room.id}/qr.svg`));
  return (
    <section className="sheet invite">
      <h2>Invite students</h2>
      <p className="code">{shown(room.join_code!)}</p>
      {qr.data && (
        <img
          src={`data:image/svg+xml,${encodeURIComponent(qr.data)}`}
          alt={`QR code that opens the page to join ${room.name}`}
          width="200"
          height="200"
        />
      )}
      <p className="note">Students scan it, or type the code on their Classes page.</p>
    </section>
  );
}

const EXAM_NOTE: Record<Exam["status"], (exam: Exam) => string> = {
  draft: () => "Draft: read the questions, then publish",
  open: (e) => `Open until ${moment(e.due_at!)}`,
  submitted: (e) => `Handed in. Results after ${moment(e.due_at!)}`,
  closed: (e) => (e.submissions === null && e.score === null ? "You missed this one" : "Over"),
};

function Exams({ exams, teaches }: { exams: Exam[]; teaches: boolean }) {
  return (
    <ul className="members">
      {exams.map((e) => (
        <li key={e.id}>
          <Link to={`/exam/${e.id}`}>
            <strong>{e.title}</strong>
          </Link>
          <span className="note">{EXAM_NOTE[e.status](e)}</span>
          {teaches && e.status !== "draft" && <span className="end">{students(e.submissions ?? 0)} handed in</span>}
          {e.score !== null && (
            <span className="end">
              {e.score} of {e.total} right
            </span>
          )}
        </li>
      ))}
    </ul>
  );
}

function Groups({ profile }: { profile: ClassProfile }) {
  const { groups } = profile;
  if (groups.length < 2) {
    return (
      <p className="note">
        The average of {profile.profiles} of {students(profile.members)}. They learn in similar
        ways, so lessons you share are written for the three thickest rays.
      </p>
    );
  }
  return (
    <>
      <p>
        The {students(profile.profiles)} who took the test fall into {groups.length} groups. A
        lesson you share now is written once for each group, and every student reads their own.
      </p>
      <ul className="groups">
        {groups.map((g, n) => (
          <li key={n}>
            <strong>Group {n + 1}</strong>
            <span className="note">{students(g.members.length)}</span>
            <ul>
              {topThree(g.scores).map((i) => (
                <li key={i.id} style={{ "--band": i.color } as never}>
                  {i.name}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
      <p className="note">The class average, for comparison:</p>
    </>
  );
}

export function ClassPage({ id }: { id: string }) {
  const page = useLoad(
    `class ${id}`,
    async (signal) => {
      const room = await api.get<Classroom>(`/core/classes/${id}`, signal);
      const [courses, exams, profile] = await Promise.all([
        api.get<Course[]>(`/content/courses?class_id=${id}`, signal),
        api.get<Exam[]>(`/core/exams?class_id=${id}`, signal),
        room.is_teacher
          ? api.get<ClassProfile>(`/core/classes/${id}/profile`, signal)
          : Promise.resolve(undefined),
      ]);
      return { room, courses, exams, profile };
    },
    ({ courses }) =>
      courses.some((c) => c.status === "queued" || c.status === "processing") ? 3000 : null,
  );
  const { busy, error, run } = useAction();
  if (page.error && !page.data) return <Failure error={page.error} retry={page.reload} />;
  if (!page.data) return <Waiting>Loading the class</Waiting>;
  const { room, courses, exams, profile } = page.data;
  const ready = courses.filter((c) => c.status === "ready");
  const groupOf = (who: string) => profile!.groups.findIndex((g) => g.members.includes(who));
  const members = room.members ?? [];
  return (
    <div className="home">
      <div>
        <h1>{room.name}</h1>
        <h2>Lessons</h2>
        {courses.length ? (
          <CourseList courses={courses} classes={[]} />
        ) : (
          <p className="empty">
            {room.is_teacher
              ? "No lessons yet. Upload a PDF to share the first one."
              : "Your teacher has not shared a lesson yet."}
          </p>
        )}
        {exams.length > 0 && (
          <>
            <h2>Exams</h2>
            <Exams exams={exams} teaches={room.is_teacher} />
          </>
        )}
        {profile && (
          <>
            {ready.length > 0 && members.length > 0 && (
              <>
                <h2>How the class is doing</h2>
                <ul className="members">
                  {ready.map((c) => (
                    <li key={c.id}>
                      <strong>{c.title}</strong>
                      <Link to={`/classes/${id}/lesson/${c.id}`}>See the mastery</Link>
                    </li>
                  ))}
                </ul>
              </>
            )}
            <h2>How this class learns</h2>
            {profile.profiles ? (
              <>
                <Groups profile={profile} />
                <Spectrum scores={profile.scores} />
              </>
            ) : (
              <p className="empty">
                No student has taken the test yet. Share lessons after they have, so that the
                lessons fit the class.
              </p>
            )}
            <h2>Students</h2>
            {error && <Problem>{error}</Problem>}
            {members.length ? (
              <ul className="members">
                {members.map((m) => (
                  <li key={m.id}>
                    <strong>{m.email}</strong>
                    <span className="note">{!m.has_profile
                        ? "No test yet"
                        : profile.groups.length > 1 && groupOf(m.id) >= 0
                          ? `Group ${groupOf(m.id) + 1}`
                          : "Test taken"}</span>
                    <button
                      type="button"
                      className="text danger"
                      disabled={busy}
                      onClick={() => {
                        if (!window.confirm(`Remove ${m.email} from ${room.name}?`)) return;
                        void run(async () => {
                          await api.remove(`/core/classes/${id}/members/${m.id}`);
                          page.reload();
                        });
                      }}
                    >
                      Remove
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="empty">Nobody has joined yet. Share the code to invite students.</p>
            )}
          </>
        )}
      </div>
      {room.is_teacher && (
        <div className="stack">
          <Invite room={room} />
          <section className="sheet">
            <h2>Share a lesson</h2>
            <UploadForm classes={[]} classId={room.id} />
          </section>
          {ready.length > 0 && <NewExam classId={room.id} courses={ready} />}
        </div>
      )}
    </div>
  );
}
