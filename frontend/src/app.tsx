import { useCallback, useEffect, useState } from "react";
import { api, refresh, setSignedOutHandler, signOut } from "./api";
import { go, usePath } from "./hooks";
import { isLevel } from "./learning";
import { ClassPage, ClassesPage, JoinPage } from "./pages/classes";
import { ExplainPage } from "./pages/explain";
import { ExamPage } from "./pages/exam";
import { HomePage } from "./pages/home";
import { LessonPage } from "./pages/lesson";
import { MasteryPage } from "./pages/mastery";
import { ProfilePage } from "./pages/profile";
import { ProgressPage } from "./pages/progress";
import { QuizPage } from "./pages/quiz";
import { SignInPage } from "./pages/signin";
import type { User } from "./types";
import { Link, Waiting } from "./ui";

function Page({ path, user }: { path: string; user: User }) {
  const [, root = "", id = "", part, level, concept] = path.split("/");
  if (root === "") return <HomePage user={user} />;
  if (root === "profile") return <ProfilePage />;
  if (root === "progress") return <ProgressPage />;
  if (root === "join") return <JoinPage user={user} />;
  if (root === "exam" && id) return <ExamPage key={id} id={id} user={user} />;
  if (root === "classes" && id && part === "lesson" && level) {
    return <MasteryPage classId={id} courseId={level} />;
  }
  if (root === "classes") return id ? <ClassPage id={id} /> : <ClassesPage user={user} />;
  if (root === "lesson" && id) {
    if (part === "quiz" && isLevel(level)) {
      return <QuizPage key={path} courseId={id} level={level} conceptId={concept} />;
    }
    if (part === "explain" && isLevel(level) && concept) {
      return <ExplainPage key={path} courseId={id} level={level} conceptId={concept} />;
    }
    if (part === undefined || isLevel(part)) {
      return <LessonPage courseId={id} level={part ?? "data"} user={user} />;
    }
  }
  return (
    <div className="narrow">
      <h1>This page does not exist</h1>
      <p>
        <Link to="/">Go to your lessons</Link>
      </p>
    </div>
  );
}

const MENU = [
  ["/", "Lessons"],
  ["/progress", "Progress"],
  ["/classes", "Classes"],
  ["/profile", "Profile"],
] as const;

export function App() {
  const path = usePath();
  const [user, setUser] = useState<User | null>();

  const load = useCallback(async () => {
    setUser(await api.get<User>("/core/auth/me"));
  }, []);

  useEffect(() => {
    setSignedOutHandler(() => setUser(null));
    refresh()
      .then((signedIn) => (signedIn ? load() : setUser(null)))
      .catch(() => setUser(null));
  }, [load]);

  if (user === undefined) return <Waiting>Opening Prizma</Waiting>;
  if (user === null) return <SignInPage joining={path === "/join"} done={load} />;
  const root = `/${path.split("/")[1]}`;
  return (
    <>
      <a className="skip" href="#main">
        Skip to the content
      </a>
      <header className="bar">
        <Link to="/" className="brand">
          <img src="/prism.svg" alt="" width="30" height="30" />
          Prizma
        </Link>
        <nav aria-label="Main">
          {MENU.map(([to, name]) => (
            <Link
              key={to}
              to={to}
              aria-current={root === to || (to === "/" && root === "/lesson") ? "page" : undefined}
            >
              {name}
            </Link>
          ))}
        </nav>
        <button
          type="button"
          className="quiet"
          onClick={() => void signOut().finally(() => go("/", true))}
        >
          Sign out
        </button>
      </header>
      <main id="main" tabIndex={-1}>
        <Page path={path} user={user} />
      </main>
    </>
  );
}
