import { useEffect, useRef, useState } from "react";
import { api, ApiError, signOut } from "../api";
import { go, useAction, useLoad } from "../hooks";
import { intelligence } from "../learning";
import type { Profile } from "../types";
import { Failure, Link, Problem, Spectrum, Waiting } from "../ui";

const SCALE = ["Not me at all", "Not really", "Somewhat", "Mostly me", "Very much me"];

interface Test {
  items: { id: string; text: string }[];
}

function TestForm({ items, done }: { items: Test["items"]; done: () => void }) {
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [at, setAt] = useState(0);
  const { busy, error, run } = useAction();
  const heading = useRef<HTMLHeadingElement>(null);
  const item = items[at]!;

  const answer = (value: number) => {
    const next = { ...answers, [item.id]: value };
    setAnswers(next);
    if (at + 1 < items.length) setAt(at + 1);
    else void send(next);
  };
  const send = (all: Record<string, number>) =>
    run(async () => {
      await api.post("/core/mi-test", { answers: all });
      done();
    });

  useEffect(() => {
    if (at) heading.current?.focus();
  }, [at]);
  const press = useRef(answer);
  press.current = answer;
  const blocked = useRef(busy);
  blocked.current = busy;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const value = Number(event.key);
      if (value >= 1 && value <= 5 && !event.repeat && !blocked.current) press.current(value);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="test">
      <p id="count" className="eyebrow">
        Statement {at + 1} of {items.length}
      </p>
      <progress value={Object.keys(answers).length} max={items.length} aria-labelledby="count" />
      <h1 ref={heading} tabIndex={-1}>
        {item.text}
      </h1>
      <div className="scale" role="group" aria-label="How much is this you?">
        {SCALE.map((text, i) => (
          <button
            key={text}
            type="button"
            aria-pressed={answers[item.id] === i + 1}
            disabled={busy}
            onClick={() => answer(i + 1)}
          >
            <b>{i + 1}</b>
            {text}
          </button>
        ))}
      </div>
      {error && <Problem>{error}</Problem>}
      <p>
        <button type="button" className="text" disabled={at === 0} onClick={() => setAt(at - 1)}>
          Previous statement
        </button>
      </p>
      <p className="note">You can also press the keys 1 to 5.</p>
    </div>
  );
}

function DeleteAccount() {
  const [asking, setAsking] = useState(false);
  const { busy, error, run } = useAction();
  if (!asking) {
    return (
      <button type="button" className="text danger" onClick={() => setAsking(true)}>
        Delete my account
      </button>
    );
  }
  return (
    <form
      className="sheet"
      onSubmit={(event) => {
        event.preventDefault();
        const password = String(new FormData(event.currentTarget).get("password"));
        void run(async () => {
          await api.remove("/core/users/me", { password });
          await signOut().catch(() => undefined);
          go("/", true);
        });
      }}
    >
      <h2>Delete my account</h2>
      <p>This erases your profile, your lessons, your classes and your results. It is final.</p>
      <label>
        Your password
        <input name="password" type="password" autoComplete="current-password" required />
      </label>
      {error && <Problem>{error}</Problem>}
      <div className="row">
        <button type="submit" className="danger" disabled={busy}>
          Delete everything
        </button>
        <button type="button" className="quiet" onClick={() => setAsking(false)}>
          Keep my account
        </button>
      </div>
    </form>
  );
}

export function ProfilePage() {
  const [testing, setTesting] = useState(false);
  const data = useLoad("mi", async (signal) => {
    const [test, profile] = await Promise.all([
      api.get<Test>("/core/mi-test", signal),
      api.get<Profile>("/core/mi-test/profile", signal).catch((error) => {
        if (error instanceof ApiError && error.status === 404) return null;
        throw error;
      }),
    ]);
    return { test, profile };
  });
  if (data.error) return <Failure error={data.error} retry={data.reload} />;
  if (!data.data) return <Waiting>Loading your profile</Waiting>;
  const { test, profile } = data.data;

  if (testing) {
    return (
      <TestForm
        items={test.items}
        done={() => {
          setTesting(false);
          data.reload();
        }}
      />
    );
  }
  return (
    <div className="narrow">
      {profile ? (
        <>
          <h1>You learn best with {listed(profile.top)}</h1>
          <p className="lead">
            New lessons are written in these three ways. The thicker a ray, the more you recognised
            yourself in its statements.
          </p>
          <Spectrum scores={profile.scores.map((s) => s.score)} gardner play />
          <div className="row">
            <Link to="/" className="button">
              Go to your lessons
            </Link>
            <button type="button" className="quiet" onClick={() => setTesting(true)}>
              Take the test again
            </button>
          </div>
        </>
      ) : (
        <>
          <h1>How do you learn?</h1>
          <p className="lead">
            36 short statements, about four minutes. There are no right answers: say how much each
            one sounds like you.
          </p>
          <button type="button" onClick={() => setTesting(true)}>
            Start the test
          </button>
        </>
      )}
      <p className="note apart">
        The test describes preferences, not ability. Your answers are used only to shape your
        lessons and the average of your class.
      </p>
      <DeleteAccount />
    </div>
  );
}

function listed(ids: string[]): string {
  const names = ids.map((id) => intelligence(id).name.toLowerCase());
  return `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}
