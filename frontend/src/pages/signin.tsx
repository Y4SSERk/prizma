import { useState } from "react";
import { api, signIn } from "../api";
import { useAction } from "../hooks";
import { Problem, Spectrum } from "../ui";

export function SignInPage({ joining, done }: { joining: boolean; done: () => Promise<void> }) {
  const [creating, setCreating] = useState(joining);
  const [role, setRole] = useState<"student" | "teacher">("student");
  const { busy, error, run } = useAction();

  const submit = (form: FormData) =>
    run(async () => {
      const email = String(form.get("email")).trim();
      const password = String(form.get("password"));
      if (creating) await api.post("/core/auth/register", { email, password, role });
      await signIn(email, password);
      await done();
    });

  return (
    <div className="welcome">
      <div className="pitch">
        <p className="brand">
          <img src="/prism.svg" alt="" width="30" height="30" />
          Prizma
        </p>
        <p className="eyebrow">Adaptive learning platform</p>
        <h1>
          One lesson.
          <br />
          Nine minds.
        </h1>
        <p className="lead">
          Upload a course PDF. Prizma finds how you learn best, then rewrites each section for your
          three strongest intelligences.
        </p>
        <Spectrum play />
      </div>
      <form
        className="sheet"
        onSubmit={(event) => {
          event.preventDefault();
          void submit(new FormData(event.currentTarget));
        }}
      >
        <h2>{creating ? "Create your account" : "Sign in"}</h2>
        {joining && <p>You need a student account to join the class.</p>}
        {creating && (
          <fieldset className="choice">
            <legend>I am a</legend>
            {(["student", "teacher"] as const).map((value) => (
              <label key={value}>
                <input
                  type="radio"
                  name="role"
                  checked={role === value}
                  onChange={() => setRole(value)}
                />
                <span>{value === "student" ? "Student" : "Teacher"}</span>
              </label>
            ))}
          </fieldset>
        )}
        <label>
          Email
          <input name="email" type="email" autoComplete="email" required />
        </label>
        <label>
          Password
          <input
            name="password"
            type="password"
            autoComplete={creating ? "new-password" : "current-password"}
            minLength={creating ? 10 : 1}
            maxLength={128}
            required
          />
          {creating && <small>At least 10 characters.</small>}
        </label>
        {error && <Problem>{error}</Problem>}
        <button type="submit" disabled={busy}>
          {creating ? "Create account" : "Sign in"}
        </button>
        <button type="button" className="text" onClick={() => setCreating(!creating)}>
          {creating ? "I already have an account" : "Create an account"}
        </button>
      </form>
    </div>
  );
}
