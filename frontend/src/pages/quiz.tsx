import { useState } from "react";
import { api, ApiError } from "../api";
import { useAction, useLoad } from "../hooks";
import { ADVANCE_FROM, direction, levelName, OPEN_TEXT, STEP_TEXT } from "../learning";
import type { Attempt, Level, OpenAnswer, Question, Quiz } from "../types";
import { Failure, Link, Mastery, Problem, Waiting, Writing } from "../ui";

function Advice({ result, courseId }: { result: Attempt; courseId: string }) {
  const { level, mastery, next_step: step } = result.level;
  if (result.unlocked_level) {
    return (
      <div className="advice open">
        <p>
          <strong>You are ready for {levelName(result.unlocked_level)}.</strong> You have mastered{" "}
          {levelName(level)}, and its quiz is open.
        </p>
        <Link to={`/lesson/${courseId}/${result.unlocked_level}`} className="button">
          Go to {levelName(result.unlocked_level)}
        </Link>
      </div>
    );
  }
  if (step === "advance") {
    return (
      <div className="advice open">
        <p>
          <strong>You have mastered {levelName(level)}.</strong> Reviews will come back after a few
          days to keep it fresh.
        </p>
      </div>
    );
  }
  const weakest = result.concepts.filter((c) => c.next_step === "remediate").map((c) => c.concept);
  return (
    <div className="advice">
      <p>
        {step === "remediate" ? (
          <>
            <strong>Read the lesson again before the next try.</strong>
            {weakest.length > 0 && ` Start with ${weakest.join(", ")}.`}
          </>
        ) : (
          <>
            <strong>Close.</strong> The mark is at {Math.round(ADVANCE_FROM * 100)}%, you are at{" "}
            {Math.round(mastery * 100)}%. Another round without mistakes should do it.
          </>
        )}
      </p>
    </div>
  );
}

export function QuizPage({
  courseId,
  level,
  conceptId,
}: {
  courseId: string;
  level: Level;
  conceptId?: string;
}) {
  const [choices, setChoices] = useState<Record<string, number>>({});
  const [result, setResult] = useState<Attempt>();
  const { busy, error, run } = useAction();
  const quiz = useLoad(
    `quiz ${courseId} ${level}`,
    (signal) => api.get<Quiz>(`/content/courses/${courseId}/quizzes/${level}`, signal),
    (q) => (q.status === "generating" ? 2000 : null),
    `/content/courses/${courseId}/events`,
  );
  const back = <Link to={`/lesson/${courseId}/${level}`}>Back to the lesson</Link>;

  if (quiz.error instanceof ApiError && quiz.error.status === 403) {
    return (
      <div className="narrow">
        <h1>You are not ready for this quiz yet</h1>
        <p>It opens when you have passed the quizzes of the levels before {levelName(level)}.</p>
        <p>{back}</p>
      </div>
    );
  }
  if (quiz.error && !quiz.data) return <Failure error={quiz.error} retry={quiz.reload} />;
  if (!quiz.data) return <Waiting>Opening the quiz</Waiting>;
  if (quiz.data.status === "generating") {
    return (
      <div className="narrow">
        <Writing until={quiz.data.waits_until}>
          Writing your {levelName(level)} quiz from the PDF
        </Writing>
        <p>{back}</p>
      </div>
    );
  }
  if (quiz.data.status === "failed") {
    return (
      <div className="narrow">
        <Problem>The quiz could not be written. Try again in five minutes.</Problem>
        <p>{back}</p>
      </div>
    );
  }

  const questions = quiz.data.questions.filter((q) => !conceptId || q.concept_id === conceptId);
  const missing = questions.filter((q) => choices[q.id] === undefined).length;
  const submit = () =>
    run(async () => {
      const made = await api.post<Attempt>("/core/attempts", {
        quiz_id: quiz.data!.quiz_id,
        mode: conceptId ? "review" : "quiz",
        answers: questions.map((q) => ({ question_id: q.id, choice: choices[q.id] })),
      });
      setResult(made);
      window.scrollTo(0, 0);
    });
  const again = () => {
    setChoices({});
    setResult(undefined);
    window.scrollTo(0, 0);
  };

  return (
    <form
      className="quiz"
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      <p>{back}</p>
      <h1>
        {result
          ? `${result.score} of ${result.total} right`
          : conceptId && questions[0]
            ? `Review: ${questions[0].concept}`
            : `${levelName(level)} quiz`}
      </h1>
      {result && (
        <section aria-live="polite">
          <Mastery value={result.level.mastery} label={levelName(level)} />
          <Advice result={result} courseId={courseId} />
          <ul className="concepts">
            {result.concepts.map((c) => (
              <li key={c.concept_id}>
                <span>{c.concept}</span>
                <Mastery value={c.mastery} label={c.concept} />
                <em className={c.next_step}>{STEP_TEXT[c.next_step]}</em>
                {c.next_step === "remediate" && (
                  <Link to={`/lesson/${courseId}/explain/${level}/${c.concept_id}`}>
                    Explain it another way
                  </Link>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}
      <ol className="questions">
        {questions.map((q) => (
          <QuestionItem
            key={q.id}
            quizId={quiz.data!.quiz_id!}
            question={q}
            choice={choices[q.id]}
            answer={result?.answers.find((a) => a.question_id === q.id)}
            choose={(n) => setChoices((old) => ({ ...old, [q.id]: n }))}
          />
        ))}
      </ol>
      {error && <Problem>{error}</Problem>}
      {result ? (
        <button type="button" onClick={again}>
          Try again
        </button>
      ) : (
        <div className="row">
          <button type="submit" disabled={busy || missing > 0}>
            {busy ? "Checking" : "Check my answers"}
          </button>
          {missing > 0 && (
            <span className="note">
              {missing} {missing === 1 ? "question" : "questions"} left
            </span>
          )}
        </div>
      )}
    </form>
  );
}

/** Practice only: an estimate next to the answer itself, never a mark. */
function OwnWords({ quizId, question }: { quizId: string; question: Question }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [found, setFound] = useState<OpenAnswer>();
  const { busy, error, run } = useAction();
  if (!open) {
    return (
      <button type="button" className="quiet" onClick={() => setOpen(true)}>
        Say it in your own words
      </button>
    );
  }
  const check = () =>
    run(async () => {
      setFound(
        await api.post<OpenAnswer>("/core/open-answers", {
          quiz_id: quizId,
          question_id: question.id,
          answer: text,
        }),
      );
    });
  return (
    <div className="own-words">
      <label>
        Your own words
        <textarea
          rows={3}
          maxLength={1500}
          autoFocus
          dir="auto"
          value={text}
          onChange={(event) => {
            setText(event.target.value);
            setFound(undefined);
          }}
        />
      </label>
      <button type="button" disabled={busy || !text.trim()} onClick={() => void check()}>
        {busy ? "Reading" : "Compare with the answer"}
      </button>
      {error && <Problem>{error}</Problem>}
      {found && (
        <div aria-live="polite" className="verdict">
          <p>
            <strong className={found.grade}>{OPEN_TEXT[found.grade]}</strong> This is an estimate
            and does not count: compare it with the answer above.
          </p>
          {found.grade !== "right" && found.missing.length > 0 && (
            <p>You did not mention: {found.missing.join(", ")}.</p>
          )}
        </div>
      )}
    </div>
  );
}

function QuestionItem({
  quizId,
  question,
  choice,
  answer,
  choose,
}: {
  quizId: string;
  question: Question;
  choice: number | undefined;
  answer: Attempt["answers"][number] | undefined;
  choose: (n: number) => void;
}) {
  return (
    <li className={answer ? (answer.correct ? "right" : "wrong") : undefined}>
      <fieldset disabled={answer !== undefined} dir={direction(question.stem)}>
        <legend>{question.stem}</legend>
        {question.options.map((option, n) => (
          <label key={n}>
            <input
              type="radio"
              name={question.id}
              checked={choice === n}
              onChange={() => choose(n)}
            />
            <span>{option}</span>
          </label>
        ))}
      </fieldset>
      {answer && (
        <p className="verdict">
          {answer.correct ? (
            <>
              <strong>Right.</strong> {answer.explanation}
            </>
          ) : (
            <>
              <strong>Not this one.</strong> Read page {answer.page} of your PDF again.
            </>
          )}
        </p>
      )}
      {answer?.correct && <OwnWords quizId={quizId} question={question} />}
    </li>
  );
}
