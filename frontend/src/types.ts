export type Level = "data" | "information" | "knowledge" | "wisdom";
export type NextStep = "remediate" | "review" | "advance";
export type Role = "teacher" | "student" | "admin";

export interface User {
  id: string;
  email: string;
  role: Role;
}
export interface Course {
  id: string;
  class_id: string | null;
  title: string;
  status: "queued" | "processing" | "ready" | "failed";
  page_count: number | null;
  top_intelligences: string[];
  groups?: string[][]; // the formats of each class group, in the details of a lesson
  error: string | null;
  created_at: string;
}
export interface Block {
  kind: string;
  heading: string;
  text: string;
  items: string[];
}
export interface Format {
  intelligence: string;
  title: string;
  blocks: Block[];
  source_chunks: number[];
  faithfulness: number | null;
  flagged: boolean;
  draft: boolean; // short version by the local model, replaced when the free AI limit is back
}
export interface SectionRef {
  ord: number;
  heading: string | null;
  page_start: number;
  page_end: number;
}
export interface SectionLevel extends SectionRef {
  formats: Format[];
}
export interface LevelLesson {
  status: "complete" | "ready" | "generating" | "pending";
  intelligences: string[];
  ready_sections: number;
  total_sections: number;
  sections: SectionLevel[];
  waits_until: string | null; // the free AI limit is used up until then
}
export interface Chunk {
  ord: number;
  text: string;
  page_start: number;
  page_end: number;
}
export interface Question {
  id: string;
  concept_id: string;
  concept: string;
  stem: string;
  options: string[];
}
export interface Quiz {
  status: "ready" | "generating" | "failed";
  quiz_id: string | null;
  waits_until: string | null;
  questions: Question[];
}
export interface ConceptMastery {
  concept_id: string;
  concept: string;
  mastery: number;
  next_step: NextStep;
}
export interface Attempt {
  course_id: string;
  score: number;
  total: number;
  answers: { question_id: string; correct: boolean; page: number; explanation: string | null }[];
  concepts: ConceptMastery[];
  level: { level: Level; mastery: number; next_step: NextStep };
  unlocked_level: Level | null;
}
export interface OpenAnswer {
  grade: "wrong" | "partial" | "right";
  reference: string;
  missing: string[]; // words of the answer the learner did without
  page: number;
}
export interface LevelState {
  level: Level;
  unlocked: boolean;
  mastered: boolean;
  mastery: number | null;
  next_step: NextStep | null;
  concepts: ConceptMastery[];
}
export interface Progress {
  course_id: string;
  answered: number;
  correct: number;
  levels: LevelState[];
}
export interface Review {
  course_id: string;
  quiz_id: string;
  concept_id: string;
  concept: string;
  level: Level;
  mastery: number;
  box: number;
  due_at: string;
}
export interface Profile {
  scores: { intelligence: string; score: number }[];
  top: string[];
  updated_at: string;
}
export interface Classroom {
  id: string;
  name: string;
  is_teacher: boolean;
  member_count: number;
  join_code: string | null;
  members?: { id: string; email: string; joined_at: string; has_profile: boolean }[] | null;
}
export interface ClassProfile {
  scores: number[];
  members: number;
  profiles: number;
  groups: { scores: number[]; members: string[] }[];
}
export interface ClassMastery {
  course_id: string;
  title: string;
  concepts: {
    concept_id: string;
    concept: string;
    levels: Partial<Record<Level, { mastery: number; students: number }>>;
  }[];
  students: {
    id: string;
    email: string;
    status: "not_started" | "behind" | "on_track";
    mastery: number | null;
    answered: number;
    last_answer: string | null;
    mastered: Level[];
    weakest: string | null;
  }[];
}
export interface Explanation {
  status: "ready" | "generating" | "failed";
  concept: string;
  level: Level;
  intelligence: string;
  ways: number;
  format: Format | null;
  waits_until: string | null;
}
export interface Exam {
  id: string;
  class_id: string;
  course_id: string;
  title: string;
  levels: Level[];
  status: "draft" | "open" | "submitted" | "closed";
  due_at: string | null;
  total: number;
  score: number | null;
  submissions: number | null; // teacher only
}
export interface ExamQuestion {
  id: string;
  level: Level;
  concept: string;
  stem: string;
  options: string[];
  correct: number | null;
  explanation: string | null;
  page: number | null;
  choice: number | null;
  right: number | null;
}
export interface ExamDetail extends Exam {
  writing: "writing" | "ready" | "failed";
  questions: ExamQuestion[];
  results: { user_id: string; email: string; score: number; submitted_at: string }[] | null;
}
