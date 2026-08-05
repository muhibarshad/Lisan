/**
 * Types mirroring the Python domain models in `lisan.domain`.
 *
 * These are hand-written rather than generated because the set is small and
 * stable, and hand-written types can carry the same explanatory comments the
 * Python side does. If the backend schema changes, `schema_version` on the
 * document is the signal.
 */

// -- provenance -------------------------------------------------------------

/**
 * Where a claim came from. This is the backbone of the hallucination control:
 * the UI must never present a generated guess with the same authority as a
 * fact taken from the source or derived by a deterministic analyzer.
 */
export type Source =
  | "source"
  | "deterministic"
  | "statistical"
  | "model"
  | "human"
  | "unknown";

export type Certainty = "certain" | "likely" | "uncertain" | "unknown";

export interface Evidence {
  source: Source;
  certainty: Certainty;
  score?: number | null;
  producer?: string | null;
  note?: string | null;
  alternatives: string[];
}

/** A value paired with where it came from. */
export interface Attributed<T = string> {
  value: T;
  evidence: Evidence;
}

// -- linguistic units -------------------------------------------------------

export interface TimeSpan {
  start: number;
  end: number;
}

export interface Token {
  surface: string;
  normalized: string;
  index: number;
  lemma?: Attributed | null;
  root?: Attributed | null;
  transliteration?: Attributed | null;
  literal_meaning?: Attributed | null;
  contextual_meaning?: Attributed | null;
  part_of_speech?: Attributed | null;
  morphology?: Attributed | null;
  clitics: string[];
  features: Record<string, unknown>;
  span?: TimeSpan | null;
  is_analyzed: boolean;
  /** True when the analysis is ambiguous enough that a learner should check. */
  needs_review: boolean;
}

/**
 * The three translation layers, deliberately kept apart. Collapsing them is
 * what makes ordinary machine translation useless for learning.
 */
export interface Translation {
  literal?: Attributed | null;
  natural?: Attributed | null;
  context?: Attributed | null;
}

export interface Line {
  id: string;
  index: number;
  text: string;
  normalized_text: string;
  tokens: Token[];
  translation: Translation;
  transliteration?: Attributed | null;
  notes: string[];
  span?: TimeSpan | null;
  edited: boolean;
  word_count: number;
}

export interface VocabularyEntry {
  term: string;
  transliteration?: string | null;
  meaning: string;
  part_of_speech?: string | null;
  root?: string | null;
  frequency: number;
  example?: string | null;
}

export interface PassageInsight {
  summary?: Attributed | null;
  overall_meaning?: Attributed | null;
  themes: string[];
  language_notes: string[];
  cultural_notes: string[];
  vocabulary: VocabularyEntry[];
}

export interface LanguageInfo {
  code: string;
  name: string;
  script: string;
  detector?: string | null;
  confidence?: number | null;
}

export interface MediaInfo {
  origin: string;
  title?: string | null;
  uploader?: string | null;
  duration?: number | null;
  source_type: string;
  /** True when the media never left the user's machine. */
  local_only: boolean;
  extra: Record<string, unknown>;
}

export interface PipelineStep {
  name: string;
  provider?: string | null;
  status: "ok" | "degraded" | "failed" | "skipped";
  duration_ms?: number | null;
  detail?: string | null;
}

export interface LearningDocument {
  id: string;
  schema_version: number;
  created_at: string;
  title: string;
  media: MediaInfo;
  language: LanguageInfo;
  target_language: string;
  lines: Line[];
  insight?: PassageInsight | null;
  steps: PipelineStep[];
  warnings: string[];
  line_count: number;
  total_tokens: number;
  review_count?: number | null;
}

// -- jobs -------------------------------------------------------------------

export type JobStatus =
  | "pending"
  | "running"
  | "complete"
  | "failed"
  | "cancelled";

export interface JobError {
  code?: string | null;
  message?: string | null;
  /** Concrete instructions for fixing it. Always show this to the user. */
  remedy?: string | null;
}

export interface Job {
  id: string;
  status: JobStatus;
  source: string;
  source_kind: "url" | "file" | "text";
  title?: string | null;
  language?: string | null;
  target_language: string;
  stage: string;
  progress: number;
  percent: number;
  message?: string | null;
  line_count: number;
  warnings: string[];
  error?: JobError | null;
  created_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

// -- system -----------------------------------------------------------------

export interface ProviderHealth {
  provider: string;
  available: boolean;
  detail?: string | null;
}

export interface SystemInfo {
  version: string;
  formats: string[];
  languages: {
    code: string;
    name: string;
    script: string;
    rtl: boolean;
    needs_transliteration: boolean;
  }[];
  config: {
    transcription_model: string;
    llm_model: string;
    device: string;
    target_language: string;
    max_upload_mb: number;
    offline: boolean;
  };
  providers: Record<string, ProviderHealth>;
}

export const TERMINAL: readonly JobStatus[] = ["complete", "failed", "cancelled"];

export function isTerminal(status: JobStatus): boolean {
  return TERMINAL.includes(status);
}
