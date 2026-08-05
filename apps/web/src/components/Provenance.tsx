/**
 * Provenance display.
 *
 * The product rule this enforces: a learner must always be able to tell a
 * verified fact from a generated guess. A gloss from the curated lexicon and
 * a gloss invented by a 4B model must not look the same on screen.
 *
 * The visual language is deliberately quiet. Marking *everything* is the same
 * as marking nothing -- a badge on every word is one users learn to ignore --
 * so only model-generated and low-certainty claims are flagged.
 */

import type { Attributed, Evidence, Source } from "@/lib/types";

const SOURCE_LABEL: Record<Source, string> = {
  source: "From the source",
  deterministic: "Rule-based analysis",
  statistical: "Statistical model",
  model: "AI-generated",
  human: "Human-verified",
  unknown: "Unverified",
};

const SOURCE_DETAIL: Record<Source, string> = {
  source: "Taken directly from the audio or text you supplied.",
  deterministic:
    "Derived by the linguistic analyzer from established grammar rules and a curated lexicon.",
  statistical: "Produced by a statistical model such as speech recognition.",
  model:
    "Written by a language model. Plausible, but it can be wrong — verify anything you intend to rely on.",
  human: "Checked by a person.",
  unknown: "The origin of this claim was not recorded.",
};

export function describeEvidence(evidence: Evidence): string {
  const parts = [SOURCE_DETAIL[evidence.source] ?? SOURCE_DETAIL.unknown];
  if (evidence.producer) parts.push(`Producer: ${evidence.producer}`);
  if (evidence.certainty === "uncertain") {
    parts.push("Confidence is low.");
  }
  if (evidence.alternatives.length > 0) {
    parts.push(`Other readings: ${evidence.alternatives.join("; ")}`);
  }
  if (evidence.note) parts.push(evidence.note);
  return parts.join("\n");
}

/** True when this claim should be visually flagged. */
export function needsFlag(evidence: Evidence): boolean {
  return evidence.source === "model" || evidence.certainty === "uncertain";
}

/**
 * A small marker after a value.
 *
 * `~` means generated, `?` means genuinely uncertain. Both carry a tooltip
 * with the full explanation, and a screen-reader label, so the meaning is
 * never carried by a glyph alone.
 */
export function ProvenanceMark({ evidence }: { evidence: Evidence }) {
  if (!needsFlag(evidence)) return null;

  const uncertain = evidence.certainty === "uncertain";
  const glyph = uncertain ? "?" : "~";
  const label = uncertain
    ? "Uncertain — check this"
    : SOURCE_LABEL[evidence.source];

  return (
    <abbr
      title={describeEvidence(evidence)}
      aria-label={label}
      className={[
        "ml-1 cursor-help align-super text-[0.65em] font-medium no-underline",
        uncertain ? "text-warn" : "text-muted",
      ].join(" ")}
    >
      {glyph}
    </abbr>
  );
}

/** A value with its provenance mark, or nothing when the value is absent. */
export function AttributedValue({
  field,
  className,
  fallback = null,
}: {
  field?: Attributed | null;
  className?: string;
  fallback?: React.ReactNode;
}) {
  if (!field || !String(field.value).trim()) return <>{fallback}</>;
  return (
    <span className={className}>
      {String(field.value)}
      <ProvenanceMark evidence={field.evidence} />
    </span>
  );
}

/** A full badge, for section headings where the space is available. */
export function SourceBadge({ evidence }: { evidence: Evidence }) {
  const tone =
    evidence.source === "model"
      ? "bg-warn-soft text-warn"
      : evidence.source === "deterministic" || evidence.source === "source"
        ? "bg-accent-soft text-accent"
        : "bg-canvas text-muted";

  return (
    <span
      title={describeEvidence(evidence)}
      className={`inline-flex shrink-0 items-center rounded px-1.5 py-0.5 text-[0.7rem] font-medium ${tone}`}
    >
      {SOURCE_LABEL[evidence.source]}
    </span>
  );
}

/** The key explaining the marks. Shown once per document, not per word. */
export function ProvenanceLegend() {
  return (
    <div className="rounded-lg border border-line bg-surface px-4 py-3 text-xs text-muted">
      <p className="mb-1.5 font-medium text-ink">How to read this document</p>
      <ul className="space-y-1">
        <li>
          Unmarked text comes from your source or from rule-based grammatical
          analysis.
        </li>
        <li>
          <span className="align-super text-[0.65em] text-muted">~</span>{" "}
          marks AI-generated content — plausible, but worth verifying.
        </li>
        <li>
          <span className="align-super text-[0.65em] text-warn">?</span> marks
          an analysis the system is genuinely unsure about.
        </li>
      </ul>
    </div>
  );
}
