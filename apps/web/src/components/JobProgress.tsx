"use client";

import type { Job } from "@/lib/types";

/**
 * Named stages, in pipeline order.
 *
 * Showing the whole list -- with the current one highlighted and finished
 * ones ticked -- tells the user not just that work is happening but how much
 * is left, which a percentage alone does not convey.
 */
/** Keys must match `lisan.pipeline.events.Stage`. */
const MEDIA_STAGES: { key: string; label: string }[] = [
  { key: "fetching", label: "Fetching media" },
  { key: "extracting_audio", label: "Extracting audio" },
  { key: "transcribing", label: "Transcribing" },
];

const ANALYSIS_STAGES: { key: string; label: string }[] = [
  { key: "detecting_language", label: "Detecting language" },
  { key: "normalizing", label: "Normalizing text" },
  { key: "segmenting", label: "Splitting into lines" },
  { key: "tokenizing", label: "Splitting into words" },
  { key: "analyzing", label: "Analyzing morphology" },
  { key: "translating", label: "Translating" },
  { key: "contextualizing", label: "Reading in context" },
  { key: "summarizing", label: "Interpreting the passage" },
  { key: "rendering", label: "Building the document" },
];

function stagesFor(job: Job): { key: string; label: string }[] {
  // Text jobs never download or transcribe media; listing those steps only
  // makes the checklist look stuck on work that will never run.
  if (job.source_kind === "text") return ANALYSIS_STAGES;
  return [...MEDIA_STAGES, ...ANALYSIS_STAGES];
}

function stageIndex(stages: { key: string }[], stage: string): number {
  const found = stages.findIndex((s) => s.key === stage);
  return found === -1 ? -1 : found;
}

export function JobProgress({ job }: { job: Job }) {
  const stages = stagesFor(job);
  const current = stageIndex(stages, job.stage);
  const done = job.status === "complete";
  const failed = job.status === "failed";

  return (
    <section
      aria-label="Progress"
      aria-live="polite"
      aria-busy={!done && !failed}
      className="rounded-xl border border-line bg-surface p-6"
    >
      <div className="mb-1 flex items-baseline justify-between gap-4">
        <p className="font-medium">
          {failed
            ? "Could not finish"
            : done
              ? "Done"
              : (job.message ?? "Working…")}
        </p>
        <p className="tabular-nums text-sm text-muted">{job.percent}%</p>
      </div>

      <div
        className="h-1.5 overflow-hidden rounded-full bg-canvas"
        role="progressbar"
        aria-valuenow={job.percent}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div
          className={[
            "h-full rounded-full transition-[width] duration-500 ease-out",
            failed ? "bg-danger" : done ? "bg-ok" : "bg-accent",
          ].join(" ")}
          style={{ width: `${Math.max(job.percent, 2)}%` }}
        />
      </div>

      <ol className="mt-5 grid gap-1.5 text-sm sm:grid-cols-2">
        {stages.map((stage, index) => {
          const isCurrent = index === current && !done && !failed;
          const isDone = done || (current > index && current !== -1);
          return (
            <li
              key={stage.key}
              className={[
                "flex items-center gap-2",
                isCurrent
                  ? "font-medium text-ink"
                  : isDone
                    ? "text-muted"
                    : "text-muted/55",
              ].join(" ")}
            >
              <span aria-hidden className="w-4 text-center">
                {isDone ? "✓" : isCurrent ? "→" : "·"}
              </span>
              {stage.label}
            </li>
          );
        })}
      </ol>

      {/*
        Stages can degrade without failing -- no LLM still yields a transcript
        with morphology. Saying so is far better than silently omitting a
        section the user was expecting.
      */}
      {job.warnings.length > 0 && (
        <ul className="mt-5 space-y-1 border-t border-line pt-4 text-sm text-warn">
          {job.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
