"use client";

import { useState } from "react";

import { ApiError, createJob, uploadJob } from "@/lib/api";
import type { SystemInfo } from "@/lib/types";

type Mode = "url" | "file" | "text";

const MODES: { key: Mode; label: string; hint: string }[] = [
  { key: "url", label: "Link", hint: "A page containing audio or video." },
  { key: "file", label: "File", hint: "Audio or video from this computer." },
  { key: "text", label: "Text", hint: "Text you already have." },
];

export function SubmitForm({ system }: { system: SystemInfo | null }) {
  const [mode, setMode] = useState<Mode>("url");
  const [url, setUrl] = useState("");
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [language, setLanguage] = useState("auto");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);

  const offline = system?.config.offline ?? false;
  const canSubmit =
    !submitting &&
    ((mode === "url" && url.trim().length > 0 && !offline) ||
      (mode === "text" && text.trim().length > 0) ||
      (mode === "file" && file !== null));

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!canSubmit) return;

    setSubmitting(true);
    setError(null);
    try {
      const job =
        mode === "file" && file
          ? await uploadJob(file, { language })
          : await createJob(
              mode === "url"
                ? { url: url.trim(), language }
                : { text: text.trim(), language },
            );
      // Full navigation so a static export (and the API SPA fallback) resolve
      // `/jobs/<id>/` without relying on Next client routing for unknown ids.
      // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- unknown job ids are not pre-rendered
      window.location.assign(`/jobs/${job.id}/`);
    } catch (caught) {
      setError(
        caught instanceof ApiError
          ? caught
          : new ApiError("Something went wrong.", { status: 0 }),
      );
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-5">
      <div
        role="tablist"
        aria-label="Input type"
        className="inline-flex rounded-lg border border-line bg-surface p-0.5"
      >
        {MODES.map((entry) => (
          <button
            key={entry.key}
            type="button"
            role="tab"
            aria-selected={mode === entry.key}
            title={entry.hint}
            onClick={() => {
              setMode(entry.key);
              setError(null);
            }}
            className={[
              "rounded-md px-3.5 py-1.5 text-sm font-medium transition",
              mode === entry.key
                ? "bg-accent-soft text-accent"
                : "text-muted hover:text-ink",
            ].join(" ")}
          >
            {entry.label}
          </button>
        ))}
      </div>

      {mode === "url" ? (
        <div>
          <input
            type="url"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            placeholder="https://…"
            disabled={offline}
            className="w-full rounded-lg border border-line bg-surface px-3.5 py-2.5 outline-none focus:border-accent disabled:opacity-50"
          />
          <p className="mt-2 text-xs text-muted">
            The media is downloaded to your machine and processed there. You
            are responsible for complying with the source&rsquo;s terms and
            with copyright law.
          </p>
          {offline ? (
            <p className="mt-1.5 text-xs text-warn">
              Offline mode is on, so downloads are disabled. Use a file or
              text instead.
            </p>
          ) : null}
        </div>
      ) : null}

      {mode === "file" ? (
        <div>
          <input
            type="file"
            accept="audio/*,video/*"
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            className="w-full rounded-lg border border-line bg-surface px-3.5 py-2.5 text-sm file:mr-3 file:rounded file:border-0 file:bg-accent-soft file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-accent"
          />
          <p className="mt-2 text-xs text-muted">
            Stays on this machine. Up to {system?.config.max_upload_mb ?? 500}{" "}
            MB.
          </p>
        </div>
      ) : null}

      {mode === "text" ? (
        <div>
          <textarea
            value={text}
            onChange={(event) => setText(event.target.value)}
            rows={4}
            dir="auto"
            placeholder="وَقُل رَّبِّ زِدْنِي عِلْمًا"
            className="script w-full resize-y rounded-lg border border-line bg-surface px-3.5 py-2.5 text-lg outline-none focus:border-accent"
          />
          <p className="mt-2 text-xs text-muted">
            Skips transcription and analyzes the text directly.
          </p>
        </div>
      ) : null}

      <div className="flex flex-wrap items-center gap-3">
        <label className="text-sm text-muted">
          Language{" "}
          <select
            value={language}
            onChange={(event) => setLanguage(event.target.value)}
            className="ml-1 rounded-md border border-line bg-surface px-2 py-1.5 text-sm text-ink outline-none focus:border-accent"
          >
            <option value="auto">Detect</option>
            {system?.languages.map((entry) => (
              <option key={entry.code} value={entry.code}>
                {entry.name}
              </option>
            ))}
          </select>
        </label>

        <button
          type="submit"
          disabled={!canSubmit}
          className="ml-auto rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white transition enabled:hover:opacity-90 disabled:opacity-40"
        >
          {submitting ? "Starting…" : "Analyze"}
        </button>
      </div>

      {error ? <ErrorNotice error={error} /> : null}
    </form>
  );
}

/**
 * Errors always show the backend's remedy.
 *
 * The API is built never to return a bare traceback, so there is almost
 * always a concrete instruction to pass on -- which is the difference
 * between a dead end and a fixable problem.
 */
export function ErrorNotice({ error }: { error: ApiError }) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-sm"
    >
      <p className="font-medium text-danger">{error.message}</p>
      {error.remedy ? (
        <pre className="mt-2 whitespace-pre-wrap font-mono text-xs text-danger/85">
          {error.remedy}
        </pre>
      ) : null}
    </div>
  );
}
