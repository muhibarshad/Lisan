"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { DocumentView } from "@/components/DocumentView";
import { JobProgress } from "@/components/JobProgress";
import { ErrorNotice } from "@/components/SubmitForm";
import { ApiError, getDocument, getJob, subscribeToJob } from "@/lib/api";
import type { Job, LearningDocument } from "@/lib/types";

/**
 * Resolve the job id from the URL.
 *
 * Static export only pre-renders `/jobs/`. Hard refreshes on `/jobs/<id>/`
 * are served the same shell by the API (SPA fallback), so we always read the
 * id from the pathname rather than from build-time params.
 */
function useJobId(fallback: string): string {
  const pathname = usePathname();
  const match = pathname?.match(/^\/jobs\/([^/]+)/);
  return match?.[1] ?? fallback;
}

export function JobClient({ initialId }: { initialId: string }) {
  const id = useJobId(initialId);

  const [job, setJob] = useState<Job | null>(null);
  const [document, setDocument] = useState<LearningDocument | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  // Guards against a double load: the SSE `done` event and the initial fetch
  // can both observe a finished job.
  const loadingDocument = useRef(false);

  const loadDocument = useCallback(async (jobId: string) => {
    if (loadingDocument.current) return;
    loadingDocument.current = true;
    try {
      setDocument(await getDocument(jobId));
    } catch (caught) {
      if (caught instanceof ApiError) setError(caught);
    }
  }, []);

  useEffect(() => {
    if (!id) return;

    // `active` drops late responses after unmount or id change.
    let active = true;

    getJob(id)
      .then((initial) => {
        if (!active) return;
        setJob(initial);
        if (initial.status === "complete") void loadDocument(id);
      })
      .catch((caught) => {
        if (active && caught instanceof ApiError) setError(caught);
      });

    const unsubscribe = subscribeToJob(id, {
      onProgress: (update) => {
        if (active) setJob(update);
      },
      onDone: (finished) => {
        if (active && finished.status === "complete") void loadDocument(id);
      },
      onError: (message) => {
        if (active) {
          setError(
            new ApiError(message, {
              code: "stream_lost",
              remedy: "Reload the page to check the current status.",
              status: 0,
            }),
          );
        }
      },
    });

    return () => {
      active = false;
      unsubscribe();
    };
  }, [id, loadDocument]);

  if (!id) {
    return (
      <p className="text-sm text-muted">
        No job selected.{" "}
        <Link href="/" className="text-accent hover:underline">
          Start a new analysis
        </Link>
      </p>
    );
  }

  if (error && !job) return <ErrorNotice error={error} />;

  if (!job) {
    return <p className="text-sm text-muted">Loading…</p>;
  }

  return (
    <div className="space-y-8">
      {job.status === "failed" ? (
        <FailureNotice job={job} />
      ) : document ? null : (
        <JobProgress job={job} />
      )}

      {document ? <DocumentView document={document} /> : null}

      {error && job ? <ErrorNotice error={error} /> : null}
    </div>
  );
}

/**
 * A failed job explains itself and offers a way forward.
 *
 * The backend attaches a remedy to every expected failure, so this is a
 * concrete instruction rather than "an error occurred".
 */
function FailureNotice({ job }: { job: Job }) {
  return (
    <div className="rounded-xl border border-danger/30 bg-danger-soft p-6">
      <h1 className="font-medium text-danger">
        {job.error?.message ?? "This job could not be completed."}
      </h1>
      {job.error?.remedy ? (
        <pre className="mt-3 whitespace-pre-wrap font-mono text-xs text-danger/85">
          {job.error.remedy}
        </pre>
      ) : null}
      <Link
        href="/"
        className="mt-4 inline-block text-sm font-medium text-accent hover:underline"
      >
        Try something else
      </Link>
    </div>
  );
}
