"use client";

import Link from "next/link";
import { use, useCallback, useEffect, useRef, useState } from "react";

import { DocumentView } from "@/components/DocumentView";
import { JobProgress } from "@/components/JobProgress";
import { ErrorNotice } from "@/components/SubmitForm";
import { ApiError, getDocument, getJob, subscribeToJob } from "@/lib/api";
import type { Job, LearningDocument } from "@/lib/types";

export default function JobPage({ params }: PageProps<"/jobs/[id]">) {
  const { id } = use(params);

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
    let active = true;

    // Fetch once first, so a page reload on a finished job shows the result
    // immediately rather than waiting for the stream's first tick.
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
