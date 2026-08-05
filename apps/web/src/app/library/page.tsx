"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { ErrorNotice } from "@/components/SubmitForm";
import { ApiError, deleteJob, listJobs } from "@/lib/api";
import type { Job } from "@/lib/types";

export default function LibraryPage() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    // `active` drops the response if the component unmounted mid-request, so
    // a fast navigation away cannot set state on a dead component.
    let active = true;
    listJobs()
      .then((response) => {
        if (active) setJobs(response.jobs);
      })
      .catch((caught) => {
        if (active && caught instanceof ApiError) setError(caught);
      });
    return () => {
      active = false;
    };
  }, []);

  async function handleDelete(id: string) {
    // Deleting removes the media and the analysis from disk, so it is worth
    // one confirmation.
    if (!window.confirm("Delete this document and its files?")) return;
    try {
      await deleteJob(id);
      setJobs((current) => current?.filter((job) => job.id !== id) ?? null);
    } catch (caught) {
      if (caught instanceof ApiError) setError(caught);
    }
  }

  if (error) return <ErrorNotice error={error} />;
  if (!jobs) return <p className="text-sm text-muted">Loading…</p>;

  if (jobs.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-line px-6 py-12 text-center">
        <p className="text-muted">Nothing here yet.</p>
        <Link
          href="/"
          className="mt-2 inline-block text-sm font-medium text-accent hover:underline"
        >
          Analyze something
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold tracking-tight">Library</h1>
      <ul className="divide-y divide-line rounded-xl border border-line bg-surface">
        {jobs.map((job) => (
          <li key={job.id} className="flex items-center gap-4 px-5 py-3.5">
            <div className="min-w-0 flex-1">
              <Link
                href={`/jobs/${job.id}/`}
                className="block truncate font-medium hover:text-accent"
              >
                {job.title ?? job.source}
              </Link>
              <p className="mt-0.5 truncate text-xs text-muted">
                <StatusLabel job={job} />
                {job.created_at
                  ? ` · ${new Date(job.created_at).toLocaleString()}`
                  : ""}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void handleDelete(job.id)}
              className="shrink-0 text-xs text-muted hover:text-danger"
            >
              Delete
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function StatusLabel({ job }: { job: Job }) {
  if (job.status === "complete") {
    return (
      <span className="text-ok">
        {job.line_count} {job.line_count === 1 ? "line" : "lines"}
      </span>
    );
  }
  if (job.status === "failed") {
    return <span className="text-danger">Failed</span>;
  }
  return (
    <span className="text-accent">
      {job.stage} · {job.percent}%
    </span>
  );
}
