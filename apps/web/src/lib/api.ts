/**
 * Client for the Lisan API.
 *
 * The backend runs on the user's own machine by default. Nothing here talks
 * to any third party, and the base URL is configurable so a user who runs the
 * backend elsewhere on their LAN is not locked out.
 */

import type { Job, LearningDocument, SystemInfo } from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_LISAN_API ?? "http://127.0.0.1:8000";

/**
 * An error carrying the backend's remedy text.
 *
 * The API is designed never to return a bare stack trace, so the remedy is
 * almost always present and is the most useful thing to show the user.
 */
export class ApiError extends Error {
  readonly code: string;
  readonly remedy?: string;
  readonly status: number;

  constructor(
    message: string,
    options: { code?: string; remedy?: string; status: number },
  ) {
    super(message);
    this.name = "ApiError";
    this.code = options.code ?? "error";
    this.remedy = options.remedy;
    this.status = options.status;
  }
}

async function toError(response: Response): Promise<ApiError> {
  let message = `Request failed (HTTP ${response.status}).`;
  let code: string | undefined;
  let remedy: string | undefined;

  try {
    const body = await response.json();
    if (body?.error) {
      message = body.error.message ?? message;
      code = body.error.code;
      remedy = body.error.remedy;
    } else if (typeof body?.detail === "string") {
      // FastAPI's own validation errors use `detail`.
      message = body.detail;
    } else if (Array.isArray(body?.detail)) {
      message = body.detail
        .map((d: { msg?: string }) => d.msg)
        .filter(Boolean)
        .join("; ");
    }
  } catch {
    // A non-JSON body means the server itself is broken or absent; the
    // status-derived message above is the best we can do.
  }

  return new ApiError(message, { code, remedy, status: response.status });
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    // fetch only rejects when the network itself failed, which here almost
    // always means the local backend is not running.
    throw new ApiError("Could not reach the Lisan backend.", {
      code: "backend_unreachable",
      remedy: `Start it with:\n    lisan serve\n\nExpected at ${API_BASE}.`,
      status: 0,
    });
  }
  if (!response.ok) throw await toError(response);
  return response.json() as Promise<T>;
}

// -- system -----------------------------------------------------------------

export function getSystem(): Promise<SystemInfo> {
  return request<SystemInfo>("/api/system");
}

// -- jobs -------------------------------------------------------------------

export interface CreateJobInput {
  url?: string;
  text?: string;
  language?: string;
  target_language?: string;
}

export function createJob(input: CreateJobInput): Promise<Job> {
  return request<Job>("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export function uploadJob(
  file: File,
  options: { language?: string; target_language?: string } = {},
): Promise<Job> {
  const form = new FormData();
  form.append("file", file);
  form.append("language", options.language ?? "auto");
  form.append("target_language", options.target_language ?? "en");
  return request<Job>("/api/jobs/upload", { method: "POST", body: form });
}

export function getJob(id: string): Promise<Job> {
  return request<Job>(`/api/jobs/${id}`);
}

export function listJobs(): Promise<{ jobs: Job[] }> {
  return request<{ jobs: Job[] }>("/api/jobs");
}

export function getDocument(id: string): Promise<LearningDocument> {
  return request<LearningDocument>(`/api/jobs/${id}/document`);
}

export async function deleteJob(id: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/jobs/${id}`, {
    method: "DELETE",
  });
  if (!response.ok) throw await toError(response);
}

export function exportUrl(id: string, format: string): string {
  return `${API_BASE}/api/jobs/${id}/export?fmt=${encodeURIComponent(format)}&download=true`;
}

// -- progress ---------------------------------------------------------------

/**
 * Subscribe to a job's progress.
 *
 * Uses `EventSource`, so the browser reconnects on a dropped connection
 * automatically. The returned function unsubscribes.
 *
 * A job that has already finished still emits one event before `done`, so a
 * late subscriber -- someone reloading the page -- sees the outcome rather
 * than an empty stream.
 */
export function subscribeToJob(
  id: string,
  handlers: {
    onProgress: (job: Job) => void;
    onDone?: (job: Job) => void;
    onError?: (message: string) => void;
  },
): () => void {
  const stream = new EventSource(`${API_BASE}/api/jobs/${id}/events`);
  let finished = false;

  const parse = (event: MessageEvent): Job | null => {
    try {
      return JSON.parse(event.data) as Job;
    } catch {
      return null;
    }
  };

  stream.addEventListener("progress", (event) => {
    const job = parse(event as MessageEvent);
    if (job) handlers.onProgress(job);
  });

  stream.addEventListener("done", (event) => {
    const job = parse(event as MessageEvent);
    finished = true;
    if (job) {
      handlers.onProgress(job);
      handlers.onDone?.(job);
    }
    stream.close();
  });

  stream.onerror = () => {
    // EventSource fires onerror on its own reconnect attempts too. Only treat
    // it as a real failure if the job never reached a terminal state,
    // otherwise a normal close after `done` would surface a phantom error.
    if (finished) return;
    if (stream.readyState === EventSource.CLOSED) {
      handlers.onError?.("Lost the connection to the backend.");
    }
  };

  return () => {
    finished = true;
    stream.close();
  };
}
