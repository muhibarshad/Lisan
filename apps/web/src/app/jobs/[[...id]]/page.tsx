import { JobClient } from "./JobClient";

/**
 * Only `/jobs/` is pre-rendered. Unknown `/jobs/<id>/` URLs are served the
 * same HTML shell by the FastAPI static fallback; the client then reads the
 * id from the pathname.
 */
export function generateStaticParams() {
  return [{ id: [] as string[] }];
}

export default async function JobPage({
  params,
}: {
  params: Promise<{ id?: string[] }>;
}) {
  const { id: segments } = await params;
  const jobId = segments?.[0] ?? "";
  // Remount when the id changes so job/document state cannot leak across jobs.
  return <JobClient key={jobId || "none"} initialId={jobId} />;
}
