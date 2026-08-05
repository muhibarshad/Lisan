import type { NextConfig } from "next";

/**
 * Static export on purpose: the UI is a local shell that talks to the user's
 * own `lisan serve` process. No Next server is required at runtime; FastAPI
 * mounts `out/` and falls back to the job-page shell for `/jobs/<id>`.
 */
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  // Trailing slashes produce `jobs/index.html`, which is easier for a static
  // file server to resolve when falling back for `/jobs/<id>`.
  trailingSlash: true,
};

export default nextConfig;
