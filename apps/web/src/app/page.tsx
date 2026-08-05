"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { SubmitForm } from "@/components/SubmitForm";
import { getSystem } from "@/lib/api";
import type { SystemInfo } from "@/lib/types";

/**
 * Client-rendered on purpose.
 *
 * The backend is a process on the user's own machine, reached from their
 * browser. Fetching it during a server render would make the Next server the
 * client instead, which breaks the local-first model and stops the app from
 * being served as a static bundle.
 */
export default function HomePage() {
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [unreachable, setUnreachable] = useState(false);

  useEffect(() => {
    let active = true;
    getSystem()
      .then((info) => {
        if (active) setSystem(info);
      })
      .catch(() => {
        if (active) setUnreachable(true);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="space-y-10">
      <section>
        <h1 className="text-3xl font-semibold tracking-tight">
          Understand what you hear
        </h1>
        <p className="mt-2 max-w-2xl text-muted">
          Turn spoken Arabic into a structured document — line by line, word by
          word, with grammar, roots and meaning kept separate from
          interpretation.
        </p>
      </section>

      {unreachable ? <BackendDown /> : null}

      <SubmitForm system={system} />

      {system ? <Capabilities system={system} /> : null}
    </div>
  );
}

function BackendDown() {
  return (
    <div
      role="alert"
      className="rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-sm"
    >
      <p className="font-medium text-danger">
        The Lisan backend is not running.
      </p>
      <pre className="mt-2 font-mono text-xs text-danger/85">lisan serve</pre>
    </div>
  );
}

/**
 * Provider health, shown up front.
 *
 * A missing language model does not stop a run -- you still get a transcript
 * with morphology and transliteration -- but the user should learn that
 * before waiting through a transcription, not after.
 */
function Capabilities({ system }: { system: SystemInfo }) {
  const degraded = Object.entries(system.providers).filter(
    ([, health]) => !health.available,
  );

  return (
    <section className="space-y-4 border-t border-line pt-8">
      <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-muted">
        <span>Speech: {system.config.transcription_model}</span>
        <span>Model: {system.config.llm_model}</span>
        <span>Device: {system.config.device}</span>
        {system.config.offline ? <span>Offline mode on</span> : null}
      </div>

      {degraded.length > 0 ? (
        <div className="rounded-lg border border-warn/30 bg-warn-soft px-4 py-3 text-sm">
          <p className="font-medium text-warn">Some features are unavailable</p>
          <ul className="mt-1.5 space-y-1 text-xs text-warn/90">
            {degraded.map(([kind, health]) => (
              <li key={kind}>
                <span className="font-medium">{kind}</span>: {health.detail}
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-warn/90">
            You can still run an analysis — anything that depends on a missing
            component is left out rather than guessed.
          </p>
        </div>
      ) : null}

      <p className="text-xs text-muted">
        <Link href="/library/" className="text-accent hover:underline">
          Browse previous documents
        </Link>
      </p>
    </section>
  );
}
