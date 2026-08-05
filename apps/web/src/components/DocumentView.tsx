"use client";

import { useState } from "react";

import { exportUrl } from "@/lib/api";
import type { LearningDocument, Line, Token } from "@/lib/types";
import {
  AttributedValue,
  ProvenanceLegend,
  ProvenanceMark,
  needsFlag,
} from "./Provenance";

/**
 * Renders a learning document.
 *
 * Two rules drive the layout:
 *
 * 1. The three translation layers stay visually separate. Literal, natural
 *    and context answer different questions, and merging them is what makes
 *    ordinary translation useless for learning.
 * 2. Source script is always large and isolated, so diacritics are legible
 *    and bidirectional text never reorders around the English.
 */
export function DocumentView({ document }: { document: LearningDocument }) {
  return (
    <article className="space-y-8">
      <DocumentHeader document={document} />

      {document.warnings.length > 0 && (
        <div className="rounded-lg border border-warn/30 bg-warn-soft px-4 py-3 text-sm text-warn">
          <p className="mb-1 font-medium">Some steps did not complete</p>
          <ul className="list-inside list-disc space-y-0.5">
            {document.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <ProvenanceLegend />

      <section className="space-y-6">
        {document.lines.map((line) => (
          <LineCard key={line.id} line={line} rtl={isRtl(document)} />
        ))}
      </section>

      {document.insight && <InsightSection document={document} />}
    </article>
  );
}

function isRtl(document: LearningDocument): boolean {
  return ["arabic", "hebrew", "syriac", "thaana"].includes(
    document.language.script,
  );
}

// -- header -----------------------------------------------------------------

function DocumentHeader({ document }: { document: LearningDocument }) {
  const facts = [
    document.language.name,
    `${document.line_count} ${document.line_count === 1 ? "line" : "lines"}`,
    `${document.total_tokens} words`,
  ];

  return (
    <header className="border-b border-line pb-6">
      <h1 className="text-2xl font-semibold tracking-tight">
        {document.title}
      </h1>
      <p className="mt-1.5 text-sm text-muted">{facts.join(" · ")}</p>

      <div className="mt-4 flex flex-wrap gap-2">
        {["markdown", "html", "json", "anki", "srt"].map((format) => (
          <a
            key={format}
            href={exportUrl(document.id, format)}
            className="rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted transition hover:border-accent hover:text-accent"
          >
            {format.toUpperCase()}
          </a>
        ))}
      </div>
    </header>
  );
}

// -- lines ------------------------------------------------------------------

function LineCard({ line, rtl }: { line: Line; rtl: boolean }) {
  const [showWords, setShowWords] = useState(true);
  const analysable = line.tokens.filter((t) => hasAnalysis(t));

  return (
    <section className="rounded-xl border border-line bg-surface p-6">
      <p
        className="arabic script"
        dir={rtl ? "rtl" : "ltr"}
        lang={rtl ? "ar" : undefined}
      >
        {line.text}
      </p>

      {line.transliteration && (
        <p className="mt-2 text-sm italic text-muted">
          <AttributedValue field={line.transliteration} />
        </p>
      )}

      <TranslationLayers line={line} />

      {analysable.length > 0 && (
        <div className="mt-5 border-t border-line pt-4">
          <button
            type="button"
            onClick={() => setShowWords((open) => !open)}
            aria-expanded={showWords}
            className="text-sm font-medium text-accent hover:underline"
          >
            {showWords ? "Hide" : "Show"} word-by-word ({analysable.length})
          </button>
          {showWords && <WordTable tokens={analysable} rtl={rtl} />}
        </div>
      )}

      {line.notes.length > 0 && (
        <ul className="mt-4 space-y-1 border-t border-line pt-4 text-sm text-muted">
          {line.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

function hasAnalysis(token: Token): boolean {
  return Boolean(
    token.literal_meaning ??
      token.contextual_meaning ??
      token.morphology ??
      token.root,
  );
}

/**
 * The three layers, labelled and stacked.
 *
 * The labels are not decoration: without them a learner cannot tell that
 * "increase me in knowledge" and "grant me more knowledge" differ by
 * intent rather than by accuracy.
 */
function TranslationLayers({ line }: { line: Line }) {
  const layers = [
    {
      key: "literal",
      label: "Literal",
      hint: "Follows the original word order and structure.",
      field: line.translation.literal,
    },
    {
      key: "natural",
      label: "Natural",
      hint: "How it would normally be said in the target language.",
      field: line.translation.natural,
    },
    {
      key: "context",
      label: "In context",
      hint: "What the speaker means — the mafhoom.",
      field: line.translation.context,
    },
  ].filter((layer) => layer.field?.value);

  if (layers.length === 0) return null;

  return (
    <dl className="mt-4 space-y-2.5">
      {layers.map((layer) => (
        <div key={layer.key} className="sm:flex sm:gap-4">
          <dt
            title={layer.hint}
            className="w-24 shrink-0 cursor-help text-xs font-medium uppercase tracking-wide text-muted"
          >
            {layer.label}
          </dt>
          <dd className="text-[0.95rem] leading-relaxed">
            <AttributedValue field={layer.field} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

// -- word table -------------------------------------------------------------

function WordTable({ tokens, rtl }: { tokens: Token[]; rtl: boolean }) {
  // Only render columns that actually carry data. A table of empty cells
  // suggests the analysis failed when it simply had nothing to add.
  const hasRoot = tokens.some((t) => t.root);
  const hasGrammar = tokens.some((t) => t.morphology ?? t.part_of_speech);

  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-muted">
            <th scope="col" className="py-2 pr-4 font-medium">
              Word
            </th>
            <th scope="col" className="py-2 pr-4 font-medium">
              Sound
            </th>
            <th scope="col" className="py-2 pr-4 font-medium">
              Meaning
            </th>
            {hasRoot && (
              <th scope="col" className="py-2 pr-4 font-medium">
                Root
              </th>
            )}
            {hasGrammar && (
              <th scope="col" className="py-2 font-medium">
                Grammar
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {tokens.map((token) => (
            <tr
              key={token.index}
              className={[
                "border-b border-line/60 align-top last:border-0",
                token.needs_review ? "bg-warn-soft/40" : "",
              ].join(" ")}
            >
              <td className="py-2.5 pr-4">
                <span
                  className="arabic script text-xl"
                  dir={rtl ? "rtl" : "ltr"}
                  lang={rtl ? "ar" : undefined}
                >
                  {token.surface}
                </span>
              </td>
              <td className="py-2.5 pr-4 italic text-muted">
                <AttributedValue field={token.transliteration} fallback="—" />
              </td>
              <td className="py-2.5 pr-4">
                <MeaningCell token={token} />
              </td>
              {hasRoot && (
                <td className="py-2.5 pr-4">
                  {token.root ? (
                    <span
                      className="script font-mono text-xs"
                      dir={rtl ? "rtl" : "ltr"}
                    >
                      {String(token.root.value)}
                      <ProvenanceMark evidence={token.root.evidence} />
                    </span>
                  ) : (
                    <span className="text-muted">—</span>
                  )}
                </td>
              )}
              {hasGrammar && (
                <td className="py-2.5 text-xs text-muted">
                  <AttributedValue
                    field={token.morphology ?? token.part_of_speech}
                    fallback="—"
                  />
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Meaning, showing both senses when they differ.
 *
 * The contextual meaning leads because it is what the word means *here*, but
 * the dictionary sense is kept alongside it -- that pairing is precisely what
 * teaches how a word shifts in use.
 */
function MeaningCell({ token }: { token: Token }) {
  const literal = token.literal_meaning;
  const contextual = token.contextual_meaning;

  if (contextual?.value && literal?.value && contextual.value !== literal.value) {
    return (
      <>
        <AttributedValue field={contextual} />
        <span className="block text-xs text-muted">
          lit. {String(literal.value)}
          {needsFlag(literal.evidence) && (
            <ProvenanceMark evidence={literal.evidence} />
          )}
        </span>
      </>
    );
  }

  return <AttributedValue field={contextual ?? literal} fallback="—" />;
}

// -- passage insight --------------------------------------------------------

function InsightSection({ document }: { document: LearningDocument }) {
  const insight = document.insight;
  if (!insight) return null;

  const lists = [
    { key: "themes", label: "Themes", items: insight.themes },
    {
      key: "language_notes",
      label: "Language notes",
      items: insight.language_notes,
    },
    {
      key: "cultural_notes",
      label: "Background",
      items: insight.cultural_notes,
    },
  ].filter((entry) => entry.items.length > 0);

  const hasBody =
    insight.summary ?? insight.overall_meaning ?? lists.length > 0;
  if (!hasBody && insight.vocabulary.length === 0) return null;

  return (
    <section className="space-y-5 rounded-xl border border-line bg-surface p-6">
      <h2 className="text-lg font-semibold tracking-tight">The passage</h2>

      {insight.summary && (
        <div>
          <h3 className="mb-1 text-xs font-medium uppercase tracking-wide text-muted">
            Summary
          </h3>
          <p className="leading-relaxed">
            <AttributedValue field={insight.summary} />
          </p>
        </div>
      )}

      {insight.overall_meaning && (
        <div>
          <h3 className="mb-1 text-xs font-medium uppercase tracking-wide text-muted">
            Overall meaning
          </h3>
          <p className="leading-relaxed">
            <AttributedValue field={insight.overall_meaning} />
          </p>
        </div>
      )}

      {lists.map((entry) => (
        <div key={entry.key}>
          <h3 className="mb-1 text-xs font-medium uppercase tracking-wide text-muted">
            {entry.label}
          </h3>
          <ul className="list-inside list-disc space-y-1 leading-relaxed">
            {entry.items.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ))}

      {insight.vocabulary.length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted">
            Vocabulary
          </h3>
          <ul className="grid gap-2 sm:grid-cols-2">
            {insight.vocabulary.map((entry) => (
              <li
                key={entry.term}
                className="flex items-baseline gap-2 rounded-md border border-line px-3 py-2"
              >
                <span className="arabic script text-lg" dir="rtl">
                  {entry.term}
                </span>
                <span className="text-sm">
                  {entry.meaning}
                  {entry.transliteration && (
                    <span className="ml-1.5 text-xs italic text-muted">
                      {entry.transliteration}
                    </span>
                  )}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
