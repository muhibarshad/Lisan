import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Lisan — understand what you hear",
  description:
    "Turn spoken Arabic into a structured, line-by-line, word-by-word learning document. Runs locally on your own machine.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col font-sans">
        <header className="border-b border-line bg-surface">
          <div className="mx-auto flex max-w-5xl items-center gap-4 px-6 py-4">
            <Link href="/" className="flex items-baseline gap-2.5">
              <span className="arabic script text-2xl leading-none">لسان</span>
              <span className="text-lg font-semibold tracking-tight">
                Lisan
              </span>
            </Link>
            <nav className="ml-auto flex items-center gap-5 text-sm">
              <Link href="/" className="text-muted hover:text-ink">
                New
              </Link>
              <Link href="/library/" className="text-muted hover:text-ink">
                Library
              </Link>
            </nav>
          </div>
        </header>

        <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">
          {children}
        </main>

        <footer className="border-t border-line px-6 py-5 text-center text-xs text-muted">
          <p>
            Runs on your machine. Media and transcripts stay local unless you
            configure a remote provider yourself.
          </p>
          <p className="mt-1">
            You are responsible for complying with the source platform&rsquo;s
            terms and with copyright law.
          </p>
        </footer>
      </body>
    </html>
  );
}
