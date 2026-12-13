// How it works: the story in one screen; every technical detail sits in collapsed "Advanced" sections below.
import { lazy, Suspense, useState, type ReactNode } from "react";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { Card, Loading, Notice, PageHeader } from "../components/ui";

const Models = lazy(() => import("./Models"));
const Events = lazy(() => import("./Events"));
const Predict = lazy(() => import("./Predict"));
const OrbitLab = lazy(() => import("./OrbitLab"));

const STEPS = [
  { title: "Data", body: "ESA's 199,082 real collision warnings (2015–2019) to learn from, plus live Space-Track orbits of every tracked object." },
  { title: "Model", body: "LightGBM forecasts the final risk with a 90% range and the reasons behind it." },
  { title: "Result", body: "Each close approach gets Manoeuvre, Review or No manoeuvre, and alerts go out for the dangerous ones." },
];

const BARS = [
  { name: "ASTRAVEX (SW-5)", caught: 184, missed: 32 },
  { name: "ESA's rule", caught: 162, missed: 54 },
];

const REASONS = [
  ["Latest risk", "the most recent collision probability in the warnings"],
  ["Other object's orbit shape", "how stretched the other object's orbit is"],
  ["Orbit uncertainty", "how unsure the tracking is about the other object's motion"],
  ["Risk trend", "whether the risk has been rising or falling"],
  ["Position uncertainty shape", "how the satellite's position errors line up"],
];

function Advanced({ title, children }: { title: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="panel px-5 py-3" onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary className="cursor-pointer text-sm font-semibold">{title}</summary>
      {open && (
        <div className="mt-4">
          <ErrorBoundary fallback={(e) => <Notice tone="warning" title="Could not load">{e.message}</Notice>}>
            <Suspense fallback={<Loading />}>{children}</Suspense>
          </ErrorBoundary>
        </div>
      )}
    </details>
  );
}

export default function HowItWorks() {
  return (
    <div>
      <PageHeader title="How it works" subtitle="Learn from real ESA warnings, then watch the live sky." />

      <ol className="grid gap-4 md:grid-cols-[1fr_auto_1fr_auto_1fr] md:items-stretch">
        {STEPS.map((s, i) => (
          <li key={s.title} className="contents">
            {i > 0 && <span className="hidden self-center text-2xl text-ink-2 md:block" aria-hidden="true">→</span>}
            <Card>
              <p className="text-xs font-semibold uppercase tracking-[0.1em] text-[color:var(--series-1)]">{i + 1}. {s.title}</p>
              <p className="mt-2 text-sm">{s.body}</p>
            </Card>
          </li>
        ))}
      </ol>

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="text-base font-semibold">Results on ESA history</h2>
          <p className="mt-2 text-lg leading-snug">
            Caught <strong>184 of 216</strong> dangerous events vs <strong>162</strong> for ESA's rule; sends <strong>8%</strong> of events to a human; <strong>zero</strong> false manoeuvres.
          </p>
          <p className="mt-3 text-sm text-ink-2">We also tested deep learning (GRU, LSTM, TCN); it performed worse, so we kept LightGBM.</p>
        </Card>
        <Card>
          <h2 className="text-base font-semibold">Dangerous events caught (of 216)</h2>
          <div className="mt-4 flex flex-col gap-4" role="img" aria-label="ASTRAVEX caught 184 and missed 32; ESA's rule caught 162 and missed 54">
            {BARS.map((b) => (
              <div key={b.name}>
                <div className="mb-1 flex justify-between text-sm"><span className="font-medium">{b.name}</span><span className="tabular text-ink-2">{b.caught} caught · {b.missed} missed</span></div>
                <div className="flex h-6 overflow-hidden rounded-md">
                  <div style={{ width: `${(b.caught / 216) * 100}%`, background: "var(--status-good)" }} />
                  <div style={{ width: `${(b.missed / 216) * 100}%`, background: "var(--status-critical)" }} />
                </div>
              </div>
            ))}
            <p className="flex gap-4 text-xs text-ink-2">
              <span><span className="mr-1 inline-block size-2 rounded-full" style={{ background: "var(--status-good)" }} />caught</span>
              <span><span className="mr-1 inline-block size-2 rounded-full" style={{ background: "var(--status-critical)" }} />missed</span>
            </p>
          </div>
        </Card>
      </div>

      <Card className="mt-6">
        <h2 className="text-base font-semibold">Top 5 things the model looks at</h2>
        <ol className="mt-3 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-5">
          {REASONS.map(([name, what], i) => (
            <li key={name} className="rounded-lg border border-line px-3 py-2">
              <span className="font-semibold">{i + 1}. {name}</span>
              <span className="block text-xs text-ink-2">{what}</span>
            </li>
          ))}
        </ol>
      </Card>

      <h2 className="mt-10 mb-3 text-lg font-semibold">Advanced / technical details</h2>
      <div className="flex flex-col gap-3">
        <Advanced title="Model internals: decision rules, bridge model, metrics, versions, feature importance"><Models /></Advanced>
        <Advanced title="ESA events: browse all 15,321 historical events"><Events /></Advanced>
        <Advanced title="Predict: score your own CDM history"><Predict /></Advanced>
        <Advanced title="Pair screening: two TLEs with SGP4"><OrbitLab toolOnly /></Advanced>
      </div>
    </div>
  );
}
