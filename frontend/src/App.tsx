import { lazy, Suspense, type ReactNode } from "react";
import { BrowserRouter, Link, Navigate, Route, Routes, useLocation } from "react-router";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { Loading, PageHeader } from "./components/ui";

// every page is its own chunk; Plotly and Cesium load only with the pages that draw them
const Live = lazy(() => import("./pages/Live"));
const Overview = lazy(() => import("./mission/Overview"));
const Landing = lazy(() => import("./landing/Landing"));
const Alerts = lazy(() => import("./pages/Alerts"));
const HowItWorks = lazy(() => import("./pages/HowItWorks"));
const Events = lazy(() => import("./pages/Events"));
const EventDetail = lazy(() => import("./pages/EventDetail"));
const Predict = lazy(() => import("./pages/Predict"));
const Models = lazy(() => import("./pages/Models"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const OrbitLab = lazy(() => import("./pages/OrbitLab"));
const Reports = lazy(() => import("./pages/Reports"));
const CollisionReportPage = lazy(() => import("./pages/CollisionReportPage"));
const Satellites = lazy(() => import("./pages/Satellites"));
const SatelliteInspector = lazy(() => import("./pages/SatelliteInspector"));

function Page({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  return (
    <ErrorBoundary key={pathname}>
      <Suspense fallback={<Loading />}>{children}</Suspense>
    </ErrorBoundary>
  );
}

function NotFound() {
  return (
    <div>
      <PageHeader title="Page not found" subtitle="This address does not match any view of the dashboard." />
      <Link to="/overview" className="text-sm font-medium underline">
        Go to mission control
      </Link>
    </div>
  );
}

/** Older /dashboard?sat=ID and /?sat=ID links open mission control with that object selected. */
function DashboardRedirect() {
  const { search } = useLocation();
  return <Navigate to={`/overview${search}`} replace />;
}

/** The cinematic intro comes first; it ends by opening mission control (/overview). */
function Home() {
  const { search } = useLocation();
  if (new URLSearchParams(search).has("sat")) return <Navigate to={`/overview${search}`} replace />;
  return <Suspense fallback={<div className="fixed inset-0 bg-black" />}><Landing /></Suspense>;
}

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route index element={<Home />} />
        <Route path="overview" element={<ErrorBoundary><Suspense fallback={<div className="fixed inset-0 bg-[#02060F]" />}><Overview /></Suspense></ErrorBoundary>} />
        <Route path="intro" element={<Navigate to="/" replace />} />
        <Route path="dashboard" element={<DashboardRedirect />} />
        <Route element={<Layout />}>
          <Route path="live" element={<Page><Live /></Page>} />
          <Route path="alerts" element={<Page><Alerts /></Page>} />
          <Route path="reports" element={<Page><Reports /></Page>} />
          <Route path="reports/:pair" element={<Page><CollisionReportPage /></Page>} />
          <Route path="satellites" element={<Page><Satellites /></Page>} />
          <Route path="satellite/:id" element={<Page><SatelliteInspector /></Page>} />
          <Route path="how" element={<Page><HowItWorks /></Page>} />
          {/* reachable from How it works → Advanced and from links; not in the menu */}
          <Route path="events" element={<Page><Events /></Page>} />
          <Route path="events/:id" element={<Page><EventDetail /></Page>} />
          <Route path="predict" element={<Page><Predict /></Page>} />
          <Route path="models" element={<Page><Models /></Page>} />
          <Route path="evaluation" element={<Page><Evaluation /></Page>} />
          <Route path="orbit" element={<Page><OrbitLab /></Page>} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
