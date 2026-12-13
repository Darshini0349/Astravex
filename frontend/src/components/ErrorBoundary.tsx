import { Component, type ErrorInfo, type ReactNode } from "react";
import { ErrorBox } from "./ui";

interface Props {
  children: ReactNode;
  fallback?: (error: Error) => ReactNode;
}

/** Keeps a failing view (or a chunk that failed to load) from blanking the whole app. */
export class ErrorBoundary extends Component<Props, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (error) return this.props.fallback ? this.props.fallback(error) : <ErrorBox error={`This view failed: ${error.message}`} onRetry={() => window.location.reload()} />;
    return this.props.children;
  }
}
