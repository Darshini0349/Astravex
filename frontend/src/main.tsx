import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./index.css";
import { applyTheme, storedTheme } from "./lib/theme";

// CesiumJS resolves its workers and imagery from this global (vite.config.ts also injects it at build time).
window.CESIUM_BASE_URL = "/cesium/";
applyTheme(storedTheme());

const root = document.getElementById("root");
if (!root) throw new Error("#root element missing from index.html");
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
