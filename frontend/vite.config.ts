import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";

// CesiumJS loads workers, widgets and imagery at runtime: copy them next to the app (no Cesium ion token needed,
// the globe uses the Natural Earth II imagery bundled with Cesium).
const cesiumSource = "node_modules/cesium/Build/Cesium";
const cesiumBase = "cesium";

export default defineConfig({
  define: { CESIUM_BASE_URL: JSON.stringify(`/${cesiumBase}/`) },
  plugins: [
    react(),
    tailwindcss(),
    viteStaticCopy({
      // stripBase drops node_modules/cesium/Build/Cesium, so files are served at /cesium/Assets/..., /cesium/Workers/...
      targets: ["ThirdParty", "Workers", "Assets", "Widgets"].map((dir) => ({
        src: `${cesiumSource}/${dir}`,
        dest: cesiumBase,
        rename: { stripBase: cesiumSource.split("/").length },
      })),
    }),
  ],
  server: {
    port: 5173,
    proxy: { "/api": { target: process.env.SW5_API_URL ?? "http://127.0.0.1:8000", changeOrigin: true } },
  },
  build: { chunkSizeWarningLimit: 6000 },
});
