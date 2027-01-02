import { existsSync, readFileSync } from "node:fs";
import { Agent } from "node:https";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `make web-dev` talks to the running stack (make up) through Caddy. Caddy signs its certificate
// with its own CA; `make ca` exports it, so the proxy can verify it like any other.
const target = process.env.PRIZMA_URL ?? "https://localhost:8443";
const ca = new URL("../secrets/caddy_root.crt", import.meta.url);
const agent = existsSync(ca) ? new Agent({ ca: readFileSync(ca) }) : undefined;

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": { target, changeOrigin: true, agent } } },
  build: { target: "es2022", chunkSizeWarningLimit: 700 },
});
