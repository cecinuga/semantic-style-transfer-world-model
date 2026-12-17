import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development (`npm run dev`) the UI runs on Vite's port and forwards API and
// media requests to a running `trainboard serve` (port 6006 unless TRAINBOARD_API says otherwise).
const api = process.env.TRAINBOARD_API ?? "http://127.0.0.1:6006";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": api, "/runs": api },
  },
  build: { outDir: "dist", sourcemap: false },
});
