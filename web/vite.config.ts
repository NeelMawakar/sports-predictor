import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// A zone behind UTC, where careless date parsing shows the previous day.
if (process.env.VITEST) process.env.TZ = "America/Los_Angeles";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://localhost:4000" },
  },
  test: {
    environment: "jsdom",
    setupFiles: "src/test/setup.ts",
  },
});
