import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { createApp } from "./app.ts";
import { databaseReader } from "./db.ts";

// Both src/ and dist/ sit directly inside server/.
const serverDir = resolve(import.meta.dirname, "..");
const databasePath = resolve(serverDir, process.env.DATABASE_PATH || "../data/predictor.db");
const host = process.env.HOST || "127.0.0.1";
const port = Number(process.env.PORT || 4000);

if (!Number.isInteger(port) || port < 0 || port > 65535) {
  console.error(`PORT must be a number from 0 to 65535, not "${process.env.PORT}"`);
  process.exit(1);
}

const app = createApp({
  readDatabase: databaseReader(databasePath),
  webDir: resolve(serverDir, "../web/dist"),
});

const server = app.listen(port, host, (error) => {
  if (error) {
    console.error(`Cannot listen on ${host}:${port}: ${error.message}`);
    process.exit(1);
  }
  const address = server.address();
  const actualPort = typeof address === "object" && address ? address.port : port;
  console.log(`Listening on http://${host.includes(":") ? `[${host}]` : host}:${actualPort}`);
  console.log(`Database: ${databasePath}${existsSync(databasePath) ? "" : " (not found yet)"}`);
});

// In a container node is PID 1, which ignores these signals unless handled.
for (const signal of ["SIGTERM", "SIGINT"] as const) {
  process.on(signal, () => server.close(() => process.exit(0)));
}
