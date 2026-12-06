import { closeSync, fstatSync, openSync, readFileSync, statSync, type BigIntStats } from "node:fs";
import { DatabaseSync } from "node:sqlite";

export class DatabaseUnavailableError extends Error {}

/** Runs a synchronous callback against the current build of the database. */
export type ReadDatabase = <T>(query: (db: DatabaseSync) => T) => T;

/**
 * Queries an in-memory copy of the file, and reloads it when the file on disk changes.
 *
 * On Windows a file can't be replaced while SQLite has it open, and even a stat for every request
 * makes a rebuild's swap fail now and then on a busy server. So the file is only open while it is
 * being loaded, once per build, and is checked for changes at most once per interval.
 */
export function databaseReader(path: string, checkIntervalMs = 1000): ReadDatabase {
  let loaded: { db: DatabaseSync; version: string } | undefined;
  let checkedAt = 0;

  return (query) => {
    if (loaded && performance.now() - checkedAt < checkIntervalMs) return query(loaded.db);
    try {
      if (versionOf(statSync(path, { bigint: true })) !== loaded?.version) {
        const next = load(path);
        loaded?.db.close();
        loaded = next;
      }
      checkedAt = performance.now();
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      // Windows can refuse access for an instant during the swap: the last build still serves.
      const isBusy = code === "EPERM" || code === "EACCES" || code === "EBUSY";
      if (!isBusy && code !== "ENOENT") throw error;
      if (!isBusy || !loaded) {
        loaded?.db.close();
        loaded = undefined;
        throw new DatabaseUnavailableError(`Cannot read the database at ${path}`, { cause: error });
      }
    }
    return query(loaded.db);
  };
}

function load(path: string): { db: DatabaseSync; version: string } {
  const file = openSync(path, "r");
  let version: string;
  let content: Buffer;
  try {
    // Taken from the open file, so the version always belongs to the content.
    version = versionOf(fstatSync(file, { bigint: true }));
    content = readFileSync(file);
  } finally {
    closeSync(file);
  }
  const db = new DatabaseSync(":memory:");
  try {
    db.deserialize(content);
    db.exec("PRAGMA query_only = ON");
    return { db, version };
  } catch (error) {
    db.close();
    throw error;
  }
}

function versionOf({ ino, mtimeNs, size }: BigIntStats): string {
  return `${ino}:${mtimeNs}:${size}`;
}
