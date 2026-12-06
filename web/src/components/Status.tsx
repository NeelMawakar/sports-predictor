import type { ReactNode } from "react";
import { ApiError } from "../api/client";

export function Loading({ label }: { label: string }) {
  return (
    <p className="loading" role="status">
      {label}
    </p>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="notice">
      <p className="notice-title">{title}</p>
      {children}
    </div>
  );
}

type ErrorNoticeProps = {
  /** What failed to load, as in "the team ratings". */
  what: string;
  error: unknown;
  onRetry: () => void;
};

export function ErrorNotice({ what, error, onRetry }: ErrorNoticeProps) {
  const missingDatabase = error instanceof ApiError && error.status === 503;
  return (
    <div className="notice notice-error" role="alert">
      <p className="notice-title">
        {missingDatabase ? "The predictions database isn’t available" : `Couldn’t load ${what}`}
      </p>
      <p>{error instanceof ApiError ? error.message : "Something unexpected went wrong."}</p>
      <button type="button" className="button" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}
