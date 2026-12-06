import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

window.scrollTo = () => {}; // Not implemented in jsdom.

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
