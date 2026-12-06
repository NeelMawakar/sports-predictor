import { useState, type KeyboardEvent, type PointerEvent } from "react";

/**
 * Lets a pointer or the arrow keys step through a chart's points. `positions` are the points'
 * x coordinates in pixels. The chart is exposed as a slider whose text is the current point.
 */
export function useScrubber(positions: number[], label: string, describe: (index: number) => string) {
  const [active, setActive] = useState<number | null>(null);
  const last = positions.length - 1;
  const current = active ?? last;

  const onPointer = (event: PointerEvent<HTMLElement>) => {
    const x = event.clientX - event.currentTarget.getBoundingClientRect().left;
    let nearest = 0;
    positions.forEach((position, index) => {
      if (Math.abs(position - x) < Math.abs(positions[nearest]! - x)) nearest = index;
    });
    setActive(nearest);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const targets: Record<string, number> = {
      ArrowLeft: current - 1,
      ArrowDown: current - 1,
      ArrowRight: current + 1,
      ArrowUp: current + 1,
      PageDown: current - 10,
      PageUp: current + 10,
      Home: 0,
      End: last,
    };
    const target = targets[event.key];
    if (target === undefined) return;
    event.preventDefault();
    setActive(Math.min(last, Math.max(0, target)));
  };

  return {
    /** The point being inspected, or null when the chart is at rest. */
    active,
    props: {
      role: "slider",
      tabIndex: 0,
      "aria-label": label,
      "aria-valuemin": 1,
      "aria-valuemax": last + 1,
      "aria-valuenow": current + 1,
      "aria-valuetext": describe(current),
      onPointerDown: onPointer,
      onPointerMove: onPointer,
      onPointerLeave: (event: PointerEvent<HTMLElement>) => {
        // A touch "leaves" when the finger lifts; keep that readout on screen.
        if (event.pointerType !== "touch") setActive(null);
      },
      onKeyDown,
      onFocus: () => setActive((index) => index ?? last),
      onBlur: () => setActive(null),
    },
  };
}
