import { useEffect, useRef } from 'react';

export interface TiltState {
  /** Rotation around the X axis in degrees (positive tilts the top edge away). */
  rx: number;
  /** Rotation around the Y axis in degrees (positive turns the right edge away). */
  ry: number;
  /** Pointer position across the element, 0..100 (%), for the specular highlight. */
  mx: number;
  my: number;
}

export const NEUTRAL_TILT: TiltState = { rx: 0, ry: 0, mx: 50, my: 50 };

/**
 * Pure pointer -> tilt mapping. The element tips toward the pointer like a record
 * platter pressed by a fingertip; output is clamped to `±maxDeg` on both axes.
 */
export function computeTilt(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  maxDeg = 6
): TiltState {
  if (!(rect.width > 0) || !(rect.height > 0)) return NEUTRAL_TILT;
  const nx = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  const ny = Math.min(1, Math.max(0, (clientY - rect.top) / rect.height));
  const dx = nx * 2 - 1;
  const dy = ny * 2 - 1;
  const round = (v: number) => Math.round(v * 1000) / 1000;
  return {
    rx: round(-dy * maxDeg),
    ry: round(dx * maxDeg),
    mx: round(nx * 100),
    my: round(ny * 100),
  };
}

function prefersStaticSurface(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return true;
  return (
    window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
    !window.matchMedia('(hover: hover) and (pointer: fine)').matches
  );
}

function applyTilt(el: HTMLElement, s: TiltState): void {
  el.style.setProperty('--tilt-x', `${s.rx}deg`);
  el.style.setProperty('--tilt-y', `${s.ry}deg`);
  el.style.setProperty('--spec-x', `${s.mx}%`);
  el.style.setProperty('--spec-y', `${s.my}%`);
  // Medallion parallax: the brass label "floats" slightly above the record surface.
  el.style.setProperty('--par-x', `${(s.ry * 0.9).toFixed(2)}px`);
  el.style.setProperty('--par-y', `${(-s.rx * 0.9).toFixed(2)}px`);
}

/**
 * Pointer-driven 3D tilt that writes CSS custom properties directly on the element
 * (rAF-throttled, zero React re-renders). Disabled for reduced motion and for
 * touch / coarse pointers, where the surface stays perfectly flat and static.
 */
export function useTilt3D<T extends HTMLElement>(maxDeg = 6) {
  const ref = useRef<T | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || prefersStaticSurface()) return;

    let raf = 0;
    let pending: TiltState | null = null;

    const flush = () => {
      raf = 0;
      if (pending) {
        applyTilt(el, pending);
        pending = null;
      }
    };
    const schedule = (s: TiltState) => {
      pending = s;
      if (!raf) raf = window.requestAnimationFrame(flush);
    };
    const onMove = (ev: PointerEvent) => {
      el.dataset.tilting = 'true';
      schedule(computeTilt(ev.clientX, ev.clientY, el.getBoundingClientRect(), maxDeg));
    };
    const onLeave = () => {
      delete el.dataset.tilting;
      schedule(NEUTRAL_TILT);
    };

    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerleave', onLeave);
    return () => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerleave', onLeave);
      if (raf) window.cancelAnimationFrame(raf);
      delete el.dataset.tilting;
      applyTilt(el, NEUTRAL_TILT);
    };
  }, [maxDeg]);

  return ref;
}
