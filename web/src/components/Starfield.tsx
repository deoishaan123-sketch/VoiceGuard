import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";

const layers = [
  { count: 30, strength: 8 },
  { count: 24, strength: 14 },
  { count: 18, strength: 20 },
];

const clusterPoints = [
  { cx: 9, cy: 24, rotate: -18, scale: 1 },
  { cx: 14, cy: 29, rotate: -18, scale: 1.08 },
  { cx: 20, cy: 34, rotate: -18, scale: .9 },
  { cx: 27, cy: 38, rotate: -18, scale: 1.1 },
  { cx: 34, cy: 40, rotate: -18, scale: .8 },
  { cx: 41, cy: 40, rotate: -18, scale: 1 },
  { cx: 48, cy: 38, rotate: -18, scale: .9 },
  { cx: 55, cy: 34, rotate: -18, scale: .82 },
  { cx: 61, cy: 28, rotate: -18, scale: .75 },
  { cx: 66, cy: 22, rotate: -18, scale: .65 },
  { cx: 17, cy: 47, rotate: -18, scale: .58 },
  { cx: 25, cy: 48, rotate: -18, scale: .72 },
  { cx: 34, cy: 48, rotate: -18, scale: .58 },
  { cx: 44, cy: 46, rotate: -18, scale: .64 },
  { cx: 53, cy: 42, rotate: -18, scale: .52 },
  { cx: 73, cy: 72, rotate: 12, scale: .8 },
  { cx: 79, cy: 67, rotate: 12, scale: .68 },
  { cx: 84, cy: 61, rotate: 12, scale: .56 },
  { cx: 88, cy: 55, rotate: 12, scale: .72 },
  { cx: 91, cy: 48, rotate: 12, scale: .5 },
  { cx: 76, cy: 78, rotate: 12, scale: .52 },
  { cx: 83, cy: 74, rotate: 12, scale: .46 },
  { cx: 88, cy: 68, rotate: 12, scale: .42 },
  { cx: 92, cy: 61, rotate: 12, scale: .38 },
];

function starColor(index: number): string {
  if (index % 23 === 0) return "blue";
  if (index % 29 === 0) return "red";
  if (index % 17 === 0) return "sparkle";
  return "white";
}

function starPosition(index: number, offset: number) {
  return {
    left: `${(index * 47 + offset * 19) % 100}%`,
    top: `${(index * 71 + offset * 31) % 100}%`,
    size: `${index % 13 === 0 ? 2 : 1}px`,
    opacity: `${0.22 + ((index * 17 + offset) % 42) / 100}`,
  };
}

export function Starfield() {
  const location = useLocation();
  const layerRefs = useRef<Array<HTMLDivElement | null>>([]);
  const clusterRef = useRef<SVGGElement | null>(null);
  const lensRef = useRef<SVGGElement | null>(null);
  const pageMode = location.pathname === "/" ? "landing" : location.pathname.startsWith("/app") ? "product" : "quiet";
  const [showLandingLens, setShowLandingLens] = useState(true);

  useEffect(() => {
    if (pageMode !== "landing") {
      setShowLandingLens(false);
      return;
    }

    const updateLensVisibility = () => {
      setShowLandingLens(window.scrollY < window.innerHeight * .58);
    };
    updateLensVisibility();
    window.addEventListener("scroll", updateLensVisibility, { passive: true });
    return () => window.removeEventListener("scroll", updateLensVisibility);
  }, [pageMode]);

  useEffect(() => {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const coarsePointer = window.matchMedia("(pointer: coarse)").matches;
    if (reducedMotion || coarsePointer) return;

    let frame = 0;
    let lastTime = performance.now();
    let targetX = 0;
    let targetY = 0;
    let currentX = 0;
    let currentY = 0;

    const updatePosition = (time: number) => {
      const elapsed = Math.min(64, time - lastTime);
      lastTime = time;
      const ambientX = Math.sin(time * 0.00018) * 0.035;
      const ambientY = Math.cos(time * 0.00014) * 0.025;
      currentX += (targetX - currentX) * 0.07;
      currentY += (targetY - currentY) * 0.07;
      const offsetX = currentX + ambientX;
      const offsetY = currentY + ambientY;

      layerRefs.current.forEach((layer, index) => {
        if (layer) {
          const strength = layers[index].strength;
          layer.style.transform = `translate3d(${offsetX * strength}px, ${offsetY * strength}px, 0)`;
        }
      });
      if (clusterRef.current) {
        clusterRef.current.style.transform = `translate3d(${offsetX * 10}px, ${offsetY * 7}px, 0)`;
      }
      if (lensRef.current) {
        lensRef.current.style.transform = `translate3d(${offsetX * 6}px, ${offsetY * 5}px, 0)`;
      }

      if (elapsed >= 0) frame = window.requestAnimationFrame(updatePosition);
    };

    const handlePointerMove = (event: MouseEvent | PointerEvent) => {
      targetX = (event.clientX / window.innerWidth - 0.5) * -1;
      targetY = (event.clientY / window.innerHeight - 0.5) * -1;
    };

    frame = window.requestAnimationFrame(updatePosition);
    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    window.addEventListener("mousemove", handlePointerMove, { passive: true });
    document.addEventListener("mousemove", handlePointerMove, {
      passive: true,
      capture: true,
    });
    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("mousemove", handlePointerMove);
      document.removeEventListener("mousemove", handlePointerMove, true);
      window.cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <div className={`starfield starfield-${pageMode} ${showLandingLens ? "" : "starfield-lens-hidden"}`} aria-hidden="true">
      {layers.map((layer, layerIndex) => (
        <div
          className="starfield-layer"
          key={layerIndex}
          ref={(element) => { layerRefs.current[layerIndex] = element; }}
        >
          {Array.from({ length: layer.count }, (_, index) => {
            const position = starPosition(index, layerIndex + 1);
            return (
              <i
                className={`star star-${starColor(index + layerIndex * 7)}`}
                key={index}
                style={{
                  left: position.left,
                  top: position.top,
                  width: position.size,
                  height: position.size,
                  opacity: position.opacity,
                }}
              />
            );
          })}
        </div>
      ))}

      <svg className="starfield-structures" viewBox="0 0 100 100" preserveAspectRatio="none">
        <g className="starfield-cluster starfield-cluster-primary" ref={clusterRef}>
          <path className="cluster-trace" d="M 5,22 C 26,48 48,49 68,19" />
          {clusterPoints.map((point, index) => (
            <circle
              key={index}
              className={`cluster-star cluster-star-${index % 11 === 0 ? "blue" : index % 13 === 0 ? "red" : "white"}`}
              cx={point.cx}
              cy={point.cy}
              r={point.scale * (index % 5 === 0 ? .19 : .12)}
              style={{ opacity: .25 + (index % 5) * .08 }}
            />
          ))}
        </g>
        <g className="starfield-cluster starfield-cluster-secondary">
          <path className="cluster-trace" d="M 68,84 C 80,68 87,57 96,39" />
          {clusterPoints.slice(8).map((point, index) => (
            <circle
              key={index}
              className="cluster-star cluster-star-white"
              cx={point.cx}
              cy={point.cy}
              r={point.scale * .1}
              style={{ opacity: .18 + (index % 4) * .06 }}
            />
          ))}
        </g>
        <g className="starfield-lens" ref={lensRef}>
          <ellipse className="lens-ring lens-ring-outer" cx="95" cy="13" rx="14" ry="8" />
          <ellipse className="lens-ring lens-ring-inner" cx="95" cy="13" rx="9.5" ry="4.8" />
          <circle className="lens-void" cx="95" cy="13" r="4.8" />
          <path className="lens-arc" d="M 77,7 C 85,0 96,0 100,5" />
        </g>
      </svg>
    </div>
  );
}
