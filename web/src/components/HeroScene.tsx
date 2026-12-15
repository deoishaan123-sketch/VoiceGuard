import { useEffect, useRef } from "react";
import * as THREE from "three";

type HeroSceneProps = {
  className?: string;
};

function cssColor(variable: string, fallback: string): THREE.Color {
  const value = getComputedStyle(document.documentElement).getPropertyValue(variable).trim();
  return new THREE.Color(value || fallback);
}

export function HeroScene({ className = "" }: HeroSceneProps) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const canvas = document.createElement("canvas");
    canvas.className = "hero-scene-canvas";
    canvas.setAttribute("aria-hidden", "true");
    host.appendChild(canvas);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: "low-power" });
    } catch {
      host.classList.add("hero-scene-fallback");
      return () => {
        canvas.remove();
        host.classList.remove("hero-scene-fallback");
      };
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
    camera.position.set(0, 0.2, 8);
    const group = new THREE.Group();
    scene.add(group);

    const mobile = window.matchMedia("(max-width: 760px)");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const particleCount = mobile.matches ? 420 : 900;
    const positions = new Float32Array(particleCount * 3);
    const phases = new Float32Array(particleCount);
    for (let index = 0; index < particleCount; index += 1) {
      const x = (Math.random() - 0.5) * 11;
      const z = (Math.random() - 0.5) * 6;
      positions[index * 3] = x;
      positions[index * 3 + 1] = Math.sin(x * 0.75 + z * 0.45) * 0.18;
      positions[index * 3 + 2] = z;
      phases[index] = Math.random() * Math.PI * 2;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const material = new THREE.PointsMaterial({
      color: cssColor("--mint", "#54c5ce"),
      size: mobile.matches ? 0.045 : 0.055,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Points(geometry, material));

    let width = 1;
    let height = 1;
    let frame = 0;
    let active = false;
    let themeObserver: MutationObserver | null = null;
    const startTime = performance.now();

    const resize = () => {
      const bounds = host.getBoundingClientRect();
      width = Math.max(1, bounds.width);
      height = Math.max(1, bounds.height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, mobile.matches ? 1.25 : 1.7));
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };

    const syncTheme = () => {
      material.color.copy(cssColor("--mint", "#54c5ce"));
      material.opacity = document.documentElement.dataset.theme === "light" ? 0.55 : 0.78;
    };

    const render = () => {
      frame = 0;
      if (!active) return;
      const elapsed = (performance.now() - startTime) / 1000;
      const attribute = geometry.getAttribute("position") as THREE.BufferAttribute;
      const values = attribute.array as Float32Array;
      for (let index = 0; index < particleCount; index += 1) {
        const x = values[index * 3];
        const z = values[index * 3 + 2];
        values[index * 3 + 1] = Math.sin(x * 0.75 + z * 0.45 + elapsed * 0.55 + phases[index]) * 0.2
          + Math.cos(z * 0.8 - elapsed * 0.35) * 0.08;
      }
      attribute.needsUpdate = true;
      group.rotation.y = Math.sin(elapsed * 0.12) * 0.08;
      renderer.render(scene, camera);
      if (!reducedMotion.matches) frame = window.requestAnimationFrame(render);
    };

    const setActive = (next: boolean) => {
      active = next;
      if (active && frame === 0) {
        if (reducedMotion.matches) renderer.render(scene, camera);
        else frame = window.requestAnimationFrame(render);
      }
    };

    const visibilityObserver = new IntersectionObserver(
      ([entry]) => setActive(entry.isIntersecting && !document.hidden),
      { threshold: 0.01 },
    );
    visibilityObserver.observe(host);
    const handleVisibility = () => setActive(!document.hidden && host.getBoundingClientRect().bottom > 0);
    document.addEventListener("visibilitychange", handleVisibility);
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);
    themeObserver = new MutationObserver(syncTheme);
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    resize();
    syncTheme();

    return () => {
      active = false;
      if (frame) window.cancelAnimationFrame(frame);
      visibilityObserver.disconnect();
      resizeObserver.disconnect();
      document.removeEventListener("visibilitychange", handleVisibility);
      themeObserver?.disconnect();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      canvas.remove();
    };
  }, []);

  return (
    <div ref={hostRef} className={`hero-scene ${className}`} aria-hidden="true">
      <span className="hero-scene-fallback-copy">Atmospheric voice intelligence</span>
    </div>
  );
}
