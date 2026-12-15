import { useEffect, useRef } from "react";
import * as THREE from "three";

export function ProfileScene() {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const canvas = document.createElement("canvas");
    canvas.className = "profile-scene-canvas";
    canvas.setAttribute("aria-hidden", "true");
    host.appendChild(canvas);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
    } catch {
      host.classList.add("profile-scene-fallback");
      return () => canvas.remove();
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
    camera.position.set(0, 0, 8);
    const planet = new THREE.Group();
    scene.add(planet);
    const planetMaterial = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#2e82b5"),
      roughness: 0.7,
      metalness: 0.08,
      emissive: new THREE.Color("#0a2445"),
      emissiveIntensity: 0.42,
    });
    const sphere = new THREE.Mesh(new THREE.IcosahedronGeometry(1.7, 5), planetMaterial);
    planet.add(sphere);
    const atmosphere = new THREE.Mesh(
      new THREE.SphereGeometry(1.82, 32, 32),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#72d5df"), transparent: true, opacity: 0.12, side: THREE.BackSide }),
    );
    planet.add(atmosphere);
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(2.35, 0.018, 8, 160),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#9ad9ef"), transparent: true, opacity: 0.42 }),
    );
    ring.rotation.set(0.7, 0.2, -0.3);
    planet.add(ring);
    const stars = new THREE.Points(
      (() => {
        const geometry = new THREE.BufferGeometry();
        const points = new Float32Array(360 * 3);
        for (let index = 0; index < 360; index += 1) {
          points[index * 3] = (Math.random() - 0.5) * 18;
          points[index * 3 + 1] = (Math.random() - 0.5) * 12;
          points[index * 3 + 2] = (Math.random() - 0.5) * 9 - 2;
        }
        geometry.setAttribute("position", new THREE.BufferAttribute(points, 3));
        return geometry;
      })(),
      new THREE.PointsMaterial({ color: "#b8d7f0", size: 0.025, transparent: true, opacity: 0.7 }),
    );
    scene.add(stars);
    scene.add(new THREE.AmbientLight("#7ca6d4", 1.3));
    const keyLight = new THREE.DirectionalLight("#d5f4ff", 3);
    keyLight.position.set(-4, 3, 5);
    scene.add(keyLight);

    let frame = 0;
    let active = false;
    let progress = 0;
    let reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const resize = () => {
      const bounds = host.getBoundingClientRect();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, window.innerWidth < 760 ? 1.15 : 1.5));
      renderer.setSize(Math.max(1, bounds.width), Math.max(1, bounds.height), false);
      camera.aspect = Math.max(1, bounds.width) / Math.max(1, bounds.height);
      camera.position.z = window.innerWidth < 760 ? 9.5 : 8;
      camera.updateProjectionMatrix();
    };
    const syncTheme = () => {
      const light = document.documentElement.dataset.theme === "light";
      planetMaterial.color.set(light ? "#3197b4" : "#315caa");
      planetMaterial.emissive.set(light ? "#073943" : "#0a2445");
      (atmosphere.material as THREE.MeshBasicMaterial).color.set(light ? "#43bfc8" : "#7289e9");
    };
    const updateProgress = () => {
      const bounds = host.getBoundingClientRect();
      progress = Math.max(0, Math.min(1, -bounds.top / Math.max(1, bounds.height - window.innerHeight)));
    };
    const render = () => {
      frame = 0;
      if (!active) return;
      updateProgress();
      const targetX = (progress - 0.5) * 1.1;
      planet.position.x += (targetX - planet.position.x) * 0.045;
      planet.position.y = Math.sin(progress * Math.PI) * 0.25;
      planet.scale.setScalar(0.82 + progress * 0.3);
      planet.rotation.y += reducedMotion.matches ? 0 : 0.0025;
      planet.rotation.z = progress * 0.35;
      stars.rotation.y += reducedMotion.matches ? 0 : 0.00025;
      renderer.render(scene, camera);
      if (!reducedMotion.matches) frame = requestAnimationFrame(render);
    };
    const setActive = (next: boolean) => {
      active = next;
      if (active && frame === 0) frame = requestAnimationFrame(render);
    };
    const observer = new IntersectionObserver(([entry]) => setActive(entry.isIntersecting && !document.hidden), { threshold: 0.01 });
    observer.observe(host);
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);
    const themeObserver = new MutationObserver(syncTheme);
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const handleVisibility = () => setActive(!document.hidden);
    document.addEventListener("visibilitychange", handleVisibility);
    resize();
    syncTheme();
    return () => {
      active = false;
      if (frame) cancelAnimationFrame(frame);
      observer.disconnect();
      resizeObserver.disconnect();
      themeObserver.disconnect();
      document.removeEventListener("visibilitychange", handleVisibility);
      sphere.geometry.dispose();
      planetMaterial.dispose();
      atmosphere.geometry.dispose();
      (atmosphere.material as THREE.Material).dispose();
      ring.geometry.dispose();
      (ring.material as THREE.Material).dispose();
      stars.geometry.dispose();
      (stars.material as THREE.Material).dispose();
      renderer.dispose();
      canvas.remove();
    };
  }, []);

  return (
    <div ref={hostRef} className="profile-scene" aria-hidden="true">
      <span className="profile-scene-fallback-copy">3D scene unavailable — explore Ishaan's journey below.</span>
    </div>
  );
}
