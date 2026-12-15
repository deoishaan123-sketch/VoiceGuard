import { lazy, Suspense, useEffect, useRef, useState } from "react";

const ProfileScene = lazy(() =>
  import("./ProfileScene").then((module) => ({
    default: module.ProfileScene,
  })),
);

export function DeferredProfileScene() {
  const hostRef = useRef<HTMLDivElement>(null);
  const [shouldLoad, setShouldLoad] = useState(false);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    if (!("IntersectionObserver" in window)) {
      setShouldLoad(true);
      return;
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setShouldLoad(true);
          observer.disconnect();
        }
      },
      { rootMargin: "600px 0px" },
    );

    observer.observe(host);

    return () => observer.disconnect();
  }, []);

  return (
    <div ref={hostRef} className="profile-scene-slot">
      {shouldLoad ? (
        <Suspense
          fallback={
            <div className="profile-scene profile-scene-fallback" aria-hidden="true">
              <span className="profile-scene-fallback-copy">
                Loading visual experience.
              </span>
            </div>
          }
        >
          <ProfileScene />
        </Suspense>
      ) : (
        <div className="profile-scene profile-scene-fallback" aria-hidden="true">
          <span className="profile-scene-fallback-copy">
            Visual experience loads as you approach.
          </span>
        </div>
      )}
    </div>
  );
}