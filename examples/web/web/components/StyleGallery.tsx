import {
  Bookmark,
  BookmarkCheck,
  Check,
  Copy,
  Link2,
  Moon,
  Search,
  Sun,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import type { BridgeState, MapBridge } from "../map-bridge.ts";
import { type PreviewSession, startPreviewSession } from "../previews.ts";
import { findSavedStyle } from "../saved-styles.ts";
import { type Style, styleFor, styleFromSaved, styleId } from "../styles.ts";

const PREVIEW_WIDTH = 142;
const PREVIEW_HEIGHT = 88;

export function StyleGallery({
  bridge,
  state,
}: {
  bridge: MapBridge;
  state: BridgeState;
}) {
  const allGroups = useMemo(
    () =>
      state.gallery?.style_groups.map(
        ({ heading, keys }): [string, Style[]] => [
          heading,
          keys.map((key) => styleFor(key)),
        ],
      ) ?? [],
    [state.gallery],
  );
  const providers = useMemo(
    () => allGroups.map(([provider]) => provider),
    [allGroups],
  );
  const savedAsStyles = useMemo(
    () =>
      state.savedStyles.map((saved) => ({
        saved,
        style: styleFromSaved(saved),
      })),
    [state.savedStyles],
  );

  const rootRef = useRef<HTMLDivElement | null>(null);
  const [session, setSession] = useState<PreviewSession | null>(null);
  const [observer, setObserver] = useState<IntersectionObserver | null>(null);
  const visibilityCallbacks = useRef(
    new Map<Element, (visible: boolean) => void>(),
  );

  const [customUrl, setCustomUrl] = useState("");
  const [urlError, setUrlError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [selectedProvider, setSelectedProvider] = useState<string | null>(null);
  const [copiedUrl, setCopiedUrl] = useState(false);

  const activeStyleId = state.styleKey ?? state.styleUrl ?? "";

  const activeStyleIdRef = useRef(activeStyleId);
  activeStyleIdRef.current = activeStyleId;
  const mapSizeRef = useRef(state.mapSize);
  mapSizeRef.current = state.mapSize;

  // Start the preview worker once per Styles tab mount; terminate immediately on unmount.
  useEffect(() => {
    const cfg = bridge.actions.getPreviewConfig();
    const nextSession = startPreviewSession({
      backend: cfg.backend,
      module: bridge.actions.getPreviewModule(),
      tileWorkers: cfg.tileWorkers,
      width: PREVIEW_WIDTH,
      height: PREVIEW_HEIGHT,
      ratio: state.ratio,
      camera: bridge.getCameraSnapshot().camera,
      currentStyleId: activeStyleId,
      mapSize: state.mapSize,
      projection: state.projection,
      fallbackFontFaces: cfg.fallbackFontFaces,
      localIdeographs: cfg.localIdeographs,
    });
    setSession(nextSession);
    return () => {
      nextSession.stop();
      setSession(null);
    };
    // Mount once per Styles tab activation; live updates flow via effects below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bridge]);

  // Observe card visibility relative to the sheet's scroll viewport so only
  // visible cards allocate and render WebMap instances.
  useEffect(() => {
    const scrollRoot =
      rootRef.current?.closest("[data-radix-scroll-area-viewport]") ?? null;
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          visibilityCallbacks.current.get(entry.target)?.(entry.isIntersecting);
        }
      },
      { root: scrollRoot },
    );
    setObserver(io);
    return () => {
      io.disconnect();
      setObserver(null);
    };
  }, []);

  // Forward live camera changes directly to the preview worker without
  // re-rendering the gallery cards.
  useEffect(() => {
    if (!session) return;
    session.setCamera(
      bridge.getCameraSnapshot().camera,
      activeStyleIdRef.current,
      mapSizeRef.current,
    );
    return bridge.subscribeCamera((snap) => {
      session.setCamera(
        snap.camera,
        activeStyleIdRef.current,
        mapSizeRef.current,
      );
    });
  }, [bridge, session]);

  useEffect(() => {
    session?.setCamera(
      bridge.getCameraSnapshot().camera,
      activeStyleId,
      state.mapSize,
    );
  }, [bridge, session, activeStyleId, state.mapSize]);

  useEffect(() => {
    session?.setProjection(state.projection);
  }, [session, state.projection]);

  useEffect(() => {
    session?.setRatio(state.ratio);
  }, [session, state.ratio]);

  useEffect(() => {
    if (!copiedUrl) return;
    const timer = setTimeout(() => setCopiedUrl(false), 1800);
    return () => clearTimeout(timer);
  }, [copiedUrl]);

  const activeOwnsStyle = state.app?.active?.owns_style === true;
  const activeCustomUrl = !activeOwnsStyle ? state.styleUrl : null;
  const activeCustomSaved = activeCustomUrl
    ? findSavedStyle(state.savedStyles, activeCustomUrl)
    : undefined;

  const trimmedQuery = query.trim().toLowerCase();

  const filteredSaved = useMemo(() => {
    if (selectedProvider !== null) return [];
    if (!trimmedQuery) return savedAsStyles;
    return savedAsStyles.filter(
      ({ saved, style }) =>
        saved.name.toLowerCase().includes(trimmedQuery) ||
        saved.url.toLowerCase().includes(trimmedQuery) ||
        style.provider.toLowerCase().includes(trimmedQuery),
    );
  }, [savedAsStyles, selectedProvider, trimmedQuery]);

  const filteredGroups = useMemo(() => {
    const result: [string, Style[]][] = [];
    for (const [provider, styles] of allGroups) {
      if (selectedProvider !== null && provider !== selectedProvider) continue;
      const matching = trimmedQuery
        ? styles.filter(
            (s) =>
              s.name.toLowerCase().includes(trimmedQuery) ||
              s.provider.toLowerCase().includes(trimmedQuery) ||
              (s.key?.toLowerCase().includes(trimmedQuery) ?? false),
          )
        : styles;
      if (matching.length > 0) result.push([provider, matching]);
    }
    return result;
  }, [allGroups, selectedProvider, trimmedQuery]);

  const handleLoadUrl = (e: React.FormEvent) => {
    e.preventDefault();
    const raw = customUrl.trim();
    if (!raw) return;
    const ok = bridge.actions.selectStyleUrl(raw);
    if (ok) {
      setCustomUrl("");
      setUrlError(null);
    } else {
      setUrlError("Enter a valid http(s):// style URL");
    }
  };

  const copyShareLink = () => {
    void navigator.clipboard?.writeText(bridge.actions.getShareUrl()).then(
      () => setCopiedUrl(true),
      () => {},
    );
  };

  return (
    <div ref={rootRef} className="space-y-3.5">
      {activeOwnsStyle && (
        <div className="rounded-[8px] bg-well px-3 py-2 text-[12px] text-ink-muted">
          Choosing a style ends the current showcase.
        </div>
      )}

      {/* Custom style URL loader at top for self-serve testing */}
      <form className="space-y-1.5" onSubmit={handleLoadUrl}>
        <div className="flex gap-1.5">
          <div className="relative flex min-w-0 flex-1 items-center">
            <Link2
              className="pointer-events-none absolute left-2.5 size-3.5 text-ink-muted"
              strokeWidth={1.75}
            />
            <input
              id="custom-style-url"
              type="text"
              inputMode="url"
              aria-label="Open style from URL"
              value={customUrl}
              onChange={(e) => {
                setCustomUrl(e.target.value);
                if (urlError) setUrlError(null);
              }}
              placeholder="Open style URL (https://…)"
              className="h-8 w-full rounded-[8px] border border-rule bg-surface pl-8 pr-7 font-mono text-[11px] text-ink placeholder:font-sans placeholder:text-ink-muted focus:border-accent"
            />
            {customUrl && (
              <button
                type="button"
                aria-label="Clear URL"
                onClick={() => {
                  setCustomUrl("");
                  setUrlError(null);
                }}
                className="absolute right-1 flex size-6 items-center justify-center rounded-[6px] text-ink-muted hover:bg-hover hover:text-ink"
              >
                <X className="size-3" />
              </button>
            )}
          </div>
          <button
            type="submit"
            disabled={customUrl.trim().length === 0}
            className="h-8 shrink-0 rounded-[8px] border border-rule bg-surface px-2.5 text-[12px] font-medium text-ink transition-colors hover:bg-hover disabled:opacity-45 disabled:hover:bg-surface"
          >
            Load
          </button>
        </div>
        {urlError && (
          <p className="text-[11px] text-signal" role="alert">
            {urlError}
          </p>
        )}
      </form>

      {/* Active custom style banner: save to browser, toggle UI theme, or copy link */}
      {activeCustomUrl && (
        <div className="space-y-2 rounded-[8px] border border-accent/40 bg-accent/8 p-2.5">
          <div className="min-w-0">
            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-[12px] font-semibold text-ink">
                {state.styleName}
              </span>
              <span className="shrink-0 rounded bg-well px-1.5 py-0.5 text-[10px] font-medium text-ink-muted">
                Custom URL
              </span>
            </div>
            <div
              className="mt-0.5 truncate font-mono text-[10px] text-ink-muted"
              title={activeCustomUrl}
            >
              {activeCustomUrl}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {activeCustomSaved ? (
              <button
                type="button"
                onClick={() => bridge.actions.removeSavedStyle(activeCustomUrl)}
                className="inline-flex h-7 items-center gap-1 rounded-[6px] border border-rule bg-surface px-2 text-[11px] font-medium text-ink transition-colors hover:bg-hover"
              >
                <BookmarkCheck className="size-3.5 text-accent" />
                <span>Saved</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => bridge.actions.saveCurrentCustomStyle()}
                className="inline-flex h-7 items-center gap-1 rounded-[6px] bg-accent px-2 text-[11px] font-medium text-accent-text transition-opacity hover:opacity-90"
              >
                <Bookmark className="size-3.5" />
                <span>Save style</span>
              </button>
            )}

            <button
              type="button"
              onClick={() =>
                bridge.actions.setCustomStyleDark(
                  activeCustomUrl,
                  !state.customStyleDark,
                )
              }
              title="Toggle light or dark controls for this custom style"
              className="inline-flex h-7 items-center gap-1 rounded-[6px] border border-rule bg-surface px-2 text-[11px] font-medium text-ink transition-colors hover:bg-hover"
            >
              {state.customStyleDark ? (
                <>
                  <Moon className="size-3.5 text-accent" />
                  <span>Dark UI</span>
                </>
              ) : (
                <>
                  <Sun className="size-3.5 text-ink-muted" />
                  <span>Light UI</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={copyShareLink}
              className="inline-flex h-7 items-center gap-1 rounded-[6px] border border-rule bg-surface px-2 text-[11px] font-medium text-ink transition-colors hover:bg-hover"
            >
              {copiedUrl ? (
                <>
                  <Check className="size-3.5 text-accent" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="size-3.5 text-ink-muted" />
                  <span>Copy link</span>
                </>
              )}
            </button>
          </div>
        </div>
      )}

      {/* Search & provider filter bar */}
      <div className="space-y-2 border-t border-rule pt-3">
        <div className="relative flex items-center">
          <Search
            className="pointer-events-none absolute left-2.5 size-3.5 text-ink-muted"
            strokeWidth={1.75}
          />
          <input
            type="text"
            aria-label="Filter styles"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter styles…"
            className="h-8 w-full rounded-[8px] border border-rule bg-surface pl-8 pr-7 text-[12px] text-ink placeholder:text-ink-muted focus:border-accent"
          />
          {query && (
            <button
              type="button"
              aria-label="Clear filter"
              onClick={() => setQuery("")}
              className="absolute right-1 flex size-6 items-center justify-center rounded-[6px] text-ink-muted hover:bg-hover hover:text-ink"
            >
              <X className="size-3" />
            </button>
          )}
        </div>

        <div className="flex flex-wrap gap-1">
          <FilterChip
            label="All"
            active={selectedProvider === null}
            onClick={() => setSelectedProvider(null)}
          />
          {providers.map((provider) => (
            <FilterChip
              key={provider}
              label={provider}
              active={selectedProvider === provider}
              onClick={() =>
                setSelectedProvider((cur) =>
                  cur === provider ? null : provider,
                )
              }
            />
          ))}
        </div>
      </div>

      {/* Saved custom styles (localStorage) */}
      {filteredSaved.length > 0 && (
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[12px] font-medium text-ink-muted">Saved</h3>
            <span className="font-mono text-[10px] text-ink-muted tabular-nums">
              {filteredSaved.length}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            {filteredSaved.map(({ saved, style }) => {
              const selected = !activeOwnsStyle && state.styleUrl === saved.url;
              return (
                <StyleCard
                  key={saved.url}
                  style={style}
                  subtitle={style.provider}
                  selected={selected}
                  session={session}
                  observer={observer}
                  visibilityCallbacks={visibilityCallbacks.current}
                  onSelect={() => bridge.actions.selectStyle(style)}
                  overlayActions={
                    <div className="absolute top-1.5 right-1.5 flex gap-1 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                      <button
                        type="button"
                        aria-label={
                          saved.dark
                            ? `Use light controls for ${saved.name}`
                            : `Use dark controls for ${saved.name}`
                        }
                        title={
                          saved.dark
                            ? "Switch to light UI"
                            : "Switch to dark UI"
                        }
                        onClick={() =>
                          bridge.actions.setCustomStyleDark(
                            saved.url,
                            !saved.dark,
                          )
                        }
                        className="survey-surface flex size-6 items-center justify-center rounded-[6px] text-ink hover:bg-surface"
                      >
                        {saved.dark ? (
                          <Moon className="size-3" />
                        ) : (
                          <Sun className="size-3" />
                        )}
                      </button>
                      <button
                        type="button"
                        aria-label={`Remove ${saved.name}`}
                        title="Remove saved style"
                        onClick={() =>
                          bridge.actions.removeSavedStyle(saved.url)
                        }
                        className="survey-surface flex size-6 items-center justify-center rounded-[6px] text-ink-muted hover:bg-surface hover:text-signal"
                      >
                        <Trash2 className="size-3" />
                      </button>
                    </div>
                  }
                />
              );
            })}
          </div>
        </section>
      )}

      {/* Built-in style catalog */}
      {filteredGroups.map(([provider, styles]) => (
        <section key={provider} className="space-y-2">
          <h3 className="text-[12px] font-medium text-ink-muted">{provider}</h3>
          <div className="grid grid-cols-2 gap-2.5">
            {styles.map((style) => {
              const selected = !activeOwnsStyle && state.styleKey === style.key;
              return (
                <StyleCard
                  key={styleId(style)}
                  style={style}
                  selected={selected}
                  session={session}
                  observer={observer}
                  visibilityCallbacks={visibilityCallbacks.current}
                  onSelect={() => bridge.actions.selectStyle(style)}
                />
              );
            })}
          </div>
        </section>
      ))}

      {filteredSaved.length === 0 && filteredGroups.length === 0 && (
        <div className="rounded-[8px] bg-well px-3 py-4 text-center text-[12px] text-ink-muted">
          No styles match "{query.trim()}".
        </div>
      )}
    </div>
  );
}

function FilterChip({
  label,
  active,
  onClick,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={`h-6 rounded-full border px-2 text-[11px] font-medium transition-colors ${
        active
          ? "border-accent bg-accent/12 text-accent"
          : "border-rule bg-surface text-ink-muted hover:bg-hover hover:text-ink"
      }`}
    >
      {label}
    </button>
  );
}

function StyleCard({
  style,
  subtitle,
  selected,
  session,
  observer,
  visibilityCallbacks,
  onSelect,
  overlayActions,
}: {
  style: Style;
  subtitle?: string;
  selected: boolean;
  session: PreviewSession | null;
  observer: IntersectionObserver | null;
  visibilityCallbacks: Map<Element, (visible: boolean) => void>;
  onSelect: () => void;
  overlayActions?: React.ReactNode;
}) {
  const id = styleId(style);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const attachedRef = useRef(false);
  const styleRef = useRef(style);
  styleRef.current = style;

  useEffect(() => {
    const cardEl = cardRef.current;
    if (!cardEl || !session || !observer) return;

    const onVisibility = (visible: boolean) => {
      if (visible && !attachedRef.current && canvasRef.current) {
        attachedRef.current = true;
        session.attach(styleRef.current, canvasRef.current);
      } else if (attachedRef.current) {
        session.setVisible(id, visible);
      }
    };

    visibilityCallbacks.set(cardEl, onVisibility);
    observer.observe(cardEl);
    return () => {
      observer.unobserve(cardEl);
      visibilityCallbacks.delete(cardEl);
      if (attachedRef.current) {
        session.detach(id);
        attachedRef.current = false;
      }
    };
  }, [id, session, observer, visibilityCallbacks]);

  return (
    <div
      ref={cardRef}
      className={`group relative overflow-hidden rounded-[8px] border transition-colors ${
        selected
          ? "border-accent ring-2 ring-accent/35"
          : "border-rule hover:border-ink-muted"
      }`}
    >
      <button
        type="button"
        aria-current={selected ? "true" : undefined}
        onClick={onSelect}
        className="block w-full text-left"
      >
        <div
          className="relative w-full overflow-hidden bg-well"
          style={{
            aspectRatio: `${PREVIEW_WIDTH} / ${PREVIEW_HEIGHT}`,
          }}
        >
          <canvas ref={canvasRef} className="block size-full" />
        </div>
        <div className="bg-surface px-2 py-1.5">
          <div className="truncate text-[12px] font-medium text-ink">
            {style.name}
          </div>
          {subtitle && (
            <div className="truncate font-mono text-[10px] text-ink-muted">
              {subtitle}
            </div>
          )}
        </div>
      </button>
      {overlayActions}
    </div>
  );
}
