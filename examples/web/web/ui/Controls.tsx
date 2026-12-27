import { MapPin, Pause, Play, Search, X } from "lucide-react";
import { Slider, Switch, ToggleGroup } from "radix-ui";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import type { MapBridge } from "../map-bridge.ts";
import type {
  CameraField,
  CameraFull,
  AppControl,
  AppControlValue,
} from "../protocol.ts";

function liveCameraValue(field: CameraField, full: CameraFull): number {
  switch (field) {
    case "pitch":
      return full[4];
    case "bearing": {
      const b = ((((full[3] + 180) % 360) + 360) % 360) - 180;
      return b;
    }
    case "roll":
      return full[5];
    case "fov":
      return full[6];
  }
}

function formatNumber(value: number, step: number, unit: string): string {
  const decimals = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  const formatted = value.toFixed(decimals);
  return unit ? `${formatted}${unit}` : formatted;
}

function clampSlider(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function LiveSliderControl({
  id,
  label,
  min,
  max,
  step,
  unit,
  display,
  live,
  bridge,
  onChange,
}: {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
  display?: string | null;
  live: CameraField;
  bridge: MapBridge;
  onChange: (id: string, value: AppControlValue) => void;
}) {
  const cameraFull = useSyncExternalStore(
    bridge.subscribeCameraThrottled,
    bridge.getThrottledCameraSnapshot,
  ).cameraFull;
  const value = clampSlider(liveCameraValue(live, cameraFull), min, max);
  const readout = display ?? formatNumber(value, step, unit);
  return (
    <SliderView
      id={id}
      label={label}
      value={value}
      min={min}
      max={max}
      step={step}
      readout={readout}
      onChange={onChange}
    />
  );
}

function SliderView({
  id,
  label,
  value,
  min,
  max,
  step,
  readout,
  onChange,
}: {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  readout: string;
  onChange: (id: string, value: AppControlValue) => void;
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium text-ink">{label}</span>
        <span className="font-mono text-[11px] font-medium text-ink-muted tabular-nums">
          {readout}
        </span>
      </div>
      <Slider.Root
        className="relative flex h-5 w-full touch-none select-none items-center"
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={([next]) => {
          if (next !== undefined) {
            onChange(id, { type: "number", value: next });
          }
        }}
      >
        <Slider.Track className="relative h-1.5 grow overflow-hidden rounded-full bg-well">
          <Slider.Range className="absolute h-full bg-accent" />
        </Slider.Track>
        <Slider.Thumb
          aria-label={label}
          className="block size-4 rounded-full border-2 border-accent bg-surface transition-transform hover:scale-110"
        />
      </Slider.Root>
    </div>
  );
}

export function ShowcaseControl({
  control: { id, label, kind: control },
  bridge,
  onChange,
}: {
  control: AppControl;
  bridge: MapBridge;
  onChange: (id: string, value: AppControlValue) => void;
}) {
  switch (control.type) {
    case "segmented": {
      return (
        <div className="space-y-1.5">
          {label && (
            <div className="text-[12px] font-medium text-ink-muted">
              {label}
            </div>
          )}
          <ToggleGroup.Root
            type="single"
            value={control.value}
            onValueChange={(next) => {
              if (next) onChange(id, { type: "string", value: next });
            }}
            className="grid grid-flow-col auto-cols-fr gap-1 rounded-[8px] bg-well p-1"
          >
            {control.options.map((opt) => {
              const selected = opt.value === control.value;
              return (
                <ToggleGroup.Item
                  key={opt.value}
                  value={opt.value}
                  className={`flex h-8 items-center justify-center rounded-[6px] px-1 text-[12px] font-medium transition-colors ${
                    selected
                      ? "bg-surface text-ink ring-1 ring-rule"
                      : "text-ink-muted hover:text-ink"
                  }`}
                >
                  <span className="truncate">{opt.label}</span>
                </ToggleGroup.Item>
              );
            })}
          </ToggleGroup.Root>
        </div>
      );
    }

    case "slider": {
      if (control.live) {
        return (
          <LiveSliderControl
            id={id}
            label={label}
            min={control.min}
            max={control.max}
            step={control.step}
            unit={control.unit}
            display={control.display}
            live={control.live}
            bridge={bridge}
            onChange={onChange}
          />
        );
      }
      const clamped = clampSlider(control.value, control.min, control.max);
      const readout =
        control.display ?? formatNumber(clamped, control.step, control.unit);
      return (
        <SliderView
          id={id}
          label={label}
          value={clamped}
          min={control.min}
          max={control.max}
          step={control.step}
          readout={readout}
          onChange={onChange}
        />
      );
    }

    case "switch":
      return (
        <label className="flex cursor-pointer items-center justify-between gap-3 py-0.5">
          <span className="text-[13px] font-medium text-ink">{label}</span>
          <Switch.Root
            aria-label={label}
            checked={control.value}
            onCheckedChange={(checked) =>
              onChange(id, { type: "bool", value: checked })
            }
            className="relative h-5 w-9 shrink-0 rounded-full bg-well transition-colors data-[state=checked]:bg-accent"
          >
            <Switch.Thumb className="block size-4 translate-x-0.5 rounded-full bg-surface shadow-xs transition-transform data-[state=checked]:translate-x-[18px]" />
          </Switch.Root>
        </label>
      );

    case "search":
      return (
        <SearchControl
          id={id}
          label={label}
          value={control.value}
          placeholder={control.placeholder}
          onChange={onChange}
        />
      );

    case "places":
      return (
        <div className="space-y-1.5">
          {label && (
            <div className="text-[12px] font-medium text-ink-muted">
              {label}
            </div>
          )}
          <div className="divide-y divide-rule overflow-hidden rounded-[8px] border border-rule bg-surface">
            {control.items.map((item) => {
              const active = control.active === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() =>
                    onChange(id, { type: "string", value: item.id })
                  }
                  className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors ${
                    active ? "bg-accent/10 text-ink" : "hover:bg-hover text-ink"
                  }`}
                >
                  <span className="flex items-center gap-2 text-[13px] font-medium">
                    <MapPin
                      className={`size-3.5 shrink-0 ${active ? "text-accent" : "text-ink-muted"}`}
                      strokeWidth={1.75}
                    />
                    {item.name}
                  </span>
                  {item.subtitle && (
                    <span className="text-[11px] text-ink-muted">
                      {item.subtitle}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      );

    case "play":
      return (
        <button
          type="button"
          onClick={() => onChange(id, { type: "trigger" })}
          className={`flex h-9 w-full items-center justify-center gap-2 rounded-[8px] text-[13px] font-medium transition-colors ${
            control.playing
              ? "border border-rule bg-surface text-ink hover:bg-hover"
              : "bg-accent text-accent-text hover:opacity-92"
          }`}
        >
          {control.playing ? (
            <>
              <Pause className="size-3.5" />
              <span>{control.pause_label}</span>
            </>
          ) : (
            <>
              <Play className="size-3.5" />
              <span>{control.play_label}</span>
            </>
          )}
        </button>
      );

    case "stat":
      return (
        <div className="flex items-center justify-between gap-2 rounded-[8px] bg-well px-3 py-2 text-[12px] text-ink-muted">
          <span className="tabular-nums">{control.text}</span>
        </div>
      );
  }
}

function SearchControl({
  id,
  label,
  value,
  placeholder,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  placeholder: string;
  onChange: (id: string, value: AppControlValue) => void;
}) {
  const [draft, setDraft] = useState(value);
  const pending = useRef<string[]>([]);

  useEffect(() => {
    const idx = pending.current.indexOf(value);
    if (idx !== -1) {
      pending.current.splice(0, idx + 1);
      return;
    }
    pending.current = [];
    setDraft(value);
  }, [value]);

  const update = (next: string) => {
    pending.current.push(next);
    setDraft(next);
    onChange(id, { type: "string", value: next });
  };

  return (
    <div className="space-y-1.5">
      {label && (
        <label
          htmlFor={`ctrl-${id}`}
          className="block text-[12px] font-medium text-ink-muted"
        >
          {label}
        </label>
      )}
      <div className="relative flex items-center">
        <Search
          className="pointer-events-none absolute left-2.5 size-3.5 text-ink-muted"
          strokeWidth={1.75}
        />
        <input
          id={`ctrl-${id}`}
          type="text"
          value={draft}
          placeholder={placeholder}
          onChange={(e) => update(e.target.value)}
          className="h-9 w-full rounded-[8px] border border-rule bg-surface pl-8 pr-8 font-mono text-[12px] text-ink placeholder:font-sans placeholder:text-ink-muted focus:border-accent"
        />
        {draft && (
          <button
            type="button"
            aria-label="Clear search"
            onClick={() => update("")}
            className="absolute right-1.5 flex size-6 items-center justify-center rounded-[6px] text-ink-muted hover:bg-hover hover:text-ink"
          >
            <X className="size-3.5" />
          </button>
        )}
      </div>
    </div>
  );
}
