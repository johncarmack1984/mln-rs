import {
  Building2,
  Clock,
  CloudRain,
  Compass,
  Hand,
  Landmark,
  LocateFixed,
  Navigation,
  Orbit,
  Ruler,
  Search,
  Sparkles,
  type LucideIcon,
} from "lucide-react";

const ICONS: Record<string, LucideIcon> = {
  "building-2": Building2,
  clock: Clock,
  "cloud-rain": CloudRain,
  compass: Compass,
  hand: Hand,
  landmark: Landmark,
  "locate-fixed": LocateFixed,
  navigation: Navigation,
  orbit: Orbit,
  ruler: Ruler,
  search: Search,
  sparkles: Sparkles,
};

export function ShowcaseIcon({
  name,
  className = "size-4",
}: {
  name: string;
  className?: string;
}) {
  const Icon = ICONS[name] ?? Compass;
  return <Icon className={className} strokeWidth={1.75} aria-hidden="true" />;
}
