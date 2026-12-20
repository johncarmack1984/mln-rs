import {
  Building2,
  Clock,
  CloudRain,
  CloudSun,
  Compass,
  Flame,
  Globe,
  Hand,
  Landmark,
  LocateFixed,
  Navigation,
  Orbit,
  Ruler,
  Search,
  Sparkles,
  Video,
  type LucideIcon,
} from "lucide-react";

const ICONS: Record<string, LucideIcon> = {
  "building-2": Building2,
  clock: Clock,
  "cloud-rain": CloudRain,
  "cloud-sun": CloudSun,
  compass: Compass,
  flame: Flame,
  globe: Globe,
  hand: Hand,
  landmark: Landmark,
  "locate-fixed": LocateFixed,
  navigation: Navigation,
  orbit: Orbit,
  ruler: Ruler,
  search: Search,
  sparkles: Sparkles,
  video: Video,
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
