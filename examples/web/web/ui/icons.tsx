import {
  Building2,
  Clock,
  CloudRain,
  CloudSun,
  Compass,
  Flag,
  Flame,
  Globe,
  Landmark,
  Navigation,
  Orbit,
  Ruler,
  Search,
  Shield,
  Sparkles,
  Sun,
  Video,
  type LucideIcon,
} from "lucide-react";

const ICONS: Record<string, LucideIcon> = {
  "building-2": Building2,
  clock: Clock,
  "cloud-rain": CloudRain,
  "cloud-sun": CloudSun,
  compass: Compass,
  flag: Flag,
  flame: Flame,
  globe: Globe,
  landmark: Landmark,
  navigation: Navigation,
  orbit: Orbit,
  ruler: Ruler,
  search: Search,
  shield: Shield,
  sparkles: Sparkles,
  sun: Sun,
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
