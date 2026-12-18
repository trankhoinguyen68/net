import { Cpu } from "lucide-react";
import { useHealth } from "../hooks/useHealth";
import { usePrefs } from "../lib/preferences";
import { ICON } from "./icons";
import { Pill } from "./ui";

const devicePrefLabels: Record<string, string> = {
  auto: "Tự động",
  cuda: "CUDA",
  mps: "MPS",
  cpu: "CPU",
};

export function StatusBar() {
  const { health, engineDown } = useHealth();
  const { prefs } = usePrefs();

  if (engineDown || !health) {
    return (
      <div className="flex h-12 flex-wrap items-center justify-end gap-2 border-b border-white/6 px-7">
        <Pill className="text-[#a0a0a0]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#666]" />
          Engine chưa chạy
        </Pill>
        <Pill className="max-w-[140px] truncate">
          Ưu tiên: {devicePrefLabels[prefs.devicePref]}
        </Pill>
      </div>
    );
  }

  return (
    <div className="flex h-12 flex-wrap items-center justify-end gap-2 border-b border-white/6 px-7">
      <Pill>
        <span className="h-1.5 w-1.5 rounded-full bg-accent" />
        <span className="max-w-[200px] truncate">{health.device_name}</span>
      </Pill>
      {health.vram_gb != null ? (
        <Pill>{health.vram_gb} GB VRAM</Pill>
      ) : null}
      <Pill>{health.ram_gb} GiB RAM</Pill>
      <Pill className="uppercase">{health.device}</Pill>
      <Pill className="hidden sm:inline-flex">
        Ưu tiên: {devicePrefLabels[prefs.devicePref]}
      </Pill>
    </div>
  );
}

export function SidebarStatusMini() {
  const { health, engineDown } = useHealth();
  if (engineDown || !health) {
    return (
      <p className="px-1 text-xs text-[#666]">Engine chưa chạy</p>
    );
  }
  return (
    <p className="flex items-center gap-1 truncate px-1 text-xs text-muted">
      <Cpu className={ICON.sm} strokeWidth={ICON.stroke} />
      <span className="truncate">{health.device_name}</span>
    </p>
  );
}