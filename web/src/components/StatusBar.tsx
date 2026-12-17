import { Cpu } from "lucide-react";
import { useHealth } from "../hooks/useHealth";
import { Pill } from "./ui";

export function StatusBar() {
  const { health, engineDown } = useHealth();

  if (engineDown || !health) {
    return (
      <div className="flex flex-wrap items-center justify-end gap-2 px-6 py-3">
        <Pill className="text-[#a0a0a0]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#666]" />
          Engine chưa chạy
        </Pill>
      </div>
    );
  }

  return (
    <div className="flex flex-wrap items-center justify-end gap-2 px-6 py-3">
      <Pill>
        <span className="h-1.5 w-1.5 rounded-full bg-accent" />
        {health.device_name}
      </Pill>
      {health.vram_gb != null ? (
        <Pill>{health.vram_gb} GB VRAM</Pill>
      ) : null}
      <Pill>{health.ram_gb} GiB RAM</Pill>
      <Pill className="uppercase">{health.device}</Pill>
    </div>
  );
}

export function StatusDot() {
  const { engineDown } = useHealth();
  return (
    <span
      className={`inline-block h-2 w-2 rounded-full ${engineDown ? "bg-[#666]" : "bg-accent"}`}
      title={engineDown ? "Engine chưa chạy" : "Engine đang chạy"}
    />
  );
}

export function SidebarStatusMini() {
  const { health, engineDown } = useHealth();
  if (engineDown || !health) {
    return (
      <p className="px-3 text-xs text-[#666]">Engine chưa chạy</p>
    );
  }
  return (
    <p className="truncate px-3 text-xs text-muted">
      <Cpu className="mr-1 inline h-3 w-3" />
      {health.device_name}
    </p>
  );
}