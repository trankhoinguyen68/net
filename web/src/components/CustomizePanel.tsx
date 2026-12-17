import { SlidersHorizontal, X } from "lucide-react";
import type { RunPreset } from "../api/types";
import {
  type Density,
  type DevicePref,
  type NavId,
  usePrefs,
} from "../lib/preferences";
import { ICON } from "./icons";
import { Button, Select, Toggle } from "./ui";

const navLabels: { id: NavId; label: string }[] = [
  { id: "try", label: "Thử" },
  { id: "compare", label: "So sánh" },
  { id: "batch", label: "Hàng loạt" },
  { id: "shop", label: "Shop" },
  { id: "train", label: "Train" },
  { id: "dataset", label: "Dữ liệu" },
  { id: "api", label: "API" },
  { id: "library", label: "Thư viện" },
  { id: "package", label: "Đóng gói" },
  { id: "projects", label: "Dự án" },
];

interface Props {
  open: boolean;
  onClose: () => void;
}

export function CustomizePanel({ open, onClose }: Props) {
  const { prefs, patch, setNavVisible, setTry } = usePrefs();

  if (!open) return null;

  return (
  <>
    <button
      type="button"
      aria-label="Đóng"
      className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]"
      onClick={onClose}
    />
    <aside
      className="fixed left-[240px] top-0 z-50 flex h-full w-[320px] flex-col border-r border-border bg-[#1a1a1a] shadow-2xl"
      role="dialog"
      aria-label="Tùy chỉnh"
    >
      <div className="flex items-center justify-between border-b border-border px-4 py-4">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className={ICON.sm} strokeWidth={ICON.stroke} />
          <h2 className="text-sm font-semibold text-white">Tùy chỉnh</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-2 text-muted hover:bg-card-hover hover:text-white"
        >
          <X className={ICON.sm} strokeWidth={ICON.stroke} />
        </button>
      </div>

      <div className="flex-1 space-y-6 overflow-y-auto px-4 py-4">
        <section>
          <h3 className="mb-3 text-xs font-medium uppercase tracking-wide text-muted">
            Thanh bên
          </h3>
          <ul className="space-y-2">
            {navLabels.map(({ id, label }) => (
              <li
                key={id}
                className="flex items-center justify-between rounded-xl px-2 py-1.5 hover:bg-card-hover"
              >
                <span className="text-sm text-white">{label}</span>
                <Toggle
                  checked={prefs.navVisible[id]}
                  onChange={(v) => setNavVisible(id, v)}
                  label={label}
                />
              </li>
            ))}
          </ul>
        </section>

        <section>
          <h3 className="mb-3 text-xs font-medium uppercase tracking-wide text-muted">
            Giao diện
          </h3>
          <div className="flex gap-2">
            {(
              [
                { v: "comfortable" as Density, label: "Thoáng" },
                { v: "compact" as Density, label: "Chặt" },
              ] as const
            ).map(({ v, label }) => (
              <button
                key={v}
                type="button"
                onClick={() => patch({ density: v })}
                className={`flex-1 rounded-full border py-2 text-sm ${
                  prefs.density === v
                    ? "border-accent/40 bg-accent/10 text-accent"
                    : "border-border text-muted hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </section>

        <section>
          <h3 className="mb-3 text-xs font-medium uppercase tracking-wide text-muted">
            Train mặc định
          </h3>
          <Select
            value={prefs.trainDefaultPreset}
            onChange={(v) =>
              patch({ trainDefaultPreset: v as RunPreset })
            }
            options={[
              { value: "fast", label: "Nhanh" },
              { value: "standard", label: "Chuẩn" },
              { value: "custom", label: "Tùy chỉnh" },
            ]}
          />
        </section>

        <section>
          <h3 className="mb-3 text-xs font-medium uppercase tracking-wide text-muted">
            Thiết bị ưu tiên (UI)
          </h3>
          <Select
            value={prefs.devicePref}
            onChange={(v) => patch({ devicePref: v as DevicePref })}
            options={[
              { value: "auto", label: "Tự động" },
              { value: "cuda", label: "CUDA" },
              { value: "mps", label: "MPS" },
              { value: "cpu", label: "CPU" },
            ]}
          />
          <p className="mt-2 text-xs text-[#666]">
            Gửi lên engine khi hỗ trợ — không đổi phần cứng thật.
          </p>
        </section>

        <section>
          <h3 className="mb-3 text-xs font-medium uppercase tracking-wide text-muted">
            Thử — mặc định
          </h3>
          <div className="space-y-4">
            <Field
              label={`Confidence ${prefs.try.confidence.toFixed(2)}`}
            >
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={prefs.try.confidence}
                onChange={(e) =>
                  setTry({ confidence: Number(e.target.value) })
                }
                className="w-full accent-accent"
              />
            </Field>
            <Field label={`IoU ${prefs.try.iou.toFixed(2)}`}>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={prefs.try.iou}
                onChange={(e) => setTry({ iou: Number(e.target.value) })}
                className="w-full accent-accent"
              />
            </Field>
            <Field label={`Max boxes ${prefs.try.maxBoxes}`}>
              <input
                type="range"
                min={1}
                max={300}
                step={1}
                value={prefs.try.maxBoxes}
                onChange={(e) =>
                  setTry({ maxBoxes: Number(e.target.value) })
                }
                className="w-full accent-accent"
              />
            </Field>
            <Field label={`Kích thước ảnh ${prefs.try.imageSize}`}>
              <input
                type="range"
                min={320}
                max={1280}
                step={32}
                value={prefs.try.imageSize}
                onChange={(e) =>
                  setTry({ imageSize: Number(e.target.value) })
                }
                className="w-full accent-accent"
              />
            </Field>
          </div>
        </section>
      </div>

      <div className="border-t border-border p-4">
        <Button variant="secondary" className="w-full" onClick={onClose}>
          Xong
        </Button>
      </div>
    </aside>
  </>
  );
}

function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs text-muted">{label}</span>
      {children}
    </label>
  );
}
