import { FolderKanban, FolderPlus, Plus } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Input,
  LoadingBlock,
  PageHeader,
  Select,
  Textarea,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import {
  loadProjectMeta,
  saveProjectMeta,
  type ProjectMeta,
} from "../lib/preferences";
import { previewCatalog, previewProjects } from "../lib/previewData";

const COLORS = [
  "#3DDC97",
  "#6ea8fe",
  "#f59e0b",
  "#ef4444",
  "#a78bfa",
  "#ec4899",
];

const previewMeta: Record<string, ProjectMeta> = {
  "preview-p1": { color: "#3DDC97", defaultModelId: "yolov8n" },
  "preview-p2": { color: "#6ea8fe", defaultModelId: "mobilenet_v3_small" },
};

export function ProjectsPage() {
  const { engineUp } = useEngineMode();
  const isPreview = !engineUp;
  const { data, error, loading, reload } = useAsync(
    () => api.projects(),
    [],
    engineUp,
  );
  const projects = isPreview ? previewProjects : (data?.projects ?? []);
  const modelOptions = useMemo(
    () => previewCatalog.map((m) => ({ value: m.id, label: m.name })),
    [],
  );

  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [color, setColor] = useState(COLORS[0]);
  const [defaultModelId, setDefaultModelId] = useState("yolov8n");
  const [showForm, setShowForm] = useState(
    () => new URLSearchParams(window.location.search).get("create") === "1",
  );
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [metaVersion, setMetaVersion] = useState(0);
  const meta = useMemo(() => {
    const m = loadProjectMeta();
    return isPreview ? { ...previewMeta, ...m } : m;
  }, [metaVersion, projects.length, isPreview]);

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      if (isPreview) {
        setSubmitError("Engine chưa chạy — chỉ xem trước danh sách.");
        return;
      }
      const p = await api.createProject({
        name: trimmed,
        notes: notes.trim() || undefined,
      });
      saveProjectMeta(p.id, { color, defaultModelId });
      setName("");
      setNotes("");
      setShowForm(false);
      setMetaVersion((v) => v + 1);
      reload();
    } catch (e) {
      setSubmitError(e instanceof Error ? e.message : "Tạo dự án thất bại");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader
        title="Dự án"
        subtitle="Tổ chức dataset, lần train và mô hình theo ngữ cảnh."
        action={
          <div className="flex items-center gap-2">
            {isPreview ? <PreviewBadge /> : null}
            <Button
              variant="secondary"
              className="border-white/20 bg-white text-[#141414] hover:bg-[#e5e5e5]"
              onClick={() => setShowForm(true)}
            >
              <Plus className={ICON.sm} strokeWidth={ICON.stroke} />
              Dự án mới
            </Button>
          </div>
        }
      />

      {engineUp && error ? <ErrorBanner message={error} /> : null}
      {submitError ? <ErrorBanner message={submitError} /> : null}

      {engineUp && loading ? (
        <LoadingBlock />
      ) : (
        <>
          {showForm ? (
            <Card className="mb-6 p-5">
              <h3 className="text-sm font-medium text-white">Tạo dự án</h3>
              <div className="mt-4 space-y-4">
                <Input
                  value={name}
                  onChange={setName}
                  placeholder="Tên dự án"
                />
                <Textarea
                  value={notes}
                  onChange={setNotes}
                  placeholder="Ghi chú (tuỳ chọn)"
                  rows={3}
                />
                <div>
                  <p className="mb-2 text-xs text-muted">Màu dự án</p>
                  <div className="flex flex-wrap gap-2">
                    {COLORS.map((c) => (
                      <button
                        key={c}
                        type="button"
                        aria-label={`Màu ${c}`}
                        onClick={() => setColor(c)}
                        className={`h-8 w-8 rounded-full border-2 ${
                          color === c ? "border-white" : "border-transparent"
                        }`}
                        style={{ backgroundColor: c }}
                      />
                    ))}
                  </div>
                </div>
                <div>
                  <label className="mb-2 block text-xs text-muted">
                    Mô hình mặc định (lưu cục bộ)
                  </label>
                  <Select
                    value={defaultModelId}
                    onChange={setDefaultModelId}
                    options={modelOptions}
                  />
                </div>
                <div className="flex gap-2">
                  <Button
                    variant="primary"
                    disabled={submitting || !name.trim()}
                    onClick={create}
                  >
                    {submitting ? "Đang lưu…" : "Tạo"}
                  </Button>
                  <Button variant="ghost" onClick={() => setShowForm(false)}>
                    Huỷ
                  </Button>
                </div>
              </div>
            </Card>
          ) : null}

          {engineUp && error ? (
            <Button variant="ghost" onClick={reload}>
              Thử lại
            </Button>
          ) : projects.length === 0 ? (
            <EmptyState
              message="Một dự án gom dataset, lần train và model."
              action={
                <Button
                  variant="secondary"
                  className="border border-border"
                  onClick={() => setShowForm(true)}
                >
                  <FolderPlus className={ICON.sm} strokeWidth={ICON.stroke} />
                  Tạo dự án đầu tiên
                </Button>
              }
            />
          ) : (
            <ul className="space-y-3">
              {projects.map((p) => {
                const m: ProjectMeta | undefined = meta[p.id];
                return (
                  <Card key={p.id} className="p-5">
                    <div className="flex items-start gap-3">
                      <span
                        className="mt-1.5 h-3 w-3 shrink-0 rounded-full"
                        style={{
                          backgroundColor: m?.color ?? "#3DDC97",
                        }}
                      />
                      <div className="min-w-0 flex-1">
                        <p className="font-medium text-white">{p.name}</p>
                        {p.notes ? (
                          <p className="mt-2 text-sm text-muted">{p.notes}</p>
                        ) : null}
                        <p className="mt-2 text-xs text-[#888]">
                          Mô hình mặc định:{" "}
                          {m?.defaultModelId ?? "—"}
                        </p>
                        <p className="mt-1 text-xs text-[#666]">
                          {new Date(p.created_at).toLocaleString("vi-VN")}
                        </p>
                      </div>
                      <FolderKanban
                        className={`${ICON.sm} text-muted`}
                        strokeWidth={ICON.stroke}
                      />
                    </div>
                  </Card>
                );
              })}
            </ul>
          )}
        </>
      )}
    </div>
  );
}