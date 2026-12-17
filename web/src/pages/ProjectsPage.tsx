import { FolderPlus } from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Input,
  LoadingBlock,
  PageHeader,
  Textarea,
} from "../components/ui";

export function ProjectsPage() {
  const { data, error, loading, reload } = useAsync(
    () => api.projects(),
    [],
  );
  const projects = data?.projects ?? [];
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [showForm, setShowForm] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      await api.createProject({
        name: trimmed,
        notes: notes.trim() || undefined,
      });
      setName("");
      setNotes("");
      setShowForm(false);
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
          <Button
            variant="secondary"
            className="border-white/20 bg-white text-[#141414] hover:bg-[#e5e5e5]"
            onClick={() => setShowForm(true)}
          >
            + Dự án mới
          </Button>
        }
      />

      {error ? <ErrorBanner message={error} /> : null}
      {submitError ? <ErrorBanner message={submitError} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : (
        <>
          {showForm ? (
            <Card className="mb-6 p-5">
              <h3 className="text-sm font-medium text-white">Tạo dự án</h3>
              <div className="mt-4 space-y-3">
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

          {error ? (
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
                  <FolderPlus className="h-4 w-4" />
                  Tạo dự án đầu tiên
                </Button>
              }
            />
          ) : (
            <ul className="space-y-3">
              {projects.map((p) => (
                <Card key={p.id} className="p-5">
                  <p className="font-medium text-white">{p.name}</p>
                  {p.notes ? (
                    <p className="mt-2 text-sm text-muted">{p.notes}</p>
                  ) : null}
                  <p className="mt-2 text-xs text-[#666]">
                    {new Date(p.created_at).toLocaleString("vi-VN")}
                  </p>
                </Card>
              ))}
            </ul>
          )}
        </>
      )}
    </div>
  );
}