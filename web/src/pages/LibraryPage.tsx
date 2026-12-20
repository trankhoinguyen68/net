import { BookMarked, Cpu } from "lucide-react";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { LibraryModel } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { SizeBadge } from "../components/SizeBadge";
import { ICON } from "../components/icons";
import { canInfer, resolveFamily } from "../lib/modelDisplay";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Pill,
  Tag,
} from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { useEngineMode } from "../hooks/useEngineMode";
import { previewLibrary } from "../lib/previewData";

export function LibraryPage() {
  const { engineUp } = useEngineMode();
  const isPreview = !engineUp;
  const { data, error, loading, reload } = useAsync(
    () => api.library(),
    [],
    engineUp,
  );
  const models = isPreview ? previewLibrary : (data?.models ?? []);

  const installed = models.filter((m) => m.source === "shop");
  const trained = models.filter((m) => m.source === "trained");

  const detectInstalled = useMemo(
    () =>
      [...installed]
        .filter((m) => m.task === "detect")
        .sort((a, b) => a.id.localeCompare(b.id)),
    [installed],
  );
  const classifyInstalled = useMemo(
    () => installed.filter((m) => m.task === "classify"),
    [installed],
  );

  return (
    <div className="mx-auto max-w-[1280px]">
      <PageHeader
        title="Thư viện"
        subtitle={`${installed.length} mô hình từ Shop${trained.length ? ` · ${trained.length} sau train` : ""}.`}
        action={isPreview ? <PreviewBadge /> : null}
      />

      {engineUp && error ? <ErrorBanner message={error} /> : null}

      {engineUp && loading ? (
        <LoadingBlock />
      ) : engineUp && error ? (
        <Button variant="ghost" onClick={reload}>
          Thử lại
        </Button>
      ) : models.length === 0 ? (
        <EmptyState message="Thư viện trống. Tải mô hình từ Shop hoặc hoàn tất một lần train." />
      ) : (
        <div className="space-y-8">
          <ModelSection
            title="Đã cài từ Shop — Detect"
            items={detectInstalled}
            empty="Chưa có mô hình detect."
          />
          <ModelSection
            title="Đã cài từ Shop — Classify"
            items={classifyInstalled}
            empty="Chưa có mô hình classify."
          />
          <ModelSection
            title="Sau train"
            items={trained}
            empty="Chưa có mô hình train."
          />
        </div>
      )}
    </div>
  );
}

function ModelSection({
  title,
  items,
  empty,
}: {
  title: string;
  items: LibraryModel[];
  empty: string;
}) {
  if (items.length === 0) {
    return (
      <section>
        <h2 className="mb-2 flex items-center gap-2 text-sm font-medium text-muted">
          <BookMarked className={ICON.sm} strokeWidth={ICON.stroke} />
          {title}
        </h2>
        <p className="text-sm text-[#666]">{empty}</p>
      </section>
    );
  }

  return (
    <section>
      <h2 className="mb-3 flex items-center gap-2 text-sm font-medium text-white">
        <BookMarked className={ICON.sm} strokeWidth={ICON.stroke} />
        {title}
        <span className="text-muted">({items.length})</span>
      </h2>
      <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
        {items.map((m) => (
          <Card
            key={m.id}
            className="flex flex-col p-3.5 transition-colors hover:border-accent/30 hover:bg-card-hover"
          >
            <div className="flex items-start justify-between gap-1">
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-white">
                  {m.name}
                </p>
                <p className="spec mt-0.5 truncate text-muted">{m.id}</p>
              </div>
              {m.device_ready ? (
                <Cpu
                  className={`${ICON.sm} shrink-0 text-accent`}
                  strokeWidth={ICON.stroke}
                  aria-label="Sẵn sàng"
                />
              ) : (
                <span className="h-2 w-2 shrink-0 rounded-full bg-[#555]" />
              )}
            </div>
            <div className="mt-2 flex flex-wrap gap-1">
              <Tag active>{m.task === "detect" ? "Detect" : "Classify"}</Tag>
              <SizeBadge model={m} />
              <Tag>{resolveFamily(m)}</Tag>
            </div>
            <Pill className="mt-2 self-start text-[10px]">{m.size_mb} MB</Pill>
            {m.device_ready && (
              <div className="mt-3 flex flex-wrap gap-3 border-t border-border pt-3 text-xs text-accent">
                {m.trainable && <Link to={`/train?model=${m.id}`}>Train</Link>}
                {canInfer(m) && <Link to={`/?model=${m.id}`}>Thử</Link>}
                {canInfer(m) && <Link to={`/package?model=${m.id}`}>Đóng gói</Link>}
              </div>
            )}
          </Card>
        ))}
      </div>
    </section>
  );
}