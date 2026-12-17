import { BookMarked, Cpu } from "lucide-react";
import { api } from "../api/client";
import type { LibraryModel } from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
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

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        title="Thư viện"
        subtitle="Mô hình đã tải từ Shop và mô hình sau train."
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
        <div className="space-y-6">
          <ModelSection
            title="Đã cài từ Shop"
            items={installed}
            empty="Chưa có mô hình từ Shop."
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
  return (
    <section>
      <h2 className="mb-3 flex items-center gap-2 text-sm font-medium text-muted">
        <BookMarked className={ICON.sm} strokeWidth={ICON.stroke} />
        {title}
      </h2>
      {items.length === 0 ? (
        <p className="text-sm text-[#666]">{empty}</p>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          {items.map((m) => (
            <Card key={m.id} className="p-4">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate font-medium text-white">{m.name}</p>
                  <p className="mt-1 truncate text-xs text-muted">{m.id}</p>
                </div>
                {m.device_ready ? (
                  <Cpu
                    className={`${ICON.sm} text-accent`}
                    strokeWidth={ICON.stroke}
                    aria-label="Sẵn sàng"
                  />
                ) : (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-[#555]" />
                )}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                <Tag active>{m.task === "detect" ? "Detect" : "Classify"}</Tag>
                <Pill>{m.size_mb} MB</Pill>
                <Pill>{m.source === "shop" ? "Shop" : "Trained"}</Pill>
              </div>
            </Card>
          ))}
        </div>
      )}
    </section>
  );
}
