import { api } from "../api/client";
import type { LibraryModel } from "../api/types";
import { useAsync } from "../hooks/useAsync";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Pill,
  Tag,
  Button,
} from "../components/ui";

export function LibraryPage() {
  const { data, error, loading, reload } = useAsync(
    () => api.library(),
    [],
  );
  const models = data?.models ?? [];

  const installed = models.filter((m) => m.source === "shop");
  const trained = models.filter((m) => m.source === "trained");

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        title="Thư viện"
        subtitle="Mô hình đã tải từ Shop và mô hình sau train."
      />

      {error ? <ErrorBanner message={error} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : error ? (
        <Button variant="ghost" onClick={reload}>
          Thử lại
        </Button>
      ) : models.length === 0 ? (
        <EmptyState message="Thư viện trống. Tải mô hình từ Shop hoặc hoàn tất một lần train." />
      ) : (
        <div className="space-y-6">
          <ModelSection title="Đã cài từ Shop" items={installed} empty="Chưa có mô hình từ Shop." />
          <ModelSection title="Sau train" items={trained} empty="Chưa có mô hình train." />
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
      <h2 className="mb-3 text-sm font-medium text-muted">{title}</h2>
      {items.length === 0 ? (
        <p className="text-sm text-[#666]">{empty}</p>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          {items.map((m) => (
            <Card key={m.id} className="p-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-medium text-white">{m.name}</p>
                  <p className="mt-1 text-xs text-muted">{m.id}</p>
                </div>
                {m.device_ready ? (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-accent" title="Sẵn sàng" />
                ) : (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-[#555]" />
                )}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                <Tag active>{m.task === "detect" ? "Detect" : "Classify"}</Tag>
                <Pill>{m.size_mb} MB</Pill>
              </div>
            </Card>
          ))}
        </div>
      )}
    </section>
  );
}