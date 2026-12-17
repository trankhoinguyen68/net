import { Check, Copy } from "lucide-react";
import { useState } from "react";
import { api } from "../api/client";
import { useAsync } from "../hooks/useAsync";
import {
  Button,
  Card,
  ErrorBanner,
  LoadingBlock,
  PageHeader,
  Pill,
} from "../components/ui";

function CopyButton({ text }: { text: string }) {
  const [ok, setOk] = useState(false);
  return (
    <Button
      variant="ghost"
      className="!px-2"
      onClick={() => {
        void navigator.clipboard.writeText(text).then(() => {
          setOk(true);
          setTimeout(() => setOk(false), 2000);
        });
      }}
    >
      {ok ? <Check className="h-4 w-4 text-accent" /> : <Copy className="h-4 w-4" />}
    </Button>
  );
}

function CodeBlock({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto rounded-xl border border-border bg-[#0d0d0d] p-4 font-mono text-xs leading-relaxed text-[#c8c8c8]">
      {children}
    </pre>
  );
}

export function ApiPage() {
  const { data, error, loading, reload } = useAsync(
    () => api.settings(),
    [],
  );

  const base =
    typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8787";
  const token = data?.token ?? "<token>";
  const lan = data?.lan_urls ?? [];

  const curlModels = `curl -s "${base}/v1/models" \\
  -H "Authorization: Bearer ${token}"`;

  const curlInfer = `curl -s -X POST "${base}/v1/infer" \\
  -H "Authorization: Bearer ${token}" \\
  -F "file=@anh.jpg" \\
  -F "model_id=yolov8n"`;

  const curlDownload = `curl -s -OJ "${base}/v1/models/yolov8n/download" \\
  -H "Authorization: Bearer ${token}"`;

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader
        title="API"
        subtitle="Gọi Nét từ script hoặc ứng dụng khác trong LAN."
      />

      {error ? <ErrorBanner message={error} /> : null}

      {loading ? (
        <LoadingBlock />
      ) : error ? (
        <Button variant="ghost" onClick={reload}>
          Thử lại
        </Button>
      ) : (
        <div className="space-y-4">
          <Card className="p-5">
            <h3 className="text-sm font-medium text-white">LAN URLs</h3>
            <p className="mt-1 text-xs text-muted">
              Mở từ máy khác trong cùng mạng
            </p>
            {lan.length === 0 ? (
              <p className="mt-3 text-sm text-muted">Chưa có URL LAN.</p>
            ) : (
              <ul className="mt-3 space-y-2">
                {lan.map((u) => (
                  <li
                    key={u}
                    className="flex items-center justify-between gap-2 rounded-xl bg-[#1a1a1a] px-3 py-2 text-sm"
                  >
                    <code className="truncate">{u}</code>
                    <CopyButton text={u} />
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card className="p-5">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0 flex-1">
                <h3 className="text-sm font-medium text-white">Token</h3>
                <p className="mt-2 truncate font-mono text-xs text-muted">
                  {token}
                </p>
              </div>
              <CopyButton text={token} />
            </div>
            {data?.port ? (
              <Pill className="mt-3">Cổng {data.port}</Pill>
            ) : null}
          </Card>

          <section>
            <h3 className="mb-2 text-sm font-medium text-white">
              GET /v1/models
            </h3>
            <div className="relative">
              <CodeBlock>{curlModels}</CodeBlock>
              <div className="absolute right-2 top-2">
                <CopyButton text={curlModels} />
              </div>
            </div>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-medium text-white">
              POST /v1/infer
            </h3>
            <CodeBlock>{curlInfer}</CodeBlock>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-medium text-white">
              GET /v1/models/&#123;id&#125;/download
            </h3>
            <CodeBlock>{curlDownload}</CodeBlock>
          </section>
        </div>
      )}
    </div>
  );
}