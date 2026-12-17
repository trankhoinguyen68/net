import type { InferResponse, LibraryModel } from "../api/types";
import { PreviewBadge } from "./PreviewBadge";
import { DetectionOverlay } from "./DetectionOverlay";
import { ClassProbBars } from "./ClassProbBars";
import { Card, Pill } from "./ui";
import type { Detection } from "../api/types";

export function CompareResultPane({
  model,
  result,
  preview,
  imageUrl,
  filteredDetections,
  confidence,
  showLabels,
  isPreviewResult,
}: {
  model: LibraryModel | undefined;
  result: InferResponse | null;
  preview: boolean;
  imageUrl: string | null;
  filteredDetections: Detection[];
  confidence: number;
  showLabels: boolean;
  isPreviewResult?: boolean;
}) {
  const title = model?.name ?? "—";

  return (
    <Card className="flex flex-col overflow-hidden p-0">
      <div className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-3">
        <h3 className="truncate text-sm font-medium text-white">{title}</h3>
        {isPreviewResult ? <PreviewBadge /> : null}
        {result ? (
          <>
            <Pill>{result.latency_ms} ms</Pill>
            <Pill className="uppercase">{result.task}</Pill>
          </>
        ) : preview ? (
          <span className="text-xs text-muted">Chờ ảnh và suy luận</span>
        ) : null}
      </div>

      {imageUrl && result?.task === "detect" ? (
        <div className="relative flex justify-center bg-[#0a0a0a] p-3">
          <div className="relative inline-block max-h-[360px] max-w-full">
            <img
              src={imageUrl}
              alt=""
              className="max-h-[360px] max-w-full object-contain"
            />
            <DetectionOverlay
              detections={filteredDetections}
              showLabels={showLabels}
            />
          </div>
        </div>
      ) : imageUrl && result?.task === "classify" ? (
        <div className="flex justify-center bg-[#0a0a0a] p-3">
          <img
            src={imageUrl}
            alt=""
            className="max-h-[200px] max-w-full object-contain"
          />
        </div>
      ) : null}

      <div className="flex-1 p-4">
        {!result ? (
          <p className="text-sm text-muted">Chưa có kết quả.</p>
        ) : result.task === "classify" ? (
          <ClassProbBars classes={result.classes} confidence={confidence} />
        ) : (
          <ul className="max-h-[200px] space-y-1.5 overflow-y-auto text-sm">
            {filteredDetections.length === 0 ? (
              <li className="text-muted">Không còn detection sau lọc.</li>
            ) : (
              filteredDetections.map((d, i) => (
                <li key={i} className="flex justify-between gap-2">
                  <span className="truncate">{d.label}</span>
                  <span className="shrink-0 text-muted">
                    {(d.conf * 100).toFixed(1)}%
                  </span>
                </li>
              ))
            )}
          </ul>
        )}
      </div>
    </Card>
  );
}