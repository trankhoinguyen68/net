import {
  ArrowRight,
  ImagePlus,
  Tag,
  Trash2,
  Upload,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useAsync } from "../hooks/useAsync";
import { api } from "../api/client";
import type {
  DatasetDetail,
  DatasetImage,
  DetectLabel,
  Task,
} from "../api/types";
import { PreviewBadge } from "../components/PreviewBadge";
import { ICON } from "../components/icons";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  Input,
  PageHeader,
  Pill,
  Segmented,
  Tag as UiTag,
} from "../components/ui";
import { useEngineMode } from "../hooks/useEngineMode";
import {
  appendPreviewImages,
  createPreviewDataset,
  deletePreviewImage,
  filesToDataUrls,
  getPreviewDataset,
  isClassifyLabeled,
  isDetectLabeled,
  seedScreenshotDemo,
  updatePreviewImage,
} from "../lib/datasetPreviewStore";

type Phase = "setup" | "desk";

function isLabeled(img: DatasetImage, task: Task) {
  return task === "classify" ? isClassifyLabeled(img) : isDetectLabeled(img);
}

function allClassNames(detail: DatasetDetail) {
  const s = new Set<string>();
  for (const img of detail.images) {
    for (const l of img.labels) s.add(l.class_name);
  }
  return [...s];
}

export function DatasetPage() {
  const { engineUp } = useEngineMode();
  const isPreview = !engineUp;
  const [search] = useSearchParams();

  const [phase, setPhase] = useState<Phase>("setup");
  const [name, setName] = useState("");
  const [task, setTask] = useState<Task>("classify");
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [classInput, setClassInput] = useState("");
  const [boxName, setBoxName] = useState("");
  const [filterUnlabeled, setFilterUnlabeled] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const saved = useAsync(() => api.datasets(), [], engineUp && phase === "setup");

  const refreshFromPreview = useCallback(() => {
    setDetail(getPreviewDataset());
  }, []);

  useEffect(() => {
    const demo = search.get("demo");
    if (isPreview && (demo === "classify" || demo === "detect")) {
      void seedScreenshotDemo(demo).then((d) => {
        setDetail(d);
        setPhase("desk");
        const cur =
          demo === "detect"
            ? d.images[0]?.id
            : d.images.find((i) => !isLabeled(i, d.task))?.id ??
              d.images[0]?.id ??
              null;
        setCurrentId(cur ?? null);
      });
    } else if (isPreview) {
      const existing = getPreviewDataset();
      if (existing?.images.length) {
        setDetail(existing);
        setPhase("desk");
        setCurrentId(existing.images[0]?.id ?? null);
      }
    }
  }, [search, isPreview]);

  const thumbnails = useMemo(() => {
    if (!detail) return [];
    let list = detail.images;
    if (filterUnlabeled) {
      list = list.filter((i) => !isLabeled(i, detail.task));
    }
    return list;
  }, [detail, filterUnlabeled]);

  const current = detail?.images.find((i) => i.id === currentId) ?? null;

  const labeledCount = detail
    ? detail.images.filter((i) => isLabeled(i, detail.task)).length
    : 0;
  const total = detail?.images.length ?? 0;

  const chips = detail ? allClassNames(detail) : [];
  const readOnly = saved.data?.datasets.some((d) => d.id === detail?.id && d.sample);

  const openDataset = async (id: string) => {
    const full = await api.dataset(id);
    full.images = full.images.map((img) => ({
      ...img, url: api.datasetImageUrl(id, img.id),
    }));
    setDetail(full);
    setClassInput("");
    setBoxName("");
    setFilterUnlabeled(false);
    setCurrentId(full.images.find((img) => !isLabeled(img, full.task))?.id ?? full.images[0]?.id ?? null);
    setPhase("desk");
  };

  const loadDataset = async (source: File | string) => {
    setUploading(true);
    setError(null);
    try {
      const id = typeof source === "string"
        ? source
        : (await api.importDataset({ name: name.trim(), task }, source)).id;
      await openDataset(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Không mở được dataset");
    } finally {
      setUploading(false);
    }
  };

  const startUpload = async (files: FileList | File[]) => {
    const list = Array.from(files).filter((f) => f.type.startsWith("image/"));
    if (!list.length || !name.trim()) return;
    setUploading(true);
    setError(null);
    try {
      if (isPreview) {
        let d = getPreviewDataset();
        if (!d || d.name !== name.trim() || d.task !== task) {
          d = await createPreviewDataset(name.trim(), task);
        }
        const imgs = await filesToDataUrls(list);
        appendPreviewImages(imgs);
        const updated = getPreviewDataset()!;
        setDetail(updated);
        setPhase("desk");
        setCurrentId(
          updated.images.find((i) => !isLabeled(i, task))?.id ??
            updated.images[0]?.id ??
            null,
        );
      } else {
        const ds = await api.createDataset({ name: name.trim(), task });
        await api.uploadDatasetImages(ds.id, list);
        await openDataset(ds.id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Không tạo được dataset");
    } finally {
      setUploading(false);
    }
  };

  const saveImage = async (image: DatasetImage) => {
    if (!detail) return;
    if (isPreview) {
      updatePreviewImage(image);
      refreshFromPreview();
      setDetail(getPreviewDataset());
    } else {
      const updated = await api.putImageLabels(
        detail.id,
        image.id,
        image.labels,
      );
      const url = api.datasetImageUrl(detail.id, image.id);
      const merged = { ...updated, url };
      setDetail({
        ...detail,
        images: detail.images.map((i) => (i.id === image.id ? merged : i)),
        classes: Array.from(new Set(
          detail.images.flatMap((im) =>
            im.id === image.id ? image.labels : im.labels,
          ).map((l) => l.class_name),
        )),
      });
    }
  };

  const persistImage = async (image: DatasetImage) => {
    setError(null);
    try {
      await saveImage(image);
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : "Không lưu được nhãn");
      return false;
    }
  };

  const labelClassify = async (className: string) => {
    if (!current || !detail || !className.trim()) return;
    const next = {
      ...current,
      labels: [{ class_name: className.trim() }],
    };
    if (!await persistImage(next)) return;
    const nextId = nextUnlabeled(detail, current.id);
    setCurrentId(nextId);
    setClassInput("");
  };

  const nextUnlabeled = (d: DatasetDetail, afterId: string) => {
    const idx = d.images.findIndex((i) => i.id === afterId);
    const rest = [...d.images.slice(idx + 1), ...d.images.slice(0, idx)];
    return rest.find((i) => !isLabeled(i, d.task))?.id ?? null;
  };

  const goNextImage = () => {
    if (!detail || !currentId) return;
    setCurrentId(nextUnlabeled(detail, currentId));
  };

  const removeImage = async (imageId: string) => {
    if (!detail) return;
    if (isPreview) {
      deletePreviewImage(imageId);
      refreshFromPreview();
      const d = getPreviewDataset();
      setDetail(d);
      if (currentId === imageId) setCurrentId(d?.images[0]?.id ?? null);
    } else {
      try {
        await api.deleteDatasetImage(detail.id, imageId);
        await openDataset(detail.id);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Không xóa được ảnh");
      }
    }
  };

  if (phase === "setup") {
    return (
      <div className="mx-auto max-w-2xl">
        <PageHeader
          title="Dữ liệu"
          subtitle="Gom ảnh và gắn nhãn — như dán nhãn lên từng tấm."
          action={isPreview ? <PreviewBadge /> : null}
        />
        {error ? <ErrorBanner message={error} /> : null}
        <Card className="space-y-4 p-6">
          <Input
            value={name}
            onChange={setName}
            placeholder="Tên dataset"
          />
          <Segmented
            value={task}
            onChange={(v) => setTask(v as Task)}
            options={[
              { value: "classify", label: "Classify" },
              { value: "detect", label: "Detect" },
            ]}
          />
          <DropZone
            onFiles={(f) => void startUpload(f)}
            disabled={uploading || !name.trim()}
          />
          {engineUp && (
            <label className="block text-sm text-muted">
              Hoặc nhập ZIP {task === "detect" ? "theo định dạng YOLO" : "theo thư mục lớp"}
              <input type="file" accept=".zip" disabled={uploading || !name.trim()}
                className="mt-2 block w-full file:mr-3 file:cursor-pointer file:rounded-lg file:bg-accent file:px-3 file:py-2 file:text-black"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void loadDataset(file);
                  e.target.value = "";
                }} />
            </label>
          )}
        </Card>
        {saved.error && <ErrorBanner message={saved.error} />}
        {saved.data?.datasets.length ? (
          <section className="mt-7 space-y-2">
            <h2 className="text-sm font-medium">Mở lại dataset</h2>
            {saved.data.datasets.map((ds) => (
              <button type="button" key={ds.id} disabled={uploading}
                onClick={() => void loadDataset(ds.id)}
                className="flex w-full items-center justify-between gap-3 rounded-xl border border-border p-4 text-left text-sm hover:border-accent">
                <span className="truncate">{ds.name}</span>
                <span className="shrink-0 text-muted">{ds.task} · {ds.images} ảnh · {ds.classes} lớp</span>
              </button>
            ))}
          </section>
        ) : null}
      </div>
    );
  }

  if (!detail) {
    return <LoadingEmpty />;
  }

  return (
    <div className="flex h-[calc(100vh-7rem)] flex-col">
      <PageHeader
        title={detail.name}
        subtitle={`${detail.task === "classify" ? "Classify" : "Detect"} · ${labeledCount}/${total} đã gắn nhãn`}
        action={isPreview ? <PreviewBadge /> : (
          <div className="flex flex-wrap gap-4 text-sm text-accent">
            <button type="button" onClick={() => { setError(null); setPhase("setup"); }}>Danh sách</button>
            <a href={`/api/datasets/${encodeURIComponent(detail.id)}/export`} download>Xuất ZIP</a>
            <Link to={`/train?dataset=${encodeURIComponent(detail.id)}`}>Train →</Link>
          </div>
        )}
      />
      {error ? <ErrorBanner message={error} /> : null}

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Pill>
          <Tag className={ICON.sm} strokeWidth={ICON.stroke} />
          {labeledCount}/{total} đã gắn nhãn
        </Pill>
        <button
          type="button"
          onClick={() => setFilterUnlabeled((v) => !v)}
          className={`rounded-full px-3 py-1 text-xs ${
            filterUnlabeled
              ? "bg-accent/15 text-accent"
              : "bg-[#333] text-muted"
          }`}
        >
          Chưa gắn
        </button>
      </div>

      <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-[200px_1fr]">
        <Card className="flex flex-col overflow-hidden">
          <div className="border-b border-border px-3 py-2 text-xs text-muted">
            Ảnh
          </div>
          <ul className="flex-1 space-y-1 overflow-y-auto p-2">
            {thumbnails.map((img) => (
              <li key={img.id}>
                <button
                  type="button"
                  onClick={() => setCurrentId(img.id)}
                  className={`relative w-full overflow-hidden rounded-lg border ${
                    currentId === img.id
                      ? "border-accent"
                      : "border-transparent"
                  }`}
                >
                  <img
                    src={img.url}
                    alt=""
                    className="aspect-square w-full object-cover"
                  />
                  {!isLabeled(img, detail.task) ? (
                    <span className="absolute right-1 top-1 h-2 w-2 rounded-full bg-amber-400" />
                  ) : null}
                </button>
              </li>
            ))}
          </ul>
        </Card>

        <Card className="flex min-h-0 flex-col overflow-hidden p-4">
          {!current ? (
            <EmptyState message="Chọn ảnh bên trái." />
          ) : readOnly ? (
            <div className="flex min-h-0 flex-col gap-3">
              <p className="text-sm text-muted">Mẫu chỉ đọc. Xuất ZIP rồi nhập lại để chỉnh sửa bản sao.</p>
              <img className="min-h-0 flex-1 object-contain" src={current.url} alt={current.name} />
              <p>{current.labels.map((l) => l.class_name).join(", ")}</p>
            </div>
          ) : detail.task === "classify" ? (
            <ClassifyDesk
              image={current}
              chips={chips}
              classInput={classInput}
              onClassInput={setClassInput}
              onChip={(c) => void labelClassify(c)}
              onSubmit={() => void labelClassify(classInput)}
            />
          ) : (
            <DetectDesk
              key={current.id}
              image={current}
              chips={chips}
              boxName={boxName}
              onBoxName={setBoxName}
              onSave={async (labels) => {
                await persistImage({ ...current, labels });
              }}
              onNext={goNextImage}
              onDeleteBox={(idx) => {
                const labels = current.labels.filter((_, i) => i !== idx);
                void persistImage({ ...current, labels });
              }}
              onDeleteImage={() => void removeImage(current.id)}
            />
          )}
        </Card>
      </div>
    </div>
  );
}

function DropZone({
  onFiles,
  disabled,
}: {
  onFiles: (f: FileList) => void;
  disabled?: boolean;
}) {
  const ref = useRef<HTMLInputElement>(null);
  return (
    <div
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length) onFiles(e.dataTransfer.files);
      }}
      className="flex flex-col items-center rounded-2xl border-2 border-dashed border-border py-16 text-center"
    >
      <input
        ref={ref}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => e.target.files && onFiles(e.target.files)}
      />
      <Upload className="mb-3 h-10 w-10 text-muted" strokeWidth={ICON.stroke} />
      <p className="text-sm text-muted">Thả ảnh vào đây</p>
      <Button
        variant="primary"
        className="mt-4"
        disabled={disabled}
        onClick={() => ref.current?.click()}
      >
        <ImagePlus className={ICON.sm} strokeWidth={ICON.stroke} />
        Chọn ảnh
      </Button>
    </div>
  );
}

function ClassifyDesk({
  image,
  chips,
  classInput,
  onClassInput,
  onChip,
  onSubmit,
}: {
  image: DatasetImage;
  chips: string[];
  classInput: string;
  onClassInput: (v: string) => void;
  onChip: (c: string) => void;
  onSubmit: () => void;
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-1 items-center justify-center bg-[#0a0a0a] p-4">
        <img
          src={image.url}
          alt=""
          className="max-h-[min(52vh,520px)] max-w-full object-contain"
        />
      </div>
      <div className="mt-4 space-y-3">
        <p className="text-xs text-muted">Gắn nhãn cho ảnh này</p>
        <div className="flex flex-wrap gap-2">
          {chips.map((c) => (
            <button key={c} type="button" onClick={() => onChip(c)}>
              <UiTag active>{c}</UiTag>
            </button>
          ))}
        </div>
        <div className="flex gap-2">
          <div
            className="flex-1"
            onKeyDown={(e) => {
              if (e.key === "Enter") onSubmit();
            }}
          >
            <Input
              value={classInput}
              onChange={onClassInput}
              placeholder="Tên lớp, Enter để lưu"
            />
          </div>
          <Button variant="primary" onClick={onSubmit}>
            Lưu
          </Button>
        </div>
      </div>
    </div>
  );
}

function DetectDesk({
  image,
  chips,
  boxName,
  onBoxName,
  onSave,
  onNext,
  onDeleteBox,
  onDeleteImage,
}: {
  image: DatasetImage;
  chips: string[];
  boxName: string;
  onBoxName: (v: string) => void;
  onSave: (labels: DatasetImage["labels"]) => void;
  onNext: () => void;
  onDeleteBox: (idx: number) => void;
  onDeleteImage: () => void;
}) {
  const frameRef = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const [pending, setPending] = useState<DetectLabel | null>(null);

  const labels = image.labels as DetectLabel[];

  const toNorm = useCallback((clientX: number, clientY: number) => {
    const frame = frameRef.current;
    if (!frame) return null;
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = (clientX - rect.left) / rect.width;
    const y = (clientY - rect.top) / rect.height;
    return {
      x: Math.min(1, Math.max(0, x)),
      y: Math.min(1, Math.max(0, y)),
    };
  }, []);

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    const p = toNorm(e.clientX, e.clientY);
    if (!p) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
  };

  const onPointerMove = (e: ReactPointerEvent) => {
    if (!drag) return;
    const p = toNorm(e.clientX, e.clientY);
    if (!p) return;
    setDrag({ ...drag, x1: p.x, y1: p.y });
  };

  const onPointerUp = () => {
    if (!drag) return;
    const x = Math.min(drag.x0, drag.x1);
    const y = Math.min(drag.y0, drag.y1);
    const w = Math.abs(drag.x1 - drag.x0);
    const h = Math.abs(drag.y1 - drag.y0);
    setDrag(null);
    if (w < 0.02 || h < 0.02) return;
    setPending({ class_name: boxName || "", x, y, w, h });
  };

  const commitBox = () => {
    if (!pending || !boxName.trim()) return;
    const next = [
      ...labels,
      { ...pending, class_name: boxName.trim() },
    ];
    onSave(next);
    setPending(null);
    onBoxName("");
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-1 items-center justify-center bg-[#0a0a0a] p-4">
        <div
          ref={frameRef}
          className="relative max-h-[min(48vh,480px)] max-w-full cursor-crosshair touch-none"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
        >
        <img
          src={image.url}
          alt=""
          className="block max-h-[min(48vh,480px)] max-w-full select-none pointer-events-none"
          draggable={false}
        />
        <svg className="pointer-events-none absolute inset-0 h-full w-full text-accent">
          {labels.map((b, i) => (
            <g key={i}>
              <rect
                x={`${b.x * 100}%`}
                y={`${b.y * 100}%`}
                width={`${b.w * 100}%`}
                height={`${b.h * 100}%`}
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <text
                x={`${b.x * 100}%`}
                y={`${b.y * 100}%`}
                fill="currentColor"
                fontSize="11"
                dy="-4"
              >
                {b.class_name}
              </text>
            </g>
          ))}
          {drag ? (
            <rect
              x={`${Math.min(drag.x0, drag.x1) * 100}%`}
              y={`${Math.min(drag.y0, drag.y1) * 100}%`}
              width={`${Math.abs(drag.x1 - drag.x0) * 100}%`}
              height={`${Math.abs(drag.y1 - drag.y0) * 100}%`}
              fill="rgba(228,242,90,0.16)"
              stroke="currentColor"
              strokeDasharray="4"
            />
          ) : null}
        </svg>
        </div>
      </div>
      {pending ? (
        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-border bg-[#1a1a1a] p-3">
          <span className="text-xs text-muted">Tên món</span>
          <Input
            value={boxName}
            onChange={onBoxName}
            placeholder="vd: xe máy"
            className="max-w-[200px]"
          />
          <Button variant="primary" onClick={commitBox}>
            Lưu box
          </Button>
        </div>
      ) : null}
      <ul className="mt-3 space-y-1 text-sm">
        {labels.map((b, i) => (
          <li key={i} className="flex items-center justify-between gap-2">
            <span>
              {b.class_name} ({(b.w * 100).toFixed(0)}×{(b.h * 100).toFixed(0)}%)
            </span>
            <button type="button" onClick={() => onDeleteBox(i)} className="text-muted hover:text-red-400">
              <Trash2 className={ICON.sm} strokeWidth={ICON.stroke} />
            </button>
          </li>
        ))}
      </ul>
      <div className="mt-3 flex flex-wrap gap-2">
        {chips.map((c) => (
          <button key={c} type="button" onClick={() => onBoxName(c)}>
            <UiTag>{c}</UiTag>
          </button>
        ))}
      </div>
      <div className="mt-4 flex gap-2">
        <Button
          variant="primary"
          disabled={labels.length === 0}
          onClick={onNext}
        >
          Ảnh tiếp
          <ArrowRight className={ICON.sm} strokeWidth={ICON.stroke} />
        </Button>
        <Button variant="ghost" onClick={onDeleteImage}>
          Xóa ảnh
        </Button>
      </div>
    </div>
  );
}

function LoadingEmpty() {
  return (
    <div className="py-12 text-center text-muted">Đang tải dataset…</div>
  );
}
