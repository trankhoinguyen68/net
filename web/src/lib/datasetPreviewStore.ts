import type {
  DatasetDetail,
  DatasetImage,
  DetectLabel,
  Task,
} from "../api/types";

const KEY = "net.dataset.preview.v1";

export interface PreviewStore {
  detail: DatasetDetail | null;
}

function load(): PreviewStore {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { detail: null };
    return JSON.parse(raw) as PreviewStore;
  } catch {
    return { detail: null };
  }
}

function save(store: PreviewStore) {
  localStorage.setItem(KEY, JSON.stringify(store));
}

export function getPreviewDataset(): DatasetDetail | null {
  return load().detail;
}

export function setPreviewDataset(detail: DatasetDetail) {
  save({ detail });
}

export function clearPreviewDataset() {
  save({ detail: null });
}

export async function createPreviewDataset(name: string, task: Task) {
  const id = `preview-ds-${Date.now()}`;
  const detail: DatasetDetail = {
    id,
    name,
    task,
    classes: [],
    images: [],
  };
  setPreviewDataset(detail);
  return detail;
}

export async function filesToDataUrls(files: File[]): Promise<DatasetImage[]> {
  const reads = files.map(
    (f) =>
      new Promise<DatasetImage>((resolve) => {
        const reader = new FileReader();
        reader.onload = () => {
          resolve({
            id: `img-${crypto.randomUUID().slice(0, 8)}`,
            name: f.name,
            url: String(reader.result),
            labels: [],
          });
        };
        reader.readAsDataURL(f);
      }),
  );
  return Promise.all(reads);
}

export function appendPreviewImages(images: DatasetImage[]) {
  const detail = getPreviewDataset();
  if (!detail) return;
  detail.images.push(...images);
  recalcClasses(detail);
  setPreviewDataset(detail);
}

export function updatePreviewImage(image: DatasetImage) {
  const detail = getPreviewDataset();
  if (!detail) return;
  detail.images = detail.images.map((i) =>
    i.id === image.id ? image : i,
  );
  recalcClasses(detail);
  setPreviewDataset(detail);
}

export function deletePreviewImage(imageId: string) {
  const detail = getPreviewDataset();
  if (!detail) return;
  detail.images = detail.images.filter((i) => i.id !== imageId);
  recalcClasses(detail);
  setPreviewDataset(detail);
}

function recalcClasses(detail: DatasetDetail) {
  const names = new Set<string>();
  for (const img of detail.images) {
    for (const l of img.labels) {
      names.add(l.class_name);
    }
  }
  detail.classes = [...names];
}

export function isClassifyLabeled(img: DatasetImage) {
  return img.labels.some((l) => l.class_name);
}

export function isDetectLabeled(img: DatasetImage) {
  return img.labels.length > 0;
}

export async function seedScreenshotDemo(task: Task) {
  const res = await fetch("/samples/demo.svg");
  const blob = await res.blob();
  const dataUrl = await new Promise<string>((resolve) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.readAsDataURL(blob);
  });

  const images: DatasetImage[] = Array.from({ length: 20 }, (_, i) => ({
    id: `demo-img-${i}`,
    name: `anh-${i + 1}.svg`,
    url: dataUrl,
    labels: [],
  }));

  if (task === "classify") {
    const chips = ["xe", "người", "biển báo"];
    images.forEach((img, i) => {
      if (i < 8) {
        img.labels = [{ class_name: chips[i % chips.length] }];
      }
    });
  } else {
    images[0].labels = [
      {
        class_name: "xe máy",
        x: 0.4,
        y: 0.55,
        w: 0.18,
        h: 0.12,
      } as DetectLabel,
    ];
  }

  const detail: DatasetDetail = {
    id: "preview-demo",
    name: task === "classify" ? "Demo phân loại" : "Demo detect",
    task,
    classes: task === "classify" ? ["xe", "người", "biển báo"] : ["xe máy"],
    images,
  };
  setPreviewDataset(detail);
  return detail;
}