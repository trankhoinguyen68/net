import type { CatalogModel, LibraryModel } from "../api/types";
import { modelBadgeSize } from "../lib/modelDisplay";
import { Tag } from "./ui";

export function SizeBadge({
  model,
}: {
  model: CatalogModel | LibraryModel;
}) {
  const label = modelBadgeSize(model as CatalogModel);
  if (!label) return null;
  return <Tag>{label}</Tag>;
}