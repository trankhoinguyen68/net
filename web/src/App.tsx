import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { PreferencesProvider } from "./lib/preferences";
import { ApiPage } from "./pages/ApiPage";
import { LibraryPage } from "./pages/LibraryPage";
import { DatasetPage } from "./pages/DatasetPage";
import { PackagePage } from "./pages/PackagePage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { ShopPage } from "./pages/ShopPage";
import { TrainPage } from "./pages/TrainPage";
import { BatchPage } from "./pages/BatchPage";
import { ComparePage } from "./pages/ComparePage";
import { TryPage } from "./pages/TryPage";

export function App() {
  return (
    <PreferencesProvider>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<TryPage />} />
          <Route path="so-sanh" element={<ComparePage />} />
          <Route path="hang-loat" element={<BatchPage />} />
          <Route path="shop" element={<ShopPage />} />
          <Route path="train" element={<TrainPage />} />
          <Route path="dataset" element={<DatasetPage />} />
          <Route path="api" element={<ApiPage />} />
          <Route path="library" element={<LibraryPage />} />
          <Route path="package" element={<PackagePage />} />
          <Route path="projects" element={<ProjectsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
    </PreferencesProvider>
  );
}