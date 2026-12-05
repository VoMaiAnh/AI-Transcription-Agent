import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { FeedbackProvider } from "./components/feedback/Feedback";
import { Layout } from "./components/layout/Layout";
import {
  ArchivePage,
  DashboardPage,
  DubbingStudioPage,
  LiveEditorPage,
  StatusPage,
  TTSPage,
} from "./pages";

function App() {
  return (
    <BrowserRouter>
      <FeedbackProvider>
        <Layout>
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/editor" element={<LiveEditorPage />} />
            <Route
              path="/editor/:transcriptionId"
              element={<LiveEditorPage />}
            />
            <Route path="/studio" element={<DubbingStudioPage />} />
            <Route
              path="/studio/:transcriptionId"
              element={<DubbingStudioPage />}
            />
            <Route path="/archive" element={<ArchivePage />} />
            <Route path="/status" element={<StatusPage />} />
            <Route
              path="/subtitles"
              element={<Navigate to="/studio" replace />}
            />
            <Route path="/tts" element={<TTSPage />} />
            <Route
              path="/history"
              element={<Navigate to="/archive" replace />}
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </FeedbackProvider>
    </BrowserRouter>
  );
}

export default App;
