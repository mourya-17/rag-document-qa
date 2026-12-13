import { useCallback, useEffect, useState } from "react";
import { HStack, Layout, LayoutContent, LayoutHeader, LayoutPanel, StackItem } from "@astryxdesign/core/Layout";
import { Heading } from "@astryxdesign/core/Heading";
import { Button } from "@astryxdesign/core/Button";
import { Icon } from "@astryxdesign/core/Icon";
import { Banner } from "@astryxdesign/core/Banner";
import { Drawer } from "@astryxdesign/core/Drawer";
import { Bars3Icon, BookOpenIcon, XMarkIcon } from "@heroicons/react/24/outline";
import { askQuestion, deleteDocument, getHealth, listDocuments, uploadDocument } from "./api.js";
import { useMediaQuery } from "./hooks/useMediaQuery.js";
import Sidebar from "./components/Sidebar.jsx";
import ChatView from "./components/ChatView.jsx";
import EvidencePanel from "./components/EvidencePanel.jsx";

const DEFAULT_SETTINGS = { strategy: "recursive", method: "hybrid", k: 5, useRerank: false, scope: "auto" };

export default function App() {
  const showSidebar = useMediaQuery("(min-width: 860px)");
  const showEvidence = useMediaQuery("(min-width: 1240px)");

  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selected, setSelected] = useState([]);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [messages, setMessages] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [banner, setBanner] = useState(null);
  const [uploadErrors, setUploadErrors] = useState([]);
  const [evidence, setEvidence] = useState(null); // { message, source }
  const [sidebarDrawer, setSidebarDrawer] = useState(false);
  const [evidenceDrawer, setEvidenceDrawer] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([getHealth(), listDocuments()]);
      setHealth(h);
      setDocuments(docs);
      setSelected((current) => current.filter((id) => docs.some((d) => d.id === id)));
      setBanner(null);
    } catch (err) {
      setHealth(null);
      setBanner(err.message);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleUpload = async (files) => {
    setUploading(true);
    setUploadErrors([]);
    try {
      for (const file of files) {
        try {
          await uploadDocument(file);
        } catch (err) {
          setUploadErrors((errors) => [...errors, `Could not index ${file.name}: ${err.message}`]);
        }
      }
      await refresh();
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id) => {
    try {
      await deleteDocument(id);
      await refresh();
    } catch (err) {
      setBanner(err.message);
    }
  };

  const toggleSelected = (id) =>
    setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  const handleAsk = async (question) => {
    const index = messages.length + 1; // position the answer will take (after the user message)
    setMessages((cur) => [...cur, { role: "user", text: question }]);
    setAsking(true);
    try {
      const result = await askQuestion({
        question,
        scope: settings.scope,
        strategy: settings.strategy,
        method: settings.method,
        k: settings.k,
        use_rerank: settings.useRerank,
        doc_ids: selected.length ? selected : null,
      });
      setMessages((cur) => [
        ...cur,
        {
          role: "assistant",
          text: result.answer,
          sources: result.sources || [],
          latency: result.latency_ms,
          mode: result.mode,
          reason: result.reason,
          truncated: Boolean(result.truncated),
          settings: { ...settings },
        },
      ]);
      setEvidence({ message: index, source: null });
    } catch (err) {
      setMessages((cur) => [...cur, { role: "error", text: err.message }]);
    } finally {
      setAsking(false);
    }
  };

  const handleCite = (messageIndex, sourceIndex) => {
    setEvidence({ message: messageIndex, source: sourceIndex });
    if (!showEvidence) setEvidenceDrawer(true);
  };

  const handleOpenSources = (messageIndex) => {
    setEvidence({ message: messageIndex, source: null });
    if (!showEvidence) setEvidenceDrawer(true);
  };

  const evidenceMessage = evidence ? messages[evidence.message] : null;

  const sidebar = (
    <Sidebar
      documents={documents}
      selected={selected}
      uploading={uploading}
      settings={settings}
      rerankAvailable={Boolean(health?.rerank_available)}
      onUpload={handleUpload}
      onDelete={handleDelete}
      onToggle={toggleSelected}
      onSettings={setSettings}
    />
  );
  const evidencePanel = <EvidencePanel message={evidenceMessage} activeSource={evidence?.source ?? null} />;

  return (
    <div className="workspace">
      <Layout
        height="fill"
        header={
          <>
            <LayoutHeader hasDivider padding={3} label="Application header">
              <HStack gap={3} vAlign="center" width="100%">
                {!showSidebar && (
                  <Button
                    variant="ghost"
                    isIconOnly
                    label="Open documents and settings"
                    icon={<Icon icon={Bars3Icon} size="sm" />}
                    onClick={() => setSidebarDrawer(true)}
                  />
                )}
                {showSidebar && <BookOpenIcon className="book-mark" aria-hidden="true" />}
                <StackItem size="fill">
                  <Heading level={1} weight="semibold">Document Q&amp;A</Heading>
                </StackItem>
                <span className="connection" role="status">
                  {health ? "Connected" : banner ? "Offline" : "Connecting…"}
                </span>
              </HStack>
            </LayoutHeader>
            {uploadErrors.length > 0 && (
              <Banner
                container="section"
                status="error"
                title={uploadErrors.join(" ")}
                isDismissable
                onDismiss={() => setUploadErrors([])}
              />
            )}
            {banner && (
              <Banner
                container="section"
                status="error"
                title={banner}
                isDismissable
                onDismiss={() => setBanner(null)}
              />
            )}
          </>
        }
        start={
          showSidebar ? (
            <LayoutPanel width={300} hasDivider padding={4} label="Documents and settings">
              {sidebar}
            </LayoutPanel>
          ) : null
        }
        content={
          <LayoutContent role="main" padding={0}>
            <ChatView
              messages={messages}
              asking={asking}
              documents={documents}
              selected={selected}
              scope={settings.scope}
              llmConfigured={health ? health.llm_configured : true}
              activeEvidence={evidence}
              onAsk={handleAsk}
              onCite={handleCite}
              onOpenSources={handleOpenSources}
              onOpenSidebar={showSidebar ? null : () => setSidebarDrawer(true)}
            />
          </LayoutContent>
        }
        end={
          showEvidence && evidenceMessage?.sources?.length ? (
            <LayoutPanel width={380} hasDivider padding={4} label="Sources">
              {evidencePanel}
            </LayoutPanel>
          ) : null
        }
      />

      <Drawer isOpen={sidebarDrawer && !showSidebar} onOpenChange={setSidebarDrawer} side="start" width={340} label="Documents and settings" padding={4}>
        <button type="button" className="drawer-close" aria-label="Close documents and settings" onClick={() => setSidebarDrawer(false)}>
          <XMarkIcon aria-hidden="true" />
        </button>
        {sidebar}
      </Drawer>
      <Drawer isOpen={evidenceDrawer && !showEvidence} onOpenChange={setEvidenceDrawer} side="end" width={440} label="Sources" padding={4}>
        <button type="button" className="drawer-close" aria-label="Close sources" onClick={() => setEvidenceDrawer(false)}>
          <XMarkIcon aria-hidden="true" />
        </button>
        {evidencePanel}
      </Drawer>
    </div>
  );
}
