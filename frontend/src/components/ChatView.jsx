import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Text } from "@astryxdesign/core/Text";
import { Avatar } from "@astryxdesign/core/Avatar";
import { Button } from "@astryxdesign/core/Button";
import { Spinner } from "@astryxdesign/core/Spinner";
import { useRef, useState } from "react";
import { DocumentTextIcon, DocumentDuplicateIcon, MagnifyingGlassIcon } from "@heroicons/react/24/outline";
import {
  ChatComposer,
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  ChatMessageMetadata,
} from "@astryxdesign/core/Chat";
import AnswerText from "./AnswerText.jsx";

const METHOD_LABEL = { hybrid: "Hybrid search", dense: "Dense search", bm25: "BM25 search" };

/** One line that says how the passages were chosen. */
function describeRetrieval(message) {
  const documents = new Set((message.sources || []).map((s) => s.doc_id ?? s.source)).size;
  const noun = documents === 1 ? "document" : "documents";
  if (message.mode === "page") return `PDF page ${message.sources[0]?.page}`;
  if (message.mode === "batched") return `Reviewed ${documents} ${noun} in batches`;
  if (message.mode === "full") return message.truncated ? "Beginning of the selection" : `Read ${documents} ${noun} in full`;
  if (message.mode === "per_document") return `Selected passages from ${documents} ${noun}`;
  return `${METHOD_LABEL[message.settings?.method] ?? "Search"}, top ${message.sources?.length ?? 0}`;
}

function Assistant({ message, index, activeEvidence, onCite, onOpenSources }) {
  const isActive = activeEvidence?.message === index;
  const activeSource = isActive ? activeEvidence.source : null;
  const sources = message.sources || [];
  const seconds = (message.latency?.total ?? 0) / 1000;

  return (
    <ChatMessage sender="assistant" avatar={<Avatar name="Assistant" size="md" />}>
      <ChatMessageBubble variant="ghost">
        <AnswerText
          text={message.text}
          sourceCount={sources.length}
          activeSource={activeSource}
          onCite={(source) => onCite(index, source)}
        />
      </ChatMessageBubble>
      {message.truncated && (
        <ChatMessageBubble variant="ghost">
          <Text type="supporting" color="secondary">
            Only part of the selected text was reviewed. Totals and comparisons may be incomplete.
            Select fewer or shorter documents to review them in full.
          </Text>
        </ChatMessageBubble>
      )}
      <ChatMessageMetadata
        footer={
          <div className="answer-meta">
            {sources.length > 0 && (
              <Button variant="ghost" size="sm"
                label={`View ${sources.length} ${sources.length === 1 ? "source" : "sources"}`}
                onClick={() => onOpenSources(index)} />
            )}
            <span>{seconds.toFixed(1)}s</span>
            {sources.length > 0 && message.reason && (
              <details>
                <summary>{message.settings.scope === "auto" ? "Auto / " : ""}{describeRetrieval(message)}</summary>
                <p>{message.reason} Retrieval took {Math.round(message.latency?.retrieval ?? 0)} ms.</p>
              </details>
            )}
          </div>
        }
      />
    </ChatMessage>
  );
}

export default function ChatView({ messages, asking, documents, selected, scope, llmConfigured,
                                   activeEvidence, onAsk, onCite, onOpenSources, onOpenSidebar }) {
  const [draft, setDraft] = useState("");
  const composerRef = useRef(null);
  const hasDocuments = documents.length > 0;
  const count = selected.length || documents.length;
  const selection = count === 1
    ? documents.find(doc => !selected.length || selected.includes(doc.id))?.source
    : selected.length ? `${count} of ${documents.length} PDFs selected` : `All ${count} PDFs`;
  const prompts = scope === "top_k"
    ? ["What is the main topic?", "What examples are given?"]
    : ["Summarize the main points.", count > 1 ? "Compare the documents. Where do they differ?" : "Explain page 1 in plain language."];
  const composer = (
    <ChatComposer
      ref={composerRef}
      value={draft}
      onChange={setDraft}
      onSubmit={onAsk}
      elevation="none"
      isDisabled={!hasDocuments || asking || !llmConfigured}
      placeholder={!llmConfigured ? "Set GROQ_API_KEY in .env to enable answers"
        : hasDocuments ? "Ask a question…" : "Add a PDF first"}
      footerActions={hasDocuments && <span className="selection" title={selection}>{selection}</span>}
    />
  );

  if (!messages.length && !asking) {
    return (
      <section className="start-view">
        <div className="start-content">
          <h2>{hasDocuments ? "Ask your documents" : "Start with a PDF"}</h2>
          <p>{hasDocuments
            ? "Select a citation in an answer to read the original passage."
            : "Upload a PDF with selectable text to ask questions and check the sources."}</p>
          {hasDocuments ? composer : onOpenSidebar
            ? <Button label="Add a PDF" onClick={onOpenSidebar} />
            : <p>Use the upload area under Documents.</p>}
          {hasDocuments && llmConfigured && (
            <div className="examples" role="group" aria-label="Example questions" style={{ visibility: draft ? "hidden" : "visible" }}>
              {prompts.map((prompt, i) => {
                const PromptIcon = i === 0 ? DocumentTextIcon : count > 1 ? DocumentDuplicateIcon : MagnifyingGlassIcon;
                return (
                  <button key={prompt} type="button" onClick={() => {
                    setDraft(prompt);
                    composerRef.current?.querySelector('[contenteditable="true"]')?.focus();
                  }}>
                    <PromptIcon aria-hidden="true" />{prompt}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>
    );
  }

  return (
    <VStack style={{ flex: 1, width: "100%", minWidth: 0, height: "100%" }}>
    <ChatLayout density="balanced" style={{ flex: 1, minHeight: 0 }} composer={composer}>
        <ChatMessageList>
          {messages.map((message, i) => {
            if (message.role === "user") {
              return (
                <ChatMessage key={i} sender="user">
                  <ChatMessageBubble>{message.text}</ChatMessageBubble>
                </ChatMessage>
              );
            }
            if (message.role === "error") {
              return (
                <ChatMessage key={i} sender="assistant" avatar={<Avatar name="Assistant" size="md" />}>
                  <div className="error-note" role="alert">
                    <Text type="label" color="inherit">Could not get an answer</Text>
                    <Text color="inherit">{message.text}</Text>
                  </div>
                </ChatMessage>
              );
            }
            return (
              <Assistant
                key={i}
                index={i}
                message={message}
                activeEvidence={activeEvidence}
                onCite={onCite}
                onOpenSources={onOpenSources}
              />
            );
          })}
          {asking && (
            <ChatMessage sender="assistant" avatar={<Avatar name="Assistant" size="md" />}>
              <ChatMessageBubble variant="ghost">
                <HStack gap={2} vAlign="center">
                  <Spinner size="sm" aria-label="Searching" />
                  <Text color="secondary">Searching your documents</Text>
                </HStack>
              </ChatMessageBubble>
            </ChatMessage>
          )}
        </ChatMessageList>
    </ChatLayout>
    </VStack>
  );
}
