import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Text } from "@astryxdesign/core/Text";
import { Avatar } from "@astryxdesign/core/Avatar";
import { Button } from "@astryxdesign/core/Button";
import { Spinner } from "@astryxdesign/core/Spinner";
import { EmptyState } from "@astryxdesign/core/EmptyState";
import {
  ChatComposer,
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  ChatMessageMetadata,
  ChatToolCalls,
} from "@astryxdesign/core/Chat";
import AnswerText from "./AnswerText.jsx";

const METHOD_LABEL = { hybrid: "Hybrid search", dense: "Dense search", bm25: "BM25 search" };

/** One line that says how the passages were chosen. */
function describeRetrieval(message) {
  const documents = new Set((message.sources || []).map((s) => s.doc_id ?? s.source)).size;
  const noun = documents === 1 ? "document" : "documents";
  if (message.mode === "batched") return `Reviewed ${documents} ${noun} in batches`;
  if (message.mode === "full") return message.truncated ? "Beginning of the selection" : `Read ${documents} ${noun} in full`;
  if (message.mode === "per_document") return `Selected passages from ${documents} ${noun}`;
  return `${METHOD_LABEL[message.settings?.method] ?? "Search"}, top ${message.sources?.length ?? 0}`;
}

function Assistant({ message, index, activeEvidence, onCite, onOpenSources, showSourcesButton }) {
  const isActive = activeEvidence?.message === index;
  const activeSource = isActive ? activeEvidence.source : null;
  const sources = message.sources || [];
  const seconds = (message.latency?.generation ?? 0) / 1000;

  return (
    <ChatMessage sender="assistant" avatar={<Avatar name="Assistant" size="md" />}>
      {sources.length > 0 && (
        <ChatToolCalls
          calls={[{
            name: "search",
            target: describeRetrieval(message),
            status: "complete",
            duration: `${Math.round(message.latency?.retrieval ?? 0)}ms`,
          }]}
        />
      )}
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
            Try Review all pages or select fewer documents.
          </Text>
        </ChatMessageBubble>
      )}
      <ChatMessageMetadata
        footer={
          <HStack gap={2} vAlign="center">
            <Text type="supporting" color="secondary">
              {sources.length} {sources.length === 1 ? "source" : "sources"} · {seconds.toFixed(1)}s
            </Text>
            {showSourcesButton && sources.length > 0 && (
              <Button variant="ghost" size="sm" label="View sources" onClick={() => onOpenSources(index)} />
            )}
          </HStack>
        }
      />
    </ChatMessage>
  );
}

export default function ChatView({ messages, asking, hasDocuments, llmConfigured, activeEvidence,
                                   showSourcesButton, onAsk, onCite, onOpenSources, onOpenSidebar }) {
  const hasMessages = messages.length > 0 || asking;

  const emptyState = (
    <EmptyState
      title={hasDocuments ? "Ask about your documents" : "Add a document to begin"}
      description={
        hasDocuments
          ? "Answers use only your PDFs, and each statement links to the passage it came from."
          : "Upload a PDF, then ask a question about it."
      }
      actions={!hasDocuments && onOpenSidebar ? <Button label="Add a PDF" onClick={onOpenSidebar} /> : null}
    />
  );

  return (
    <VStack style={{ flex: 1, width: "100%", minWidth: 0, height: "100%" }}>
    <ChatLayout
      density="balanced"
      style={{ flex: 1, minHeight: 0 }}
      emptyState={emptyState}
      composer={
        <ChatComposer
          onSubmit={onAsk}
          isDisabled={!hasDocuments || asking || !llmConfigured}
          placeholder={
            !llmConfigured
              ? "Add GROQ_API_KEY to your .env file to enable answers"
              : hasDocuments ? "Ask a question about your documents" : "Add a document first"
          }
        />
      }
    >
      {hasMessages ? (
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
                showSourcesButton={showSourcesButton}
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
      ) : null}
    </ChatLayout>
    </VStack>
  );
}
