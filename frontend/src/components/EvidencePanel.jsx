import { useEffect, useRef } from "react";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Text } from "@astryxdesign/core/Text";
import { EmptyState } from "@astryxdesign/core/EmptyState";
import { Heading } from "@astryxdesign/core/Heading";

// PDFs break lines mid-sentence. Join a line onto the previous one when it clearly continues it;
// table rows and new sentences (which start with a capital or digit) keep their line breaks.
export function tidyPassage(text) {
  return String(text ?? "").replace(/([^\n.!?:;])\n(?=[a-z(,])/g, "$1 ").trim();
}

function SourceCard({ source, number, active }) {
  const ref = useRef(null);

  useEffect(() => {
    if (active) ref.current?.scrollIntoView({ block: "nearest", behavior:
      window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
  }, [active]);

  return (
    <article ref={ref} className="source-card" data-active={active} aria-label={`Source ${number}`}>
      <HStack gap={2} vAlign="center">
        <span className="cite-chip" aria-hidden="true">{number}</span>
        <strong className="source-name">{source.source}</strong>
        <span className="page-number">Page {source.page}</span>
      </HStack>
      <p className="source-passage">{tidyPassage(source.text)}</p>
    </article>
  );
}

/** The passages behind one answer. The cited one is highlighted. */
export default function EvidencePanel({ message, activeSource }) {
  if (!message || !message.sources?.length) {
    return (
      <EmptyState
        isCompact
        title="Sources appear here"
        description="Select a numbered citation in an answer to read the passage it came from."
      />
    );
  }

  return (
    <VStack gap={3}>
      <VStack gap={0.5}>
        <Heading level={3} weight="semibold">Sources</Heading>
        <Text type="supporting" color="secondary">
          {message.sources.length} {message.sources.length === 1 ? "passage" : "passages"} used for this answer
        </Text>
      </VStack>
      {message.sources.map((source, i) => (
        <SourceCard key={source.id} source={source} number={i + 1} active={activeSource === i} />
      ))}
    </VStack>
  );
}
