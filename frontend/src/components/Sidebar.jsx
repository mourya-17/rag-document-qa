import { VStack } from "@astryxdesign/core/Layout";
import { Text } from "@astryxdesign/core/Text";
import { Heading } from "@astryxdesign/core/Heading";
import { FileInput } from "@astryxdesign/core/FileInput";
import { Button } from "@astryxdesign/core/Button";
import { Icon } from "@astryxdesign/core/Icon";
import { CheckboxInput } from "@astryxdesign/core/CheckboxInput";
import { Selector } from "@astryxdesign/core/Selector";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Slider } from "@astryxdesign/core/Slider";
import { Switch } from "@astryxdesign/core/Switch";
import { TrashIcon } from "@heroicons/react/24/outline";

const CHUNKING = [
  { value: "recursive", label: "Recursive" },
  { value: "fixed", label: "Fixed size" },
];

const SCOPES = [
  { value: "auto", label: "Auto" },
  { value: "top_k", label: "Normal search" },
  { value: "batched", label: "Review all pages" },
];

export default function Sidebar({ documents, selected, uploading, settings, rerankAvailable,
                                  onUpload, onDelete, onToggle, onSettings }) {
  const set = (patch) => onSettings({ ...settings, ...patch });

  return (
    <VStack gap={6}>
      <VStack gap={3}>
        <Heading level={3} weight="semibold">Documents</Heading>

        <FileInput
          label="Add PDFs"
          isLabelHidden
          mode="dropzone"
          accept="application/pdf,.pdf"
          isMultiple
          value={null}
          isLoading={uploading}
          placeholder={uploading ? "Indexing PDFs…" : "Drop PDFs here or browse"}
          onChange={(files) => {
            if (!files) return;
            onUpload(Array.isArray(files) ? files : [files]);
          }}
        />

        {documents.length === 0 ? (
          <Text type="supporting" color="secondary">No documents yet.</Text>
        ) : (
          <>
            <ul style={{ listStyle: "none", margin: 0, padding: 0, display: "grid", gap: "var(--spacing-1)" }}>
              {documents.map((doc) => (
                <li key={doc.id} className="doc-row">
                  <CheckboxInput
                    size="sm"
                    label={doc.source}
                    description={`${doc.pages} ${doc.pages === 1 ? "page" : "pages"}, ${doc.chunks} passages`}
                    value={selected.includes(doc.id)}
                    onChange={() => onToggle(doc.id)}
                  />
                  <Button
                    variant="ghost"
                    size="sm"
                    isIconOnly
                    label={`Remove ${doc.source}`}
                    tooltip="Remove"
                    icon={<Icon icon={TrashIcon} size="sm" />}
                    onClick={() => onDelete(doc.id)}
                  />
                </li>
              ))}
            </ul>
            <Text type="supporting" color="secondary">
              {selected.length ? "Clear all checkboxes to search every PDF." : "Select PDFs to narrow your search."}
            </Text>
          </>
        )}
      </VStack>

      <VStack gap={4}>
        <VStack gap={1.5}>
          <Selector
            label="Answer mode"
            size="sm"
            options={SCOPES}
            value={settings.scope}
            onChange={(scope) => scope && set({ scope })}
          />
          <Text type="supporting" color="secondary">
            {settings.scope === "auto"
              ? "Auto can search passages or review all selected text in up to five Groq requests."
              : settings.scope === "batched"
                ? "Reviews all selected text in up to five Groq requests."
                : "Uses only the highest-ranked passages. Counts and totals may be incomplete."}
          </Text>
        </VStack>

        <details className="search-settings">
          <summary>Search settings</summary>
          <VStack gap={4}>
            <Selector
              label="Chunking"
              size="sm"
              options={CHUNKING}
              value={settings.strategy}
              onChange={(value) => value && set({ strategy: value })}
            />
            {settings.scope !== "batched" && <>
            <VStack gap={1.5}>
              <Text type="label">Search method</Text>
              <SegmentedControl
                label="Search method"
                size="sm"
                layout="fill"
                value={settings.method}
                onChange={(value) => set({ method: value })}
              >
                <SegmentedControlItem value="hybrid" label="Hybrid" />
                <SegmentedControlItem value="dense" label="Dense" />
                <SegmentedControlItem value="bm25" label="BM25" />
              </SegmentedControl>
            </VStack>

            <Slider
              label="Top results"
              min={1}
              max={10}
              step={1}
              valueDisplay="text"
              value={settings.k}
              onChange={(value) => set({ k: value })}
            />

            <Switch
              label="Rerank with Cohere"
              size="sm"
              value={settings.useRerank && rerankAvailable}
              isDisabled={!rerankAvailable}
              disabledMessage="Add COHERE_API_KEY to your .env file to enable reranking."
              onChange={(checked) => set({ useRerank: checked })}
            />
            </>}
          </VStack>
        </details>
      </VStack>
    </VStack>
  );
}
