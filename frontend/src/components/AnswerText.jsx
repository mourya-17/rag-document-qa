import { Text } from "@astryxdesign/core/Text";

/** Answer text with [n] markers turned into clickable citation chips. */
export default function AnswerText({ text, sourceCount, activeSource, onCite }) {
  const parts = (typeof text === "string" ? text : "").split(/(\[\d+\])/g);
  return (
    <Text as="div" display="block">
      <p className="answer-text">
        {parts.map((part, i) => {
          const match = part.match(/^\[(\d+)\]$/);
          const number = match ? Number(match[1]) : 0;
          if (number >= 1 && number <= sourceCount) {
            return (
              <button
                key={i}
                type="button"
                className="cite-chip"
                aria-pressed={activeSource === number - 1}
                aria-label={`Show source ${number}`}
                onClick={() => onCite(number - 1)}
              >
                {number}
              </button>
            );
          }
          return <span key={i}>{part}</span>;
        })}
      </p>
    </Text>
  );
}
