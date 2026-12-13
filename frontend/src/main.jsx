import React from "react";
import { createRoot } from "react-dom/client";
import { Theme } from "@astryxdesign/core/theme";
import { neutralTheme } from "@astryxdesign/theme-neutral/built";
import App from "./App.jsx";
import "./styles.css";

// A render error shows a message and a Reload button instead of a blank page.
class ErrorBoundary extends React.Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div style={{ padding: 24 }}>
          <h2>Something went wrong in the interface</h2>
          <pre style={{ whiteSpace: "pre-wrap" }}>{String(this.state.error.message)}</pre>
          <button onClick={() => window.location.reload()}>Reload</button>
        </div>
      );
    }
    return this.props.children;
  }
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ErrorBoundary>
      <Theme theme={neutralTheme}>
        <App />
      </Theme>
    </ErrorBoundary>
  </React.StrictMode>
);
