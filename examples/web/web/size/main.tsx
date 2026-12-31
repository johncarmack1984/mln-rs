import "../app.css";
import { createRoot } from "react-dom/client";

import { SizeApp } from "./SizeApp.tsx";

const root = document.getElementById("size-root");
if (!root) {
  throw new Error("#size-root is missing");
}

createRoot(root).render(<SizeApp />);
