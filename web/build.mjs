import { readFileSync, writeFileSync } from "node:fs";
import { build } from "esbuild";

// A classic script lets the site open directly from disk, including on file://.
const bundle = await build({
  entryPoints: ["app.jsx"],
  outfile: "site.js",
  bundle: true,
  format: "iife",
  jsx: "automatic",
  loader: { ".srt": "text" },
  target: "es2020",
  // Escape newlines in embedded CSS and captions so Git preserves the string contents.
  supported: { "template-literal": false },
  minify: true,
  legalComments: "eof",
  metafile: true,
  write: false,
});

// Keep the notices for the packages that actually shipped with the script.
const packages = new Set(Object.keys(bundle.metafile.outputs["site.js"].inputs)
  .map(path => path.match(/^node_modules\/(?:@[^/]+\/)?[^/]+/)?.[0])
  .filter(Boolean));
const notices = new Map();
for (const path of [...packages].sort()) {
  const file = path === "node_modules/tslib" ? "LICENSE.txt" : "LICENSE";
  const notice = readFileSync(`${path}/${file}`, "utf8").trim().replaceAll("\r\n", "\n");
  if (!notices.has(notice)) notices.set(notice, []);
  notices.get(notice).push(path.slice("node_modules/".length));
}
const credits = [...notices].map(([notice, names]) => names.join(", ") + "\n\n" + notice);
writeFileSync("site.js", bundle.outputFiles[0].text + "\n/*!\n" + credits.join("\n\n") + "\n*/\n");
