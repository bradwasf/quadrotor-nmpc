import { build } from "esbuild";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const here = new URL(".", import.meta.url);
const result = await build({
  entryPoints: [fileURLToPath(new URL("src/main.js", here))],
  bundle: true,
  minify: true,
  format: "iife",
  target: "es2020",
  write: false,
});
const inlineSafe = (s) => s.replace(/<\/script/gi, "<\\/script");
const js = inlineSafe(result.outputFiles[0].text);
const css = await readFile(new URL("src/style.css", here), "utf8");
const data = inlineSafe(await readFile(new URL("data/scenarios.json", here), "utf8"));
const template = await readFile(new URL("src/index.template.html", here), "utf8");

const html = template
  .replace("/*__CSS__*/", () => css)
  .replace("__DATA__", () => data)
  .replace("/*__JS__*/", () => js);
await mkdir(new URL("dist/", here), { recursive: true });
await writeFile(new URL("dist/index.html", here), html);
console.log(`dist/index.html  ${(html.length / 1e6).toFixed(2)} MB`);
