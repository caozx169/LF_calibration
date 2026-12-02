import { readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';

const [stlDir, threePath] = process.argv.slice(2);
if (!stlDir || !threePath) throw new Error('Usage: node build.mjs <V7 STL folder> <three.min.js>');
const readLocal = (name) => readFile(new URL(name, import.meta.url), 'utf8');
const manifest = JSON.parse(await readFile(stlDir + '/manifest.json', 'utf8'));
const meshes = await Promise.all(manifest.map(async (entry) => {
  const bytes = await readFile(stlDir + '/' + entry.file);
  const triangleCount = bytes.readUInt32LE(80);
  if (triangleCount !== entry.tris || bytes.length !== 84 + 50 * triangleCount) {
    throw new Error('STL / manifest mismatch: ' + entry.file);
  }
  return {
    id: entry.file.split('_')[0],
    matrix: entry.xform_4x4.flat(),
    compressed: gzipSync(bytes).toString('base64')
  };
}));
const [html, app, three] = await Promise.all([
  readLocal('./viewer-template.html'),
  readLocal('./scene.js'),
  readFile(threePath, 'utf8')
]);
const output = html.replace('/* THREE */', () => three)
  .replace('/* MESHES */', () => 'const PRINTED = ' + JSON.stringify(meshes) + ';')
  .replace('/* APP */', () => app);
await writeFile(new URL('../v7-assembly.html', import.meta.url), output);
console.log('Embedded ' + meshes.length + ' original V7 STL meshes');
