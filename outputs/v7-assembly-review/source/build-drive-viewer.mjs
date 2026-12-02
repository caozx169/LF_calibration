import { readFile, writeFile } from 'node:fs/promises';

const read = (name) => readFile(new URL(name, import.meta.url), 'utf8');
const [base, scene, template, app] = await Promise.all([
  read('../v7-assembly.html'), read('./scene.js'), read('./drive-viewer.html'), read('./drive-viewer.js')
]);
const [three, meshes] = [...base.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((match) => match[1]);
const boundary = scene.indexOf('function line(points,');
if (!three?.includes('Three.js Authors') || !meshes?.startsWith('const PRINTED =') || boundary < 0) {
  throw new Error('Build the V7 assembly viewer before generating its drive viewer.');
}
const output = template.replace('/* THREE */', () => three)
  .replace('/* MESHES */', () => meshes)
  .replace('/* GEOMETRY */', () => scene.slice(0,boundary))
  .replace('/* DRIVE */', () => app);
await writeFile(new URL('../v7-drive-viewer.html', import.meta.url), output);
