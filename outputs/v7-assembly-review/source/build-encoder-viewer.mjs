import {readFile, writeFile} from 'node:fs/promises';

const read = name => readFile(new URL(name, import.meta.url),'utf8');
const [original, template] = await Promise.all([read('../v7-assembly.html'), read('./encoder-viewer.html')]);
const [library, geometry] = [...original.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match => match[1].trim());
if (!library?.includes('Three.js Authors') || !geometry?.startsWith('const PRINTED = ')) {
  throw new Error('Build the V7 assembly viewer before generating the encoder viewer.');
}
const bridge = JSON.parse(geometry.slice('const PRINTED = '.length).replace(/;$/, '')).find(part => part.id === 'C5R');
if (!bridge) throw new Error('C5R mesh missing from the V7 assembly.');
await writeFile(new URL('../v7-encoder-viewer.html',import.meta.url),template
  .replace('/* THREE */', () => library)
  .replace('/* BRIDGE */', () => 'const BRIDGE = '+JSON.stringify(bridge)+';'));
