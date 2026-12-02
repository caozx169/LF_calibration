import { readFile, writeFile } from 'node:fs/promises';

const [assembly, template, app] = await Promise.all(
  ['../v7-assembly.html', './zoom-principles.html', './zoom-principles.js']
    .map(path => readFile(new URL(path, import.meta.url), 'utf8'))
);
const library = assembly.match(/<script>([\s\S]*?)<\/script>/)?.[1];
if (!library?.includes('Three.js Authors')) throw new Error('Three.js missing from V7 assembly viewer');
const html = template.replace('/* THREE */', () => library).replace('/* VIEWER */', () => app);
await writeFile(new URL('../v7-zoom-principles.html', import.meta.url), html);
