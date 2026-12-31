// usage: node media/render.mjs "stills=1,5" | "poster=1" | "video=1&poster=1"     Needs only Node and Chrome.
import http from 'node:http'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path';
import { spawn } from 'node:child_process'; import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url)), out = process.env.OUT || path.join(here, 'out');
fs.mkdirSync(out, { recursive: true });
const log = fs.readFileSync(path.join(here, '../results/train_3b_log.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
const raw = log.filter((r) => 'loss' in r).map((r) => r.loss);
// Batches are grouped by length in 50-step cycles, which makes raw loss jump. Average one cycle (10 log rows).
const loss = raw.map((_, i) => { const w = raw.slice(Math.max(0, i - 9), i + 1); return w.reduce((a, b) => a + b) / w.length; });
const types = { '.html': 'text/html', '.js': 'text/javascript' };
const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://x');
  if (req.method === 'POST') {
    const parts = []; req.on('data', (d) => parts.push(d)).on('end', () => {
      res.end(); const name = path.basename(url.pathname), body = Buffer.concat(parts);
      if (name === 'done') { console.log(body.toString()); chrome.kill(); server.close(); process.exit(body.toString() === 'ok' ? 0 : 1); }
      fs.writeFileSync(path.join(out, name), body); console.log(name, body.length);
    });
  } else if (url.pathname === '/data') res.end(JSON.stringify({ loss }));
  else {
    const f = path.join(here, path.basename(url.pathname) || 'index.html');
    if (!fs.existsSync(f)) return res.writeHead(404).end();
    res.writeHead(200, { 'content-type': types[path.extname(f)] ?? 'application/octet-stream' }); fs.createReadStream(f).pipe(res);
  }
});
let chrome;
server.listen(0, '127.0.0.1', () => {
  const exe = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  chrome = spawn(exe, ['--headless=new', '--no-first-run', `--user-data-dir=${fs.mkdtempSync(path.join(os.tmpdir(), 'render-'))}`, `http://127.0.0.1:${server.address().port}/index.html?${process.argv[2]}`]);
  setTimeout(() => { console.log('timed out'); chrome.kill(); process.exit(1); }, 540000);
});
