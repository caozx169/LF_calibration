import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const chrome = process.argv[2];
if (!chrome) throw new Error('Usage: node render-sheet.mjs <Chromium executable>');
const profile = await mkdtemp(join(tmpdir(), 'v7-render-'));
const browser = spawn(chrome, [
  '--headless=new', '--no-sandbox', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1',
  '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-gpu-sandbox',
  '--disable-gpu-shader-disk-cache', '--disable-features=Vulkan,SkiaGraphite',
  '--user-data-dir=' + profile, 'about:blank'
], {windowsHide:true, stdio:['ignore','ignore','pipe']});
const browserMessages=[];
browser.stderr.on('data',chunk=>browserMessages.push(String(chunk)));
let ws;
try {
  let port;
  for (let attempt=0; attempt<80 && !port; attempt++) {
    try { port = (await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0].trim(); }
    catch { await delay(100); }
  }
  assert.ok(port, 'Browser debugging endpoint');
  const tabs = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  ws = new WebSocket(tabs.find(tab=>tab.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{
    ws.addEventListener('open',resolve,{once:true});
    ws.addEventListener('error',reject,{once:true});
  });
  let id=0;
  const pending=new Map(), errors=[];
  ws.addEventListener('message',({data})=>{
    const message=JSON.parse(data);
    if(message.method==='Runtime.exceptionThrown') errors.push(message.params.exceptionDetails.text);
    const call=pending.get(message.id);
    if(!call) return;
    pending.delete(message.id);
    if(message.error) call.reject(new Error(JSON.stringify(message.error)));
    else call.resolve(message.result);
  });
  const call=(method,params={})=>new Promise((resolve,reject)=>{
    const request=++id;
    const timeout=setTimeout(()=>{
      pending.delete(request);
      reject(new Error(method+' timed out. Browser '+ws.readyState+' '+browserMessages.slice(-5).join('')));
    },10000);
    pending.set(request,{
      resolve(value) { clearTimeout(timeout); resolve(value); },
      reject(error) { clearTimeout(timeout); reject(error); }
    });
    ws.send(JSON.stringify({id:request,method,params}));
  });
  const evaluate=async expression=>{
    const result=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    if(result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description||result.exceptionDetails.text);
    return result.result.value;
  };
  const waitReady=async()=>{
    for(let attempt=0;attempt<100;attempt++){
      const ready=await evaluate('document.documentElement?.dataset.ready');
      if(ready==='true') return;
      if(ready==='error') throw new Error(await evaluate('document.querySelector("#error")?.innerText'));
      await delay(100);
    }
    throw new Error('3D view load timed out');
  };
  const viewer = new URL('../v7-assembly.html',import.meta.url);
  await call('Page.enable');
  await call('Runtime.enable');
  await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1010,deviceScaleFactor:1,mobile:false});
  await call('Page.navigate',{url:viewer.href});
  await waitReady();
  assert.ok(await evaluate('Number(document.querySelector("#interactive").dataset.triangles)>30000'));
  const assemblyImage=(await call('Page.captureScreenshot',{format:'png'})).data;
  const exploded=await evaluate(`(() => {
    document.querySelector('[data-scope="zoom"]').click();
    document.querySelector('#exploded').click();
    document.querySelector('[data-id="rearBearing"]').click();
    return {
      scope:document.querySelector('[data-scope="zoom"]').getAttribute('aria-pressed'),
      spread:document.querySelector('#percent').textContent,
      ghost:document.querySelector('#ghost').checked,
      count:Number(document.querySelector('#interactive').dataset.triangles),
      part:document.querySelector('#part-detail strong').textContent
    };
  })()`);
  assert.equal(exploded.scope,'true');
  assert.equal(exploded.spread,'100%');
  assert.equal(exploded.ghost,true);
  assert.equal(exploded.part,'后 626ZZ · Ø6 × Ø19 × 6');
  assert.ok(exploded.count>10000);
  const explosionImage=(await call('Page.captureScreenshot',{format:'png'})).data;
  assert.notEqual(assemblyImage,explosionImage);
  const bounds=await evaluate(`(() => {
    const c=document.querySelector('#interactive canvas');
    const r=c.getBoundingClientRect();
    return {x:r.left+r.width/2,y:r.top+r.height/2};
  })()`);
  await call('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...bounds});
  await call('Input.dispatchMouseEvent',{type:'mouseMoved',buttons:1,x:bounds.x+85,y:bounds.y+34});
  await call('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,x:bounds.x+85,y:bounds.y+34});
  const rotated=(await call('Page.captureScreenshot',{format:'png'})).data;
  assert.notEqual(rotated,explosionImage);
  await call('Input.dispatchMouseEvent',{type:'mouseWheel',deltaX:0,deltaY:-180,...bounds});
  assert.notEqual((await call('Page.captureScreenshot',{format:'png'})).data,rotated);

  await call('Emulation.setDeviceMetricsOverride',{width:1320,height:1220,deviceScaleFactor:1.5,mobile:false});
  viewer.searchParams.set('sheet','1');
  await call('Page.navigate',{url:viewer.href});
  await waitReady();
  const sheet=await evaluate(`(() => ({
    height: Math.ceil(document.querySelector('#sheet').getBoundingClientRect().height),
    system: +document.querySelector('#sheet-system').dataset.triangles,
    drive: +document.querySelector('#sheet-drive').dataset.triangles,
    systemPins: document.querySelectorAll('#sheet-system .pin').length,
    drivePins: document.querySelectorAll('#sheet-drive .pin').length
  }))()`);
  assert.equal(sheet.systemPins,9);
  assert.equal(sheet.drivePins,14);
  assert.ok(sheet.system>30000 && sheet.drive>10000);
  assert.deepEqual(errors,[]);
  const image=await call('Page.captureScreenshot',{
    format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:1320,height:sheet.height,scale:1}
  });
  await writeFile(new URL('../v7-exploded.png',import.meta.url),Buffer.from(image.data,'base64'));
  if (process.argv[3]) await writeFile(process.argv[3],Buffer.from(assemblyImage,'base64'));
  console.log(JSON.stringify({exploded,sheet},null,2));
} finally {
  ws?.close();
  browser.kill();
}
