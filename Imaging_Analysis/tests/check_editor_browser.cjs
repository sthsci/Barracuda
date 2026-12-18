/* Run against an isolated --output folder, never a person's correction database. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const [url,reportPath,screenshotPath]=process.argv.slice(2);
if(!url||!reportPath||!screenshotPath)throw Error('Supply local URL, report JSON and screenshot PNG');
const checks=[];
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1540,height:1000}}), errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(url);await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('Ready.'));
  await page.screenshot({path:screenshotPath,fullPage:true});
  const initial=await page.evaluate(()=>({video:videoId,frame:frameData.frame,width:canvas.width,height:canvas.height,labels:Array.from(channels[0].editor.data)}));
  assert.equal(initial.frame,0);
  const unique=new Set(initial.labels);unique.delete(0);const initialCount=unique.size;
  const originalID=initial.labels.find(x=>x>0), first=initial.labels.indexOf(originalID);
  const originalPoint={x:first%initial.width+.5,y:Math.floor(first/initial.width)+.5};
  const count=()=>page.evaluate(()=>channels[0].editor.objects().length);
  async function click(p){const box=await page.locator('#canvas').boundingBox();await page.mouse.click(box.x+p.x*box.width/initial.width,box.y+p.y*box.height/initial.height);}
  async function stroke(a,b){const box=await page.locator('#canvas').boundingBox();const point=p=>({x:box.x+p.x*box.width/initial.width,y:box.y+p.y*box.height/initial.height});a=point(a);b=point(b);await page.mouse.move(a.x,a.y);await page.mouse.down();await page.mouse.move(b.x,b.y,{steps:14});await page.mouse.up();}
  const empty=[];
  for(let y=8;y<initial.height-20 && empty.length<2;y+=20)for(let x=8;x<initial.width-20 && empty.length<2;x+=20){let free=true;for(let j=y-3;j<y+14;j++)for(let i=x-3;i<x+14;i++)if(initial.labels[j*initial.width+i])free=false;if(free)empty.push({x,y});}
  assert.equal(empty.length,2);
  await page.locator('#reviewer').fill('Automated editor check');
  await click(originalPoint);await page.locator('#delete').click();assert.equal(await count(),initialCount-1);
  await page.locator('#undo').click();assert.equal(await count(),initialCount);
  await page.locator('#redo').click();assert.equal(await count(),initialCount-1);await page.locator('#undo').click();
  checks.push('select, delete, undo and redo through the interface');
  const box=empty[0];
  await page.locator('[data-tool="contour"]').click();
  for(const p of [{x:box.x,y:box.y},{x:box.x+10,y:box.y},{x:box.x+10,y:box.y+10},{x:box.x,y:box.y+10}])await click(p);
  await page.locator('#finish').click();assert.equal(await count(),initialCount+1);
  const polygonPoint={x:box.x+2.5,y:box.y+2.5};
  await page.locator('[data-tool="merge"]').click();await click(originalPoint);await click(polygonPoint);await page.locator('#finish').click();assert.equal(await count(),initialCount);
  await page.locator('#undo').click();assert.equal(await count(),initialCount+1);
  checks.push('draw contour and merge cells');
  await page.locator('[data-tool="select"]').click();await click(polygonPoint);await page.locator('[data-tool="split"]').click();await page.locator('#brush').fill('1');
  await stroke({x:box.x-1,y:box.y+5.5},{x:box.x+11,y:box.y+5.5});assert.equal(await count(),initialCount+2);
  await page.locator('#undo').click();assert.equal(await count(),initialCount+1);
  checks.push('split a cell with a drawn cut');
  await page.locator('#new').click();await page.locator('#brush').fill('4');
  await stroke(empty[1],{x:empty[1].x+6,y:empty[1].y+6});assert.equal(await count(),initialCount+2);await page.locator('#undo').click();
  await page.locator('[data-tool="select"]').click();await click(polygonPoint);await page.locator('[data-tool="erase"]').click();
  await stroke(polygonPoint,{x:polygonPoint.x+2,y:polygonPoint.y+1});await page.locator('#undo').click();
  checks.push('paint and erase with exact undo');
  await page.locator('#reset').click();assert.equal(await count(),initialCount);
  await page.locator('[data-tool="select"]').click();await click(originalPoint);await page.locator('#delete').click();
  for(const c of [0,1,2]){await page.locator('#layer-mode'+c).selectOption('both');await page.locator('#channel'+c).click();await page.locator('#status').selectOption(c===0?'corrected':'correct');await page.locator('#notes').fill('Isolated browser verification');}
  await page.locator('#save').click();await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('Saved.'));
  checks.push('save all three channels with reviewer and notes');
  await page.reload();await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('Ready.'));
  assert.equal(await count(),initialCount-1);
  await page.locator('#history').click();await page.waitForFunction(()=>document.querySelector('#history-list').textContent.includes('Automated editor check'));
  checks.push('reload saved masks and inspect revision history');
  await page.locator('#next').click();await page.waitForFunction(()=>document.querySelector('#time-label').textContent.startsWith('Frame 50'));
  await page.locator('#previous').click();await page.waitForFunction(()=>document.querySelector('#time-label').textContent.startsWith('Frame 0'));
  assert.equal(await count(),initialCount-1);checks.push('navigate sampled frames without losing saved corrections');
  await page.locator('#export').click();await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('Export complete.'),null,{timeout:60000});
  assert.equal(await page.locator('#export-result a').count(),5);
  const manifestLink=await page.locator('#export-result a').nth(1).getAttribute('href');
  const response=await page.request.get(new URL(manifestLink,url).href), manifest=await response.json();
  assert.deepEqual(manifest.source_frame_indices,[0,50,100]);assert.equal(manifest.all_source_frames,false);
  assert.equal(manifest.saved_revisions.length,3);checks.push('download complete replacement masks with sparse-frame provenance');
  assert.deepEqual(errors,[]);
  fs.writeFileSync(reportPath,JSON.stringify({passed:true,checks,initial_NK_masks:initialCount,after_deletion:initialCount-1,export:manifest,browser_errors:errors},null,2)+'\n');
  console.log(JSON.stringify({passed:true,checks:checks.length,browser_errors:errors}));
 }finally{await browser.close();}
})().catch(error=>{console.error(error.stack);process.exitCode=1;});
