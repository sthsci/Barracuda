"use strict";
const $ = id => document.getElementById(id);
const {MaskEditor, encode, decode} = window.SegmentationEditor;
const Display = window.ImagingDisplay;
const COLORS = [[45,105,255],[25,238,83],[255,55,76]];
const DEFAULT_OUTLINES = ["#2d69ff","#19ee53","#ff374c"];
const NAMES = ["NK","Tumour","Death reporter","Brightfield"];
let preferences = {videos:{}}, runId, displayActive = 0, preferenceTask = null;
const preferenceQueue = new Map();
let camera = {scale:1,x:0,y:0}, fitMode = true, pan = null, spaceHeld = false, drawRequest = null;
let backgroundPixels = null, backgroundFrame = null, backgroundKey = "";
let catalog, frameData, channels = [], videoId, position = 0, active = 0, busy = false;
let polygon = [], mergeIds = new Set(), drawing = false, lastPoint;
let pendingFrame = null, activeFrame = null, navigationTask = null, prefetchTimer, logRequest = 0;
const frameCache = new window.ReviewCache(64 * 1024 * 1024, 8), frameRequests = new Map();
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const stage = $("canvas-wrap");
const contourPreview = document.createElementNS("http://www.w3.org/2000/svg", "svg");
contourPreview.id="contour-preview";
contourPreview.setAttribute("aria-hidden", "true");
stage.append(contourPreview);
const video = () => catalog.videos.find(v => v.id === videoId);
const current = () => channels[active];
const anyDirty = () => channels.some(c => c.dirty || c.pending);

function message(text, error=false) { $("message").textContent=text; $("message").classList.toggle("error",error); }
function runURL(path, chosen=runId) {return chosen ? path+(path.includes("?")?"&":"?")+"run="+encodeURIComponent(chosen) : path;}
async function api(path, body, chosen=runId) {
  const response = await fetch(body===undefined?runURL(path,chosen):path, body === undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json","X-Review-Token":catalog.token},body:JSON.stringify({...body,run:chosen}),keepalive:path==="/api/preferences"});
  const data = await response.json();
  if (!response.ok) { const error=new Error(data.error || "Request failed"); error.status=response.status; throw error; }
  return data;
}
function setBusy(value, navigating=false) {
  busy=value; $("save").disabled=value; $("export").disabled=value;
  document.querySelectorAll("input,select,textarea").forEach(el=>el.disabled=value && !(navigating && ["time","frame-number","video"].includes(el.id)));
  if(!value&&frameData) syncDisplay();
}
function ready() {
  if (!frameData || busy) return false;
  if (current().pending) throw Error("Retry the pending save before making more changes.");
  if ($("original").checked) throw Error("Switch off ‘Show original predictions’ to edit the current masks.");
  if(!Display.maskAlpha(layerSettings(active),true)&&!Display.maskAlpha(layerSettings(active),false)) throw Error(`${NAMES[active]} masks are hidden. Show its masks and increase mask opacity before editing.`);
  return true;
}
function guarded(action) { try { action(); } catch(error) { message(error.message,true); } }

async function fetchFrame(targetVideo, targetFrame, targetRun=runId) {
  const key=JSON.stringify([targetRun,targetVideo,targetFrame]);
  if(frameRequests.has(key)) return frameRequests.get(key);
  const task=(async()=>{
    const cached=frameCache.get(key);
    const response=await fetch(runURL(`/api/frame?video=${encodeURIComponent(targetVideo)}&frame=${targetFrame}&native=1&bf=1`,targetRun),{
      headers:cached?.etag ? {"If-None-Match":cached.etag} : {}});
    if(response.status===304 && cached) return cached.data;
    const data=await response.json();
    if(!response.ok) throw Error(data.error || "Frame could not be loaded");
    data.raw=Display.decodeImage(data.raw,data.image_encoding?.raw || "u1");
    data.normalized=Display.decodeImage(data.normalized,data.image_encoding?.normalized || "u1");
    if(data.raw.length!==data.width*data.height*3||data.normalized.length!==data.raw.length) throw Error("Image dimensions do not match the masks.");
    data.brightfield=data.brightfield?Display.decodeImage(data.brightfield,data.image_encoding.brightfield):null;
    if(data.brightfield&&data.brightfield.length!==data.width*data.height) throw Error("Brightfield dimensions do not match the masks.");
    data.channels=data.channels.map(c=>{const original=decode(c.original,4);return {...c,labels:c.labels===null?original:decode(c.labels,4),original};});
    const size=data.raw.byteLength+data.normalized.byteLength+(data.brightfield?.byteLength||0)+data.channels.reduce((n,c)=>n+c.labels.byteLength+c.original.byteLength,0);
    frameCache.set(key,{data,etag:response.headers.get("ETag")},size);
    return data;
  })();
  frameRequests.set(key,task);
  try{return await task;}finally{frameRequests.delete(key);}
}
function prefetch() {
  clearTimeout(prefetchTimer);
  prefetchTimer=setTimeout(async()=>{
    if(busy||anyDirty()||document.hidden) return;
    const target=video(), frame=target.frames[position+1];
    if(frame===undefined||frameCache.get(JSON.stringify([runId,target.id,frame]))) return;
    try{await fetchFrame(target.id,frame);}catch{/* A foreground request reports errors. */}
  },100);
}
function showFrame(data, nextVideo, nextPosition, target) {
    const newVideo=!frameData || videoId!==nextVideo;
    videoId=nextVideo; position=nextPosition; frameData=data;
    channels=data.channels.map(c => ({editor:new MaskEditor(data.width,data.height,c.labels),
      original:c.original, originalHash:c.original_hash,revision:c.revision,
      review:{status:c.review.status,objects:{...c.review.objects},notes:c.review.notes || ""},actions:[],dirty:false,pending:null}));
    canvas.width=data.width; canvas.height=data.height; polygon=[]; mergeIds.clear(); drawing=false;
    $("video").value=videoId; $("time").max=target.frames.length-1; $("time").value=position;
    $("time-label").textContent=`Frame ${data.frame} · ${(target.elapsed_s[data.frame]/60).toFixed(1)} min`;
    $("frame-number").value=data.frame; $("frame-number").max=target.total_frames-1;
    $("coverage").textContent=`${target.frames.length} of ${target.total_frames} frames available${catalog.sampled_pilot ? " · sampled local pilot" : ""}`;
    $("previous").disabled=position===0; $("next").disabled=position===target.frames.length-1;
    $("original").checked=false; $("history-list").textContent=""; $("export-result").textContent=""; logRequest++;
    if(!data.raw_available) $("image-source").value="normalized";
    if(!data.brightfield&&displayActive===3) displayActive=active;
    $("image-source").querySelector('[value="raw"]').disabled=!data.raw_available;
    selectChannel(active,false); if(newVideo || fitMode) fitImage(); else applyCamera();
    message(data.raw_available ? "Ready. Originals are preserved; save your corrections when finished." : "Raw ND2 is unavailable here; displaying the saved segmentation input.");
}
async function loadFrame(nextVideo=videoId, nextPosition=position, force=false) {
  if(busy && !navigationTask) return;
  if(!force && (anyDirty() || drawing || polygon.length || mergeIds.size)) {
    message("Save or discard your changes, and finish or cancel the drawing, before changing frames.",true);
    $("video").value=videoId; $("time").value=position; $("frame-number").value=frameData.frame; return;
  }
  const target=catalog.videos.find(v=>v.id===nextVideo);
  if(!target || !Number.isInteger(nextPosition)) return;
  nextPosition=Math.max(0,Math.min(nextPosition,target.frames.length-1));
  pendingFrame={video:nextVideo,position:nextPosition};
  $("time").value=nextPosition; $("frame-number").value=target.frames[nextPosition];
  $("previous").disabled=nextPosition===0; $("next").disabled=nextPosition===target.frames.length-1;
  if(navigationTask) return navigationTask;
  navigationTask=(async()=>{
    setBusy(true,true);
    try {
      while(pendingFrame) {
        const wanted=pendingFrame; pendingFrame=null; activeFrame=wanted;
        const meta=catalog.videos.find(v=>v.id===wanted.video), frame=meta.frames[wanted.position];
        message(`Loading frame ${frame}… You can keep moving the slider.`);
        try {
          const data=await fetchFrame(wanted.video,frame);
          if(pendingFrame && (pendingFrame.video!==wanted.video || pendingFrame.position!==wanted.position)) continue;
          pendingFrame=null; showFrame(data,wanted.video,wanted.position,meta);
        } catch(error) {if(!pendingFrame) throw error;}
      }
    } catch(error) {message(error.message,true);}
    finally {
      setBusy(false); $("video").value=videoId; $("time").value=position;
      if(frameData) $("frame-number").value=frameData.frame;
      $("previous").disabled=position===0; $("next").disabled=position===video().frames.length-1;
    }
  })();
  try{await navigationTask;}finally{navigationTask=null;pendingFrame=null;activeFrame=null;prefetch();}
}

function selectChannel(c, chooseDisplay=true) {
  if (!channels.length || busy && !frameData) return;
  active=c; polygon=[]; mergeIds.clear(); drawing=false;
  if(chooseDisplay) displayActive=c;
  for(let i=0;i<3;i++) $("channel"+i).setAttribute("aria-pressed",String(c===i));
  $("channel-title").textContent=["NK masks","Tumour masks","Death-reporter masks"][c];
  $("editing-channel-label").textContent="Editing "+NAMES[c];
  $("status").value=current().review.status; $("notes").value=current().review.notes;
  $("history-list").textContent=""; updateSelected(); syncDisplay(); render();
}

function displayRecord(c=displayActive) {
  const video=preferences.videos[videoId] ||= {};
  return video[String(c)] ||= {};
}
function layerSettings(c=displayActive) {return displayRecord(c).layer ||= Display.defaultLayer(c);}
const displaySource=()=>displayActive===3?"brightfield":$("image-source").value;
function channelWindow(c,source) {
  const record=displayRecord(c);
  if(!record[source]) {
    const domain=frameData.intensity_domain?.[source] || [0,65535];
    const bounds=source==="brightfield"?frameData.display_bounds?.[source]:frameData.display_bounds?.[source]?.[c];
    record[source]={...Display.limits(bounds||domain,domain),brightness:0,contrast:1};
  }
  return record[source];
}
function preferenceStatus(text,error=false) {$("preference-status").textContent=text;$("preference-status").classList.toggle("error-text",error);$("retry-preferences").hidden=!error;}
function remember(source,value) {
  displayRecord()[source]={...value};
  const body={run:runId,video:videoId,channel:displayActive,source,value:{...value}};
  preferenceQueue.set(JSON.stringify([runId,videoId,displayActive,source]),body);
  preferenceStatus("Saving display preferences…");flushPreferences();
}
async function flushPreferences() {
  if(preferenceTask) return preferenceTask;
  preferenceTask=(async()=>{
    while(preferenceQueue.size) {
      const [key,body]=preferenceQueue.entries().next().value;preferenceQueue.delete(key);
      try{await api("/api/preferences",body,body.run);}
      catch(error){if(!preferenceQueue.has(key))preferenceQueue.set(key,body);preferenceStatus("Preferences not saved: "+error.message,true);return false;}
    }
    preferenceStatus("Display preferences saved automatically.");return true;
  })();
  try{return await preferenceTask;}finally{preferenceTask=null;}
}
function syncLayers() {
  const summary=[];
  for(let c=0;c<4;c++) {
    const layer=layerSettings(c),available=c!==3||!!frameData.brightfield;
    $("display"+c).setAttribute("aria-pressed",String(displayActive===c));
    $("display"+c).disabled=busy||!available;$("layer-mode"+c).value=layer.mode;$("layer-mode"+c).disabled=busy||!available;
    const masks=layer.style==="contours"?"contours":layer.style==="filled"?"fill":"contours + fill";
    summary.push(`${c===3?"BF":NAMES[c]}: ${!available?"unavailable":layer.mode==="both"?"image + "+masks:layer.mode==="masks"?masks:layer.mode}`);
  }
  $("bf-status").textContent=frameData.brightfield?"BF reference image · no segmentation or editing.":catalog.sampled_pilot?"BF was not saved in this sampled pilot. Open a production batch with its original ND2 to view BF.":"BF unavailable here; the original ND2 and a recorded brightfield channel are needed.";
  $("view-state").textContent=`Editing ${NAMES[active]} masks · ${$("original").checked?"Viewing original Cellpose predictions (editing off)":"Viewing current masks"}\n${summary.join(" · ")}`;
  if($("message").textContent.includes(" masks are hidden.")&&(Display.maskAlpha(layerSettings(active),true)||Display.maskAlpha(layerSettings(active),false))) message(anyDirty()?"Unsaved changes — this frame and channel only.":"Ready. Originals are preserved; save your corrections when finished.");
}
function displayError(text="") {$("display-error").textContent=text;$("display-error").hidden=!text;}
function syncDisplay() {
  if(!frameData) return;
  const source=displaySource(), settings=channelWindow(displayActive,source),layer=layerSettings();
  const domain=frameData.intensity_domain?.[source] || [0,65535], step=domain[1]<=1?.001:1;
  $("display-channel-title").textContent=NAMES[displayActive]+" display";
  $("intensity-units").textContent=(frameData.intensity_units?.[source] || "Display intensity")+` · ${domain[0]}–${domain[1]}`;
  for(const name of ["low","high"]) {
    const range=$(name+"-range"), value=$(name+"-value");
    range.min=value.min=domain[0];range.max=value.max=domain[1];range.step=step;
    range.value=settings[name];value.value=Number(settings[name].toPrecision(7));
  }
  $("channel-brightness").value=settings.brightness;$("brightness-value").textContent=settings.brightness.toFixed(2);
  $("channel-contrast").value=settings.contrast;$("contrast-value").textContent=settings.contrast.toFixed(2)+"×";
  $("mask-display-controls").hidden=displayActive===3;$("bf-display-controls").hidden=displayActive!==3;
  if(displayActive===3) {$("image-opacity").value=layer.imageOpacity;$("image-opacity-value").textContent=Math.round(layer.imageOpacity*100)+"%";}
  else {
  $("mask-style").value=layer.style;
  for(const [id,key] of [["contour-opacity","contourOpacity"],["fill-opacity","fillOpacity"]]) {$(id).value=layer[key];$(id+"-value").textContent=Math.round(layer[key]*100)+"%";}
  $("contour-opacity").disabled=busy||layer.style==="filled";$("fill-opacity").disabled=busy||layer.style==="contours";
  const presets=[["Channel colour",DEFAULT_OUTLINES[displayActive]],["White","#ffffff"],["Cyan","#00ffff"],["Magenta","#ff00ff"],["Yellow","#ffff00"],["Orange","#ff8c00"],["Custom","custom"]];
  $("outline-preset").replaceChildren(...presets.map(([label,value])=>{const option=document.createElement("option");option.textContent=label;option.value=value;return option;}));
  $("outline-preset").value=presets.some(p=>p[1]===layer.color)?layer.color:"custom";
  $("outline-color").value=layer.color;
  }
  syncLayers();displayError();
}
function updateDisplay(changes) {
  if(!frameData||busy) return;
  try {
    const source=displaySource(), next=Display.validate({...channelWindow(displayActive,source),...changes});
    const domain=frameData.intensity_domain?.[source] || [0,65535];
    if(next.low<domain[0] || next.high>domain[1]) throw Error(`Intensity limits must stay between ${domain[0]} and ${domain[1]}.`);
    remember(source,next);syncDisplay();render();
  } catch(error) {displayError(error.message);}
}
function setOutline(color) {
  try{Display.color(color);updateLayer({color:color.toLowerCase()});}
  catch(error){displayError(error.message);}
}
function updateLayer(changes) {if(!frameData||busy)return;remember("layer",{...layerSettings(),...changes});syncDisplay();render();}
function changed() {
  const c=current(); c.dirty=true; if(c.editor.lastAction) c.actions.push(c.editor.lastAction);
  for(const id of [...(c.editor.lastAction?.labels_before || []),...(c.editor.lastAction?.labels_after || [])]) delete c.review.objects[String(id)];
  const ids=new Set(c.editor.objects().map(o=>String(o.id)));
  for(const id of Object.keys(c.review.objects)) if(!ids.has(id)) delete c.review.objects[id];
  c.review.status="corrected"; $("status").value="corrected";
  updateSelected(); render(); message("Unsaved changes — this frame and channel only.");
}
function updateSelected() {
  if(!channels.length) return;
  const e=current().editor, objects=e.objects(), cell=objects.find(o=>o.id===e.selected);
  $("selected").textContent=cell ? `Cell ${cell.id} · ${cell.area} pixels · ${current().review.objects[String(cell.id)] || "not reviewed"}` : `${objects.length} masks · ${e.selected ? "new label "+e.selected : "no cell selected"}`;
  let differences=0;
  for(let i=0;i<e.data.length;i++) differences+=e.data[i]!==current().original[i];
  $("difference-count").textContent=`${differences.toLocaleString()} pixels different from original Cellpose · ${current().actions.length} unsaved editing actions`;
  $("undo").disabled=!e.undoStack.length; $("redo").disabled=!e.redoStack.length;
  $("save").textContent=channels.some(c=>c.pending) ? "Retry save" : anyDirty() ? "Save changes ●" : "Save changes";
}
function applyCamera() {
  if(!frameData) return;
  canvas.style.width=(frameData.width*camera.scale)+"px";canvas.style.height=(frameData.height*camera.scale)+"px";
  canvas.style.left=camera.x+"px";canvas.style.top=camera.y+"px";
  $("zoom").value=Math.round(camera.scale*100);
  drawContourPreview();
}
function zoomTo(scale,x=stage.clientWidth/2,y=stage.clientHeight/2) {
  if(!frameData || !Number.isFinite(scale) || drawing) return;
  camera=Display.zoomAt(camera,scale,x,y);fitMode=false;applyCamera();
}
function fitImage() {
  if(!frameData) return;
  const scale=Math.max(.1,Math.min(16,(stage.clientWidth-24)/frameData.width,(stage.clientHeight-24)/frameData.height));
  camera={scale,x:(stage.clientWidth-frameData.width*scale)/2,y:(stage.clientHeight-frameData.height*scale)/2};
  fitMode=true;applyCamera();
}
function render() {
  if(drawRequest!==null) return;
  drawRequest=requestAnimationFrame(()=>{drawRequest=null;drawFrame();});
}
function drawFrame() {
  if(!frameData) return;
  const {width:w,height:h}=frameData, n=w*h, image=ctx.createImageData(w,h), out=image.data;
  const source=$("image-source").value, raw=frameData[source], settings=[0,1,2].map(c=>channelWindow(c,source));
  const layers=[0,1,2,3].map(layerSettings), visible=[0,1,2].filter(c=>Display.visible(layers[c],"image"));
  const bf=frameData.brightfield&&Display.visible(layers[3],"image")?frameData.brightfield:null;
  const bfSettings=bf?channelWindow(3,"brightfield"):null;
  const key=JSON.stringify([source,settings,visible,!!bf,bfSettings,layers[3].imageOpacity]);
  if(backgroundFrame!==frameData || backgroundKey!==key) {
    backgroundPixels=new Uint8ClampedArray(n*4);
    for(let i=0;i<n;i++) {
      backgroundPixels[i*4+3]=255;
      if(bf) {const level=Display.intensity(bf[i],bfSettings)*255*layers[3].imageOpacity;for(let k=0;k<3;k++)backgroundPixels[i*4+k]=level;}
      for(const c of visible) {
        const level=Display.intensity(raw[c*n+i],settings[c]);
        for(let k=0;k<3;k++) backgroundPixels[i*4+k]=Math.min(255,backgroundPixels[i*4+k]+COLORS[c][k]*level);
      }
    }
    backgroundFrame=frameData;backgroundKey=key;
  }
  out.set(backgroundPixels);
  const maskColours=layers.slice(0,3).map(layer=>Display.color(layer.color));
  {
    const visibleMasks=[0,1,2].filter(c=>Display.visible(layers[c],"masks"));
    const order=[...visibleMasks.filter(c=>c!==active),...visibleMasks.filter(c=>c===active)];
    for(const c of order) {
      const labels=$("original").checked ? channels[c].original : channels[c].editor.data;
      for(let i=0;i<n;i++) {
        const id=labels[i]; if(!id) continue;
        const x=i%w, y=Math.floor(i/w);
        const boundary=x===0||x===w-1||y===0||y===h-1||labels[i-1]!==id||labels[i+1]!==id||labels[i-w]!==id||labels[i+w]!==id;
        const opacity=Display.maskAlpha(layers[c],boundary);if(!opacity) continue;
        const selected=c===active&&(id===current().editor.selected||mergeIds.has(id));
        const color=selected?[255,255,255]:maskColours[c];
        for(let k=0;k<3;k++) out[i*4+k]=out[i*4+k]*(1-opacity)+color[k]*opacity;
      }
    }
  }
  if($("show-differences").checked&&Display.visible(layers[active],"masks")) for(let i=0;i<n;i++) {
    if(current().editor.data[i]!==current().original[i]) {out[i*4]=255;out[i*4+1]=203;out[i*4+2]=40;}
  }
  ctx.putImageData(image,0,0);
  syncLayers();
  drawContourPreview();
}
function drawContourPreview() {
  contourPreview.replaceChildren();
  if(!frameData || !polygon.length) return;
  contourPreview.setAttribute("viewBox",`0 0 ${frameData.width} ${frameData.height}`);
  Object.assign(contourPreview.style,{width:canvas.style.width,height:canvas.style.height,left:canvas.style.left,top:canvas.style.top});
  const line=document.createElementNS(contourPreview.namespaceURI,"polyline");
  line.setAttribute("points",polygon.map(p=>`${p.x},${p.y}`).join(" "));
  line.setAttribute("fill","none"); line.setAttribute("stroke","#ffe082");
  line.setAttribute("stroke-width","1"); line.setAttribute("stroke-dasharray","3 3");
  line.setAttribute("vector-effect","non-scaling-stroke");
  contourPreview.append(line);
  for(const p of polygon) {
    const dot=document.createElementNS(contourPreview.namespaceURI,"circle");
    dot.setAttribute("cx",p.x); dot.setAttribute("cy",p.y);
    dot.setAttribute("r",1.25/camera.scale); dot.setAttribute("fill","#ffe082");
    contourPreview.append(dot);
  }
}
function point(event) {
  const r=canvas.getBoundingClientRect();
  return {x:(event.clientX-r.left)*canvas.width/r.width,y:(event.clientY-r.top)*canvas.height/r.height};
}
canvas.addEventListener("pointerdown",event=>guarded(()=>{
  if(event.button!==0 || !ready()) return;
  const p=point(event), e=current().editor, tool=$("tool").value;
  if(tool==="pan") return;
  if(tool==="select") { e.selected=e.at(p.x,p.y); updateSelected(); render(); return; }
  if(tool==="merge") {const id=e.at(p.x,p.y); if(id) mergeIds.has(id)?mergeIds.delete(id):mergeIds.add(id); render(); message(`${mergeIds.size} cells chosen. Click Finish to merge.`); return;}
  if(tool==="contour"||tool==="redraw") {
    if(tool==="redraw"&&!e.selected) throw Error("Select a cell before replacing its contour.");
    polygon.push(p); render(); return;
  }
  if(tool!=="paint"&&!e.selected) throw Error("Select a cell first.");
  if(tool==="split"&&!e.data.includes(e.selected)) throw Error("Select an existing cell to split.");
  const radius=Number($("brush").value)/2;
  if(!Number.isFinite(radius)||radius<.5||radius>40) throw Error("Brush diameter must be between 1 and 80 pixels.");
  if(tool==="paint") e.beginPaint({brush_diameter_px:radius*2});
  else e.begin(tool==="split"?"Split cell":tool,tool,{brush_diameter_px:radius*2});
  e.dab(p.x,p.y,radius,tool!=="paint"); drawing=true; lastPoint=p;
  canvas.setPointerCapture(event.pointerId); render();
}));
canvas.addEventListener("pointermove",event=>guarded(()=>{
  if(!drawing) return;
  const p=point(event); current().editor.stroke(lastPoint,p,Number($("brush").value)/2,$("tool").value!=="paint");lastPoint=p;render();
}));
canvas.addEventListener("pointerup",event=>guarded(()=>{
  if(!drawing) return;
  drawing=false; canvas.releasePointerCapture(event.pointerId);
  const e=current().editor;
  try {if($("tool").value==="split"?e.finishSplit():e.commit()) changed();} finally {render();}
}));
canvas.addEventListener("pointercancel",()=>{if(drawing){current().editor.cancel();drawing=false;render();}});
function cursor() {canvas.style.cursor=spaceHeld||$("tool").value==="pan"?"grab":$("tool").value==="select"?"pointer":"crosshair";}
function stopPan() {
  if(pan && stage.hasPointerCapture(pan.id)) stage.releasePointerCapture(pan.id);
  pan=null;stage.classList.remove("panning");cursor();
}
stage.addEventListener("pointerdown",event=>{
  if(!frameData||busy||drawing||!(spaceHeld||$("tool").value==="pan"||event.button===1)) return;
  event.preventDefault();event.stopPropagation();fitMode=false;
  pan={id:event.pointerId,x:event.clientX,y:event.clientY,cameraX:camera.x,cameraY:camera.y};
  stage.setPointerCapture(event.pointerId);stage.classList.add("panning");
},true);
stage.addEventListener("pointermove",event=>{
  if(!pan||pan.id!==event.pointerId) return;
  camera.x=pan.cameraX+event.clientX-pan.x;camera.y=pan.cameraY+event.clientY-pan.y;applyCamera();
});
stage.addEventListener("pointerup",stopPan);stage.addEventListener("pointercancel",stopPan);
stage.addEventListener("wheel",event=>{
  if(!frameData) return;event.preventDefault();if(drawing||pan)return;
  const r=stage.getBoundingClientRect(), units=event.deltaMode===1?16:event.deltaMode===2?stage.clientHeight:1;
  const exponent=Math.max(-1,Math.min(1,-event.deltaY*units*(event.ctrlKey ? .01 : .002)));
  zoomTo(camera.scale*Math.exp(exponent),event.clientX-r.left-stage.clientLeft,event.clientY-r.top-stage.clientTop);
},{passive:false});
new ResizeObserver(()=>{if(fitMode)fitImage();}).observe(stage);
function finish() {
  if(!ready()) return;
  const e=current().editor,tool=$("tool").value;
  if(tool==="merge") { if(e.merge(mergeIds)) changed(); mergeIds.clear(); render(); }
  else if(tool==="contour"||tool==="redraw") {
    if(tool==="contour") e.selected=e.nextLabel();
    if(e.polygon(polygon,tool==="redraw")) changed(); polygon=[];render();
  }
}
async function save() {
  if(busy||!anyDirty()) return;
  if(!requireCompletedDrawing()) return;
  const name=$("reviewer").value.trim(); if(!name){message("Enter your name before saving.",true);$("reviewer").focus();return;}
  setBusy(true); let warning="";
  try {
    for(let channel=0;channel<3;channel++) {
      const c=channels[channel]; if(!c.dirty&&!c.pending) continue;
      c.pending ||= {request_id:crypto.randomUUID(),video:videoId,frame:frameData.frame,channel,
        base_revision:c.revision,original_hash:c.originalHash,reviewer:name,labels:encode(c.editor.data),
        status:c.review.status,objects:{...c.review.objects},notes:c.review.notes,actions:c.actions.slice()};
      try {const result=await api("/api/save",c.pending);c.revision=result.revision;c.pending=null;c.dirty=false;c.actions=[];warning=result.log_warning||warning;}
      catch(error) {if(error.status && error.status!==409) c.pending=null;throw error;}
    }
    frameCache.clear(); localStorage.setItem("imaging-reviewer",name);
    message(warning || "Saved. CSV and JSON change logs updated; original Cellpose predictions are preserved.",!!warning);
    await refreshLog().catch(error=>message("Masks saved. The log view could not refresh: "+error.message,true));
  } catch(error) {message(error.message+" Your unsaved changes are still in this tab.",true);}
  finally {setBusy(false);updateSelected();}
}
function reviewCell(status) {if(!ready())return; const c=current(),id=c.editor.selected;if(!id||!c.editor.data.includes(id)) throw Error("Select an existing cell first.");c.review.objects[String(id)]=status;c.dirty=true;updateSelected();}
$("video").addEventListener("change",()=>loadFrame($("video").value,0));
$("time").addEventListener("input",()=>loadFrame($("video").value,Number($("time").value)));
$("time").addEventListener("change",()=>{if(Number($("time").value)!==position)loadFrame($("video").value,Number($("time").value));});
$("frame-number").onchange=()=>{const index=video().frames.indexOf(Number($("frame-number").value));if(index<0){message("That frame is not available in this run.",true);$("frame-number").value=frameData.frame;}else loadFrame(videoId,index);};
function stepFrame(delta) {const target=pendingFrame||activeFrame||{video:videoId,position};return loadFrame(target.video,target.position+delta);}
$("previous").onclick=()=>stepFrame(-1);$("next").onclick=()=>stepFrame(1);
for(let c=0;c<3;c++) $("channel"+c).onclick=()=>{if(busy||drawing)return;if(polygon.length||mergeIds.size){message("Finish or cancel the current drawing before switching channels.",true);return;}selectChannel(c);};
for(let c=0;c<4;c++) {
  $("display"+c).onclick=()=>{if(busy||!frameData)return;displayActive=c;syncDisplay();};
  $("layer-mode"+c).onchange=()=>{if(busy||!frameData)return;if((drawing||polygon.length||mergeIds.size)&&c===active){$("layer-mode"+c).value=layerSettings(c).mode;message("Finish or cancel the drawing before hiding its layer.",true);return;}displayActive=c;updateLayer({mode:$("layer-mode"+c).value});};
}
for(const id of ["original","show-differences"]) $(id).addEventListener("input",render);
$("image-source").onchange=()=>{syncDisplay();render();};
for(const key of ["low","high"]) {
  $(key+"-range").oninput=()=>updateDisplay({[key]:Number($(key+"-range").value)});
  $(key+"-value").onchange=()=>updateDisplay({[key]:$(key+"-value").valueAsNumber});
}
$("channel-brightness").oninput=()=>updateDisplay({brightness:Number($("channel-brightness").value)});
$("channel-contrast").oninput=()=>updateDisplay({contrast:Number($("channel-contrast").value)});
$("auto-range").onclick=()=>{if(!frameData||busy)return;try{const source=displaySource(),n=frameData.width*frameData.height,values=displayActive===3?frameData.brightfield:frameData[source].subarray(displayActive*n,(displayActive+1)*n);if(!values)throw Error("No brightfield image is available.");updateDisplay({...Display.autoRange(values,frameData.intensity_domain?.[source]||[0,65535]),brightness:0,contrast:1});}catch(error){displayError(error.message);}};
$("reset-display").onclick=()=>{if(!frameData||busy)return;const source=displaySource(),domain=frameData.intensity_domain?.[source]||[0,65535],bounds=displayActive===3?frameData.display_bounds?.brightfield:frameData.display_bounds?.[source]?.[displayActive];updateDisplay({...Display.limits(bounds||domain,domain),brightness:0,contrast:1});updateLayer(Display.defaultLayer(displayActive));};
$("mask-style").onchange=()=>updateLayer({style:$("mask-style").value});
$("contour-opacity").oninput=()=>updateLayer({contourOpacity:Number($("contour-opacity").value)});
$("fill-opacity").oninput=()=>updateLayer({fillOpacity:Number($("fill-opacity").value)});
$("image-opacity").oninput=()=>updateLayer({imageOpacity:Number($("image-opacity").value)});
$("retry-preferences").onclick=()=>flushPreferences();
$("outline-color").oninput=()=>setOutline($("outline-color").value);
$("outline-preset").onchange=()=>{if($("outline-preset").value!=="custom")setOutline($("outline-preset").value);};
$("zoom").oninput=()=>{const value=$("zoom").valueAsNumber;if(value>=10&&value<=1600)zoomTo(value/100);};
$("zoom").onchange=()=>{zoomTo($("zoom").valueAsNumber/100);applyCamera();};
$("zoom-in").onclick=()=>zoomTo(camera.scale*1.25);$("zoom-out").onclick=()=>zoomTo(camera.scale/1.25);
$("zoom-reset").onclick=()=>zoomTo(1);$("fit").onclick=fitImage;
function changeTool(value) {
  if(busy) return false;
  if(value===$("tool").value) return true;
  if(!requireCompletedDrawing()) return false;
  $("tool").value=value;stopPan();
  document.querySelectorAll("[data-tool]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.tool===value)));
  $("hint").textContent={select:"Click inside a mask to select a cell; click empty background to deselect.",pan:"Drag to move the image. Scroll or pinch to zoom; Fit image brings it back.",paint:"Drag to paint. With no cell selected, a new mask is created. Otherwise, extend the selected cell. Use New cell for another cell.",erase:"Drag to erase pixels from the selected cell.",contour:"Click points around a new cell. The dashed line leaves the image visible. Enter / Finish saves the contour; Escape cancels.",redraw:"Select a cell first, then click its new contour and press Enter.",split:"Select a cell, then draw a cut all the way across it.",merge:"Click two or more cells, then Enter / Finish."}[value];render();cursor();
  return true;
}
function requireCompletedDrawing() {
  if(drawing||polygon.length||mergeIds.size) {
    message("Finish the current drawing / merge, or press Escape to cancel it, before using another tool or action.",true);
    return false;
  }
  return true;
}
$("tool").onchange=()=>{const value=$("tool").value;$("tool").value=document.querySelector('[data-tool][aria-pressed="true"]').dataset.tool;changeTool(value);};
$("new").onclick=()=>guarded(()=>{if(ready()&&requireCompletedDrawing()){current().editor.selected=current().editor.nextLabel();changeTool("paint");updateSelected();render();}});
document.querySelectorAll("[data-tool]").forEach(button=>button.onclick=()=>changeTool(button.dataset.tool));
$("discard").onclick=async()=>{if(busy||channels.some(c=>c.pending)){message("Resolve the pending save before discarding changes.",true);return;}if(!confirm("Discard unsaved changes in this frame and return to the last saved masks?"))return;polygon=[];mergeIds.clear();drawing=false;await loadFrame(videoId,position,true);};
$("finish").onclick=()=>guarded(finish);
$("delete").onclick=()=>guarded(()=>{if(ready()&&requireCompletedDrawing()&&current().editor.deleteSelected())changed();});
$("undo").onclick=()=>guarded(()=>{if(ready()&&requireCompletedDrawing()&&current().editor.undo())changed();});
$("redo").onclick=()=>guarded(()=>{if(ready()&&requireCompletedDrawing()&&current().editor.redo())changed();});
$("reset").onclick=()=>guarded(()=>{if(ready()&&current().editor.restore(current().original))changed();});
for(const [id,status] of [["cell-correct","correct"],["cell-incorrect","incorrect"],["cell-uncertain","uncertain"]]) $(id).onclick=()=>guarded(()=>reviewCell(status));
$("status").onchange=()=>guarded(()=>{if(ready()){current().review.status=$("status").value;current().dirty=true;updateSelected();}});
$("notes").oninput=()=>guarded(()=>{if(ready()){current().review.notes=$("notes").value;current().dirty=true;updateSelected();}});
$("save").onclick=save;
async function refreshLog() {
  const generation=++logRequest, id=videoId;
  const log=await api(`/api/correction-log?video=${encodeURIComponent(id)}`);
  if(generation!==logRequest || id!==videoId) return;
  $("history-list").replaceChildren();
  if(!log.actions.length) $("history-list").textContent="No saved corrections for this video. Save changes to record your actions.";
  for(const row of log.actions.slice(-100).reverse()) {
    const p=document.createElement("p");
    p.textContent=`Frame ${row.frame} · ${row.cell_type} · ${row.description||row.action} · ${row.reviewer||"Reviewer not recorded"} · ${new Date(row.saved_at).toLocaleString()} · ${row.changed_pixels ?? "Unrecorded"} pixels in this action; ${row.changed_pixels_from_original ?? "unrecorded"} different from original after this save. ${row.notes||""}`;
    $("history-list").append(p);
  }
}
$("history").onclick=()=>refreshLog().catch(error=>message(error.message,true));
$("export").onclick=async()=>{
  if(anyDirty()||drawing||polygon.length||mergeIds.size){message("Save or discard pending changes and finish drawing before exporting.",true);return;}if(busy)return;
  setBusy(true);message("Exporting saved masks and checking every plane…");
  try{const result=await api("/api/export",{video:videoId});$("export-result").textContent=`Saved ${result.frames} frames${result.all_source_frames?" (complete video)":" (available samples only)"}:\n${result.directory}`;const id=result.directory.split("/").pop();for(const file of ["masks_corrected.tif","manifest.json","edit_history.json","correction_log.csv","correction_log.json"]){const link=document.createElement("a");link.href=runURL(`/api/export-file?id=${id}&file=${file}`);link.textContent="Download "+file;$("export-result").append(link);}message("Export complete. Corrected masks, original prediction source, and complete change logs are saved together.");}
  catch(error){message(error.message,true);}finally{setBusy(false);}
};
window.addEventListener("beforeunload",event=>{if(anyDirty()||drawing||polygon.length||mergeIds.size||preferenceQueue.size||preferenceTask){event.preventDefault();event.returnValue="";}});
window.addEventListener("keydown",event=>{
  if(event.isComposing) return;
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="s"){event.preventDefault();save();return;}
  if(["INPUT","TEXTAREA","SELECT"].includes(event.target.tagName)||event.target.isContentEditable||busy)return;
  if(event.key===" "){event.preventDefault();spaceHeld=true;cursor();return;}
  if(event.repeat) return;
  if(!event.ctrlKey&&!event.metaKey&&!event.altKey) {
    const frameSteps={ArrowLeft:-1,ArrowUp:-1,ArrowRight:1,ArrowDown:1};
    if(!event.shiftKey&&frameSteps[event.key]!==undefined) {
      event.preventDefault();
      if(frameData) stepFrame(frameSteps[event.key]);
      return;
    }
    const tools={"1":"select","2":"pan","3":"paint","4":"erase","5":"contour","6":"redraw","7":"split","8":"merge",v:"select",h:"pan",b:"paint",e:"erase",p:"contour",r:"redraw",x:"split",m:"merge"};
    if(tools[event.key.toLowerCase()]){event.preventDefault();changeTool(tools[event.key.toLowerCase()]);return;}
    if(event.key==="9"||event.key.toLowerCase()==="n"){event.preventDefault();$("new").click();return;}
    if(event.key==="Delete"){event.preventDefault();$("delete").click();return;}
    if(event.key==="+"||event.key==="="){event.preventDefault();zoomTo(camera.scale*1.25);return;}
    if(event.key==="-"){event.preventDefault();zoomTo(camera.scale/1.25);return;}
    if(event.key==="0"){event.preventDefault();fitImage();return;}
  }
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="z"){event.preventDefault();$(event.shiftKey?"redo":"undo").click();}
  if(event.key==="Enter"){event.preventDefault();guarded(finish);}
  if(event.key==="Escape"){polygon=[];mergeIds.clear();if(drawing){current().editor.cancel();drawing=false;}render();}
});
window.addEventListener("keyup",event=>{if(event.key===" "){spaceHeld=false;cursor();}});
window.addEventListener("blur",()=>{spaceHeld=false;stopPan();});
async function refreshRuns() {
  const data=await api("/api/runs");
  $("run").replaceChildren(...data.runs.map(batch=>{const option=document.createElement("option"),source=batch.prediction_source;option.value=batch.id;option.disabled=!batch.available;option.textContent=`${source.label}${source.host?" ("+source.host+")":""} · ${batch.name}${batch.available?"":" · no local masks"}`;return option;}));
  $("run").value=runId||data.default_run;
  const unavailable=data.runs.filter(b=>!b.available).length+data.unavailable.length;
  $("batch-availability").textContent=`${data.runs.filter(b=>b.available).length} batches with local masks${unavailable?` · ${unavailable} unavailable here`:""}.`;
  return data;
}
async function selectBatch(nextRun) {
  if(busy||anyDirty()||drawing||polygon.length||mergeIds.size){$("run").value=runId;message("Save or discard mask edits and finish drawing before switching batches.",true);return;}
  if(!(await flushPreferences())){$("run").value=runId;return;}
  clearTimeout(prefetchTimer);setBusy(true);message("Opening segmentation batch…");
  try {
    const [nextCatalog,nextPreferences]=await Promise.all([api("/api/catalog",undefined,nextRun),api("/api/preferences",undefined,nextRun)]);
    if(!nextCatalog.videos.length) throw Error("This batch has no local masks.");
    catalog=nextCatalog;preferences=nextPreferences;runId=catalog.run_id;frameCache.clear();frameData=null;channels=[];logRequest++;
    ctx.clearRect(0,0,canvas.width,canvas.height);backgroundFrame=null;active=0;displayActive=0;fitMode=true;
    $("run").value=runId;$("run-label").textContent=`Batch: ${catalog.run_name} · NK / tumour / death reporter`;
    const source=catalog.prediction_source;
    $("source-label").textContent=`Original ${source.model} · ${source.label}${source.host?" ("+source.host+")":""} · ${source.device==="cuda"?"GPU":source.device||""}`;
    $("batch-source").textContent=`${source.model} · ${source.label}${source.host?" / "+source.host:""}${source.job_ids?" · jobs "+source.job_ids.join(", "):""}`;
    $("batch-source").title=`Plan ${source.plan_id}\nCorrections: ${catalog.review_directory}`;
    $("video").replaceChildren(...catalog.videos.map(v=>{const option=document.createElement("option");option.value=v.id;option.textContent=v.id;return option;}));
    $("log-csv").href=runURL("/api/correction-log?format=csv");$("log-json").href=runURL("/api/correction-log?download=1");
    preferenceStatus("Display preferences restored · changes save automatically.");
    videoId=catalog.videos[0].id;position=0;setBusy(false);await loadFrame(videoId,0,true);
  }catch(error){$("run").value=runId;message(error.message,true);}
  finally{setBusy(false);}
}
$("run").onchange=()=>selectBatch($("run").value);
$("refresh-runs").onclick=()=>{if(!busy)refreshRuns().catch(error=>message(error.message,true));};
(async()=>{try{const runs=await refreshRuns();$("reviewer").value=localStorage.getItem("imaging-reviewer")||"";await selectBatch(runs.default_run);}catch(error){message(error.message,true);}})();
