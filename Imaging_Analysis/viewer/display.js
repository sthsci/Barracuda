/* Display-only math: zebrafish intensity windows and CBX1 pointer-anchored zoom. */
"use strict";
(function(root) {
  const clamp=(value,low,high)=>Math.max(low,Math.min(high,value));
  function validate(value) {
    for(const key of ["low","high","brightness","contrast"]) if(!Number.isFinite(value[key])) throw Error("Enter finite display values.");
    if(value.high<=value.low) throw Error("Low intensity must be smaller than high intensity.");
    if(value.brightness<-.5||value.brightness>.5||value.contrast<.1||value.contrast>5) throw Error("Brightness or contrast is outside its range.");
    return {...value};
  }
  function intensity(value,settings) {
    if(!Number.isFinite(value)) return 0;
    const window=(value-settings.low)/(settings.high-settings.low);
    return clamp((window-.5)*settings.contrast+.5+settings.brightness,0,1);
  }
  function color(hex) {
    if(!/^#[0-9a-f]{6}$/i.test(hex)) throw Error("Choose a valid contour colour.");
    return [1,3,5].map(start=>parseInt(hex.slice(start,start+2),16));
  }
  function decodeImage(text,type) {
    const binary=atob(text), raw=new Uint8Array(binary.length);
    for(let i=0;i<binary.length;i++) raw[i]=binary.charCodeAt(i);
    if(type==="u1") return raw;
    const size=type==="u2"?2:type==="f4"?4:0;
    if(!size||raw.length%size) throw Error("Invalid image buffer.");
    const view=new DataView(raw.buffer), values=type==="u2"?new Uint16Array(raw.length/size):new Float32Array(raw.length/size);
    for(let i=0;i<values.length;i++) values[i]=type==="u2"?view.getUint16(i*size,true):view.getFloat32(i*size,true);
    return values;
  }
  function limits(bounds,domain) {
    let low=clamp(bounds[0],...domain), high=clamp(bounds[1],...domain);
    if(!Number.isFinite(low)||!Number.isFinite(high)) throw Error("Image intensity limits are unavailable.");
    if(!(high>low)) {
      const step=(domain[1]-domain[0])<=1?.001:1;
      low=Math.max(domain[0],low-step); high=Math.min(domain[1],high+step);
      if(!(high>low)) [low,high]=domain;
    }
    return {low,high};
  }
  function autoRange(values,domain) {
    const sorted=Float32Array.from(values).filter(Number.isFinite).sort(), n=sorted.length;
    if(!n) throw Error("No finite image values are available for automatic limits.");
    return limits([sorted[Math.floor((n-1)*.01)],sorted[Math.ceil((n-1)*.999)]],domain);
  }
  function zoomAt(camera,scale,x,y) {
    scale=clamp(scale,.1,16);
    return {scale,x:x-(x-camera.x)*scale/camera.scale,y:y-(y-camera.y)*scale/camera.scale};
  }
  function defaultLayer(channel) {
    if(channel===3) return {mode:"image",imageOpacity:.45};
    return {mode:channel===2?"hidden":"both",style:"contours",color:["#2d69ff","#19ee53","#ff374c"][channel],contourOpacity:1,fillOpacity:.35};
  }
  function visible(layer,kind) {return layer.mode==="both"||layer.mode===kind;}
  function maskAlpha(layer,boundary) {
    if(!visible(layer,"masks")) return 0;
    const fill=layer.style==="contours"?0:layer.fillOpacity;
    const contour=boundary&&layer.style!=="filled"?layer.contourOpacity:0;
    return contour+fill*(1-contour);
  }
  const api={validate,intensity,color,decodeImage,limits,autoRange,zoomAt,defaultLayer,visible,maskAlpha};
  if(typeof module==="object") module.exports=api; else root.ImagingDisplay=api;
})(typeof window!=="undefined"?window:globalThis);
