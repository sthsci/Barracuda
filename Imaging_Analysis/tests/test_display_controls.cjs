const assert = require("node:assert/strict");
const {test} = require("node:test");
const D = require("../viewer/display.js");
const {MaskEditor} = require("../viewer/editor.js");

test("intensity windows recover native faint values and clip outside the limits", () => {
  const settings = D.validate({low:1000,high:3000,brightness:0,contrast:1});
  assert.equal(D.intensity(0,settings),0);
  assert.equal(D.intensity(2000,settings),.5);
  assert.equal(D.intensity(65535,settings),1);
  assert.equal(D.intensity(NaN,settings),0);
  assert.equal(D.intensity(1500,{...settings,low:1000,high:2000}),.5);
});
test("brightness and contrast apply independently without changing image values or channel settings", () => {
  const settings = Object.freeze({low:0,high:1,brightness:0,contrast:1});
  const pixels = new Float32Array([0,.25,.5,.75,1]), before=pixels.slice();
  const brighter=D.validate({...settings,brightness:.1});
  assert.ok(Math.abs(D.intensity(.25,brighter)-.35)<1e-12);
  assert.equal(D.intensity(.25,{...settings,contrast:2}),0);
  pixels.forEach(value=>D.intensity(value,brighter));
  assert.deepEqual(pixels,before);
  assert.equal(D.intensity(.25,settings),.25);
  assert.throws(()=>D.validate({...settings,low:1}),/Low intensity/);
  assert.throws(()=>D.validate({...settings,high:NaN}),/finite/);
  assert.throws(()=>D.validate({...settings,contrast:0}),/range/);
});
test("transport retains 16-bit detector values and full-precision model input", () => {
  const integers=Buffer.alloc(8);
  [0,256,22691,65535].forEach((value,i)=>integers.writeUInt16LE(value,i*2));
  assert.deepEqual(D.decodeImage(integers.toString("base64"),"u2"),new Uint16Array([0,256,22691,65535]));
  const floats=Buffer.alloc(12);
  [0,.1234567,1].forEach((value,i)=>floats.writeFloatLE(value,i*4));
  assert.deepEqual(D.decodeImage(floats.toString("base64"),"f4"),new Float32Array([0,.1234567,1]));
  assert.throws(()=>D.decodeImage("AQ==","u2"),/buffer/);
  assert.throws(()=>D.decodeImage("AQ==","x"),/buffer/);
});
test("automatic limits exclude rare outliers, preserve pixels and handle flat signals", () => {
  const pixels=new Float32Array(1001).fill(100);
  for(let i=0;i<1001;i++) pixels[i]=100+i;
  pixels[0]=0;pixels[1000]=65535;
  const before=pixels.slice(), range=D.autoRange(pixels,[0,65535]);
  assert.deepEqual(range,{low:110,high:1099});
  assert.deepEqual(pixels,before);
  for(const [value,domain] of [[0,[0,65535]],[65535,[0,65535]],[0,[0,1]],[1,[0,1]]]) {
    const limits=D.autoRange(new Float32Array(20).fill(value),domain);
    D.validate({...limits,brightness:0,contrast:1});
    assert.ok(limits.low>=domain[0] && limits.high<=domain[1]);
  }
  assert.throws(()=>D.autoRange([NaN,Infinity],[0,1]),/No finite/);
});
test("flat saved display bounds remain usable and colour controls reject malformed input", () => {
  assert.deepEqual(D.limits([65535,65535],[0,65535]),{low:65534,high:65535});
  assert.deepEqual(D.color("#Aa00fF"),[170,0,255]);
  assert.throws(()=>D.color("red"),/colour/);
});
test("zoom keeps the image point under the pointer fixed and respects limits", () => {
  const camera={scale:.8,x:42,y:16}, cursor={x:210,y:170};
  const next=D.zoomAt(camera,2,cursor.x,cursor.y);
  assert.equal((cursor.x-next.x)/next.scale,(cursor.x-camera.x)/camera.scale);
  assert.equal((cursor.y-next.y)/next.scale,(cursor.y-camera.y)/camera.scale);
  assert.deepEqual(D.zoomAt(next,.8,cursor.x,cursor.y),camera);
  assert.equal(D.zoomAt(camera,100,0,0).scale,16);
  assert.equal(D.zoomAt(camera,.001,0,0).scale,.1);
});
test("editing after zoom and pan addresses the original pixel grid and leaves baseline immutable", () => {
  const labels=new Uint32Array(512*512), original=labels.slice();
  const editor=new MaskEditor(512,512,labels);
  const camera=D.zoomAt({scale:1,x:0,y:0},3,200,200);
  camera.x+=27;camera.y-=14;
  const x=220.5,y=210.5;
  const screen={x:camera.x+x*camera.scale,y:camera.y+y*camera.scale};
  editor.selected=1;editor.begin("Paint","paint");
  editor.dab((screen.x-camera.x)/camera.scale,(screen.y-camera.y)/camera.scale,.5);
  editor.commit();
  assert.equal(editor.at(220,210),1);
  assert.equal(editor.data.filter(Boolean).length,1);
  assert.deepEqual(labels,original);
  editor.undo();assert.deepEqual(editor.data,original);
});
test("image and mask visibility are independent, including a hidden layer", () => {
  for(const [mode,image,masks] of [["both",true,true],["image",true,false],["masks",false,true],["hidden",false,false]]) {
    assert.equal(D.visible({mode},"image"),image);
    assert.equal(D.visible({mode},"masks"),masks);
  }
  assert.deepEqual(D.defaultLayer(3),{mode:"image",imageOpacity:.45});
  const nk=D.defaultLayer(0),tumour=D.defaultLayer(1);nk.color="#ffffff";
  assert.equal(tumour.color,"#19ee53");assert.equal(D.defaultLayer(0).color,"#2d69ff");
});
test("contours, fill and combined opacity respect visibility and selected zero opacity", () => {
  const layer={...D.defaultLayer(0),contourOpacity:.7,fillOpacity:.4};
  assert.equal(D.maskAlpha(layer,false),0);
  assert.equal(D.maskAlpha(layer,true),.7);
  assert.equal(D.maskAlpha({...layer,style:"filled"},false),.4);
  assert.equal(D.maskAlpha({...layer,style:"filled"},true),.4);
  assert.ok(Math.abs(D.maskAlpha({...layer,style:"both"},true)-.82)<1e-12);
  assert.equal(D.maskAlpha({...layer,style:"both"},false),.4);
  assert.equal(D.maskAlpha({...layer,mode:"image"},true),0);
  assert.equal(D.maskAlpha({...layer,style:"both",contourOpacity:0,fillOpacity:0},true),0);
});
