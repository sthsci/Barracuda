const assert = require("node:assert/strict");
const {MaskEditor, encode, decode} = require("../viewer/editor.js");
const {test} = require("node:test");

function fixture() {
  const labels = new Uint32Array(20 * 16);
  for (let y = 2; y < 12; y++) for (let x = 2; x < 9; x++) labels[y * 20 + x] = 7;
  for (let y = 4; y < 14; y++) for (let x = 11; x < 18; x++) labels[y * 20 + x] = 80000;
  return new MaskEditor(20, 16, labels);
}
const box = (x0, y0, x1, y1) => [{x:x0,y:y0},{x:x1,y:y0},{x:x1,y:y1},{x:x0,y:y1}];

test("continuous brush adds pixels without stealing a neighbor; undo is exact", () => {
  const e = fixture(), before = e.data.slice(); e.selected = 7;
  e.begin("Brush"); e.stroke({x:7.5,y:7.5}, {x:18,y:7.5}, 1); assert.ok(e.commit());
  assert.equal(e.at(10,7), 7); assert.equal(e.at(13,7), 80000);
  assert.equal(e.data.filter(x => x === 80000).length, before.filter(x => x === 80000).length);
  const after = e.data.slice(); e.undo(); assert.deepEqual(e.data,before);
  e.redo(); assert.deepEqual(e.data,after);
});
test("painting without a selection creates a new cell and preserves earlier masks and history", () => {
  const e=fixture(); e.selected=7;
  e.begin("Earlier correction","erase"); e.dab(3.5,3.5,.6,true); e.commit();
  const earlier=e.data.slice(), earlierAction=e.lastAction.id;
  e.selected=0;
  e.beginPaint({brush_diameter_px:2});
  e.stroke({x:9.5,y:7.5},{x:14.5,y:7.5},1); assert.ok(e.commit());
  const added=e.data.slice();
  assert.equal(e.at(9,7),80001); assert.equal(e.at(13,7),80000);
  assert.equal(e.at(3,3),0); assert.equal(e.undoStack[0].actionId,earlierAction);
  assert.equal(e.lastAction.description,"Paint new cell");
  assert.equal(e.lastAction.details.creates_cell,true);
  assert.deepEqual(e.lastAction.labels_after,[80001]);
  e.undo(); assert.deepEqual(e.data,earlier); assert.equal(e.selected,0);
  e.redo(); assert.deepEqual(e.data,added); assert.equal(e.selected,80001);
});
test("selected-cell painting extends that label and cancelling a new mask restores the selection", () => {
  const e=fixture(); e.selected=7;
  e.beginPaint(); e.dab(9.5,7.5,1); e.commit();
  assert.equal(e.at(9,7),7); assert.equal(e.lastAction.details.creates_cell,false);
  const before=e.data.slice(); e.selected=0;
  e.beginPaint(); e.dab(10,15,2); e.cancel();
  assert.deepEqual(e.data,before); assert.equal(e.selected,0);
});
test("eraser trims only the selected object and cancelled strokes restore it", () => {
  const e = fixture(), original = e.data.slice(); e.selected = 7;
  e.begin("Erase"); e.stroke({x:2,y:7}, {x:18,y:7}, 2, true); e.commit();
  assert.equal(e.at(5,7),0); assert.equal(e.at(13,7),80000);
  e.undo(); assert.deepEqual(e.data,original);
  e.begin("Cancelled"); e.dab(5,5,3,true); e.cancel(); assert.deepEqual(e.data,original);
});
test("polygon adds a new cell, clips at borders, and preserves neighboring labels", () => {
  const e = fixture(), baseline = e.data.slice(); e.selected = e.nextLabel();
  assert.equal(e.selected,80001); assert.ok(e.polygon(box(-10,-10,5,5)));
  assert.equal(e.at(0,0),80001); assert.equal(e.at(3,3),7); assert.equal(e.at(5,0),0);
  e.undo(); assert.deepEqual(e.data,baseline);
});
test("contour replacement removes old tails and respects other cells", () => {
  const e = fixture(); e.selected = 7;
  e.polygon(box(6,6,14,10),true);
  assert.equal(e.at(3,3),0); assert.equal(e.at(7,7),7); assert.equal(e.at(10,7),7); assert.equal(e.at(12,7),80000);
  const before = e.data.slice();
  assert.throws(()=>e.polygon(box(30,30,40,40),true),/Draw around/);
  assert.deepEqual(e.data,before);
});
test("delete and merge preserve IDs, distinguish cells, and support undo/redo", () => {
  const e = fixture(), before=e.data.slice(); e.selected = 7;
  e.deleteSelected(); assert.equal(e.objects().length,1); assert.equal(e.selected,0);
  e.undo(); assert.deepEqual(e.data,before); assert.equal(e.selected,7);
  e.merge(new Set([80000,7])); assert.equal(e.objects().length,1); assert.equal(e.selected,80000);
  assert.equal(e.data.filter(x=>x>0).length,before.filter(x=>x>0).length);
  e.undo(); assert.deepEqual(e.data,before);
  assert.throws(()=>e.merge(new Set([7,88])),/existing/);
});
test("splitting gives disconnected pieces separate labels; incomplete cut is rejected", () => {
  const e=fixture(), before=e.data.slice(); e.selected=7;
  e.begin("Cut"); e.stroke({x:1,y:7},{x:10,y:7},.6,true); e.finishSplit();
  assert.equal(e.objects().length,3); assert.notEqual(e.at(4,4),e.at(4,9));
  assert.equal(e.at(13,7),80000); e.undo(); assert.deepEqual(e.data,before);
  e.begin("Short cut"); e.dab(4,4,1,true);
  assert.throws(()=>e.finishSplit(),/all the way/); assert.deepEqual(e.data,before);
});
test("uint32 label IDs survive transport and cannot wrap at the maximum", () => {
  const values=new Uint32Array([0,65535,65536,2**31+4,2**32-1]);
  assert.deepEqual(decode(encode(values),4),values);
  const e=new MaskEditor(5,1,values); assert.throws(()=>e.nextLabel(),/No unused/);
});
test("edits are isolated per frame; reset and undo preserve exact baseline", () => {
  const a=fixture(),b=fixture(),baseline=a.data.slice();
  a.selected=7; a.deleteSelected(); assert.deepEqual(b.data,baseline);
  const deleted=a.data.slice(); a.restore(baseline); assert.deepEqual(a.data,baseline);
  a.undo(); assert.deepEqual(a.data,deleted); a.redo(); assert.deepEqual(a.data,baseline);
});
test("no-op operations leave history alone and editing after undo drops redo", () => {
  const e=fixture(); e.selected=7;
  e.begin("No change"); e.dab(13,7,1); assert.equal(e.commit(),false); assert.equal(e.undoStack.length,0);
  e.deleteSelected(); e.undo(); e.selected=80000; e.deleteSelected();
  assert.equal(e.redoStack.length,0);
});
test("each action records its cells, bounds and time; undo and redo refer to the original", () => {
  const e=fixture(); e.selected=7;
  e.begin("Trim contour","erase",{brush_diameter_px:2}); e.dab(3.5,3.5,1,true); e.commit();
  const action=e.lastAction;
  assert.equal(action.action,"erase");
  assert.deepEqual(action.labels_before,[7]); assert.deepEqual(action.labels_after,[]);
  assert.equal(action.changed_pixels,5); assert.deepEqual(action.bbox_yx,[2,2,5,5]);
  assert.equal(action.details.brush_diameter_px,2);
  assert.match(action.id,/^[a-f0-9]{32}$/); assert.ok(Number.isFinite(Date.parse(action.timestamp_utc)));
  e.undo(); assert.equal(e.lastAction.action,"undo"); assert.equal(e.lastAction.undo_of,action.id);
  assert.deepEqual(e.lastAction.labels_before,[]); assert.deepEqual(e.lastAction.labels_after,[7]);
  e.redo(); assert.equal(e.lastAction.action,"redo"); assert.equal(e.lastAction.redo_of,action.id);
});
test("drawing, merging and resetting supply descriptive journal metadata", () => {
  const e=fixture(); e.selected=e.nextLabel(); e.polygon(box(0,0,2,2));
  assert.equal(e.lastAction.action,"draw_contour");
  assert.deepEqual(e.lastAction.details.points_xy,[[0,0],[2,0],[2,2],[0,2]]);
  e.selected=7; e.polygon(box(3,3,5,5),true);
  assert.equal(e.lastAction.action,"replace_contour");
  e.merge([7,80000]); assert.deepEqual(e.lastAction.details.selected_labels,[7,80000]);
  assert.equal(e.lastAction.details.target_label,7);
  e.restore(new Uint32Array(320)); assert.equal(e.lastAction.action,"reset_frame");
});
