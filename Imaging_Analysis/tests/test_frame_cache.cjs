const assert = require('node:assert/strict');
const {test} = require('node:test');
const ReviewCache = require('../viewer/cache.js');
const {MaskEditor, decode} = require('../viewer/editor.js');

test('cache evicts by both memory and frame count, retaining recently used frames', () => {
  const cache=new ReviewCache(12,2);
  cache.set('a',{frame:0},4);cache.set('b',{frame:1},4);cache.get('a');cache.set('c',{frame:2},4);
  assert.equal(cache.get('b'),null);assert.equal(cache.bytes,8);
  cache.set('d',{frame:3},10);
  assert.equal(cache.values.size,1);assert.equal(cache.bytes,10);
  cache.clear();assert.equal(cache.bytes,0);
});
test('prefetch requests are shared and failures can be retried', async () => {
  const cache=new ReviewCache(100,8);let resolve,calls=0;
  const loader=()=>{calls++;return new Promise(r=>resolve=r);};
  const first=cache.load('frame',loader),second=cache.load('frame',loader);
  resolve({value:{pixels:1},bytes:4});
  assert.deepEqual(await first,await second);assert.equal(calls,1);
  await assert.rejects(cache.load('bad',async()=>{throw Error('missing');}));
  assert.equal(cache.pending.has('bad'),false);
  assert.deepEqual(await cache.load('bad',async()=>({value:{pixels:2},bytes:4})),{pixels:2});
});
test('editing does not mutate cached pixels; byte decoding preserves all intensities', () => {
  const pixels=new Uint32Array([0,7,80000,0]);
  const editor=new MaskEditor(2,2,pixels);editor.selected=7;editor.deleteSelected();
  assert.deepEqual([...pixels],[0,7,80000,0]);
  const raw=Uint8Array.from({length:256},(_,i)=>i);
  assert.deepEqual(decode(Buffer.from(raw).toString('base64'),1),raw);
  assert.throws(()=>decode('AA==',4),/pixel buffer/);
});
