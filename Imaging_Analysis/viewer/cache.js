/* Bounded, immutable review data. Only the displayed editor owns mutable labels. */
(function(root) {
  class ReviewCache {
    constructor(limit, count) { this.limit=limit;this.count=count;this.bytes=0;this.values=new Map();this.pending=new Map(); }
    get(key) {const item=this.values.get(key);if(!item)return null;this.values.delete(key);this.values.set(key,item);return item.value;}
    set(key,value,bytes) {
      if(this.values.has(key)){this.bytes-=this.values.get(key).bytes;this.values.delete(key);}
      if(bytes>this.limit)return value;
      this.values.set(key,{value,bytes});this.bytes+=bytes;
      while(this.bytes>this.limit||this.values.size>this.count){const oldest=this.values.keys().next().value;this.bytes-=this.values.get(oldest).bytes;this.values.delete(oldest);}
      return value;
    }
    async load(key,loader) {
      const saved=this.get(key);if(saved)return saved;
      if(this.pending.has(key))return this.pending.get(key);
      const task=(async()=>{const {value,bytes}=await loader();return this.set(key,value,bytes);})();
      this.pending.set(key,task);
      try{return await task;}finally{this.pending.delete(key);}
    }
    clear(){this.values.clear();this.bytes=0;}
  }
  root.ReviewCache=ReviewCache;
  if(typeof module==='object')module.exports=ReviewCache;
})(globalThis);
