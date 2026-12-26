// Node 24 does not yet implement Map upsert used during damage previews.
if (!Map.prototype.getOrInsert) Object.defineProperty(Map.prototype, "getOrInsert", {
  configurable:true, writable:true, value(key, value) {
    if (!this.has(key)) this.set(key, value);
    return this.get(key);
  }
});
