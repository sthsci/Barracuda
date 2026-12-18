/* Integer-pixel editing, independent of the browser and display colours. */
"use strict";
(function (root) {
  class MaskEditor {
    constructor(width, height, labels) {
      if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || labels.length !== width * height) {
        throw Error("Mask dimensions do not match the image");
      }
      this.width = width;
      this.height = height;
      this.data = new Uint32Array(labels);
      this.selected = 0;
      this.undoStack = [];
      this.redoStack = [];
      this.serial = 0;
      this.active = null;
      this.lastAction = null;
    }

    at(x, y) {
      x = Math.floor(x); y = Math.floor(y);
      return x >= 0 && y >= 0 && x < this.width && y < this.height ? this.data[y * this.width + x] : 0;
    }

    nextLabel() {
      let max = this.selected;
      for (const id of this.data) if (id > max) max = id;
      if (max >= 4294967295) throw Error("No unused cell label is available in this frame");
      return max + 1;
    }

    begin(description, action = "brush", details = {}) {
      if (this.active) throw Error("Finish the current stroke first");
      this.active = {description, action, details, changes: new Map(), selectedBefore: this.selected};
    }

    put(index, value) {
      if (!this.active) throw Error("An editing operation must be started first");
      if (index < 0 || index >= this.data.length || this.data[index] === value) return;
      if (!this.active.changes.has(index)) this.active.changes.set(index, this.data[index]);
      this.data[index] = value;
    }

    cancel() {
      if (!this.active) return;
      for (const [index, value] of this.active.changes) this.data[index] = value;
      this.selected = this.active.selectedBefore;
      this.active = null;
    }

    commit() {
      if (!this.active) return false;
      const {changes, description, action, details, selectedBefore} = this.active;
      const effective = [...changes].filter(([index, value]) => this.data[index] !== value);
      this.active = null;
      if (!effective.length) return false;
      const indices = Uint32Array.from(effective, pair => pair[0]);
      const before = Uint32Array.from(effective, pair => pair[1]);
      const after = Uint32Array.from(indices, index => this.data[index]);
      const step = {indices, before, after, description, action, details, selectedBefore, selectedAfter: this.selected};
      this.lastAction = this.actionRecord(action, step, before, after);
      step.actionId = this.lastAction.id;
      this.undoStack.push(step);
      this.redoStack = [];
      let bytes = this.undoStack.reduce((total, step) => total + step.indices.byteLength * 3, 0);
      while (this.undoStack.length > 1 && (bytes > 16 * 1024 * 1024 || this.undoStack.length > 100)) {
        bytes -= this.undoStack.shift().indices.byteLength * 3;
      }
      this.serial++;
      return true;
    }

    actionRecord(action, step, before, after) {
      let x0 = this.width, y0 = this.height, x1 = 0, y1 = 0;
      for (const index of step.indices) {
        const x = index % this.width, y = Math.floor(index / this.width);
        x0 = Math.min(x0, x); y0 = Math.min(y0, y);
        x1 = Math.max(x1, x + 1); y1 = Math.max(y1, y + 1);
      }
      const undo = action === "undo", redo = action === "redo";
      return {
        id: crypto.randomUUID().replaceAll("-", ""), timestamp_utc: new Date().toISOString(), action,
        description: (undo ? "Undo: " : redo ? "Redo: " : "") + step.description,
        selected_label_before: undo ? step.selectedAfter : step.selectedBefore,
        selected_label_after: undo ? step.selectedBefore : step.selectedAfter,
        labels_before: [...new Set(before)].filter(id => id !== 0).sort((a, b) => a - b),
        labels_after: [...new Set(after)].filter(id => id !== 0).sort((a, b) => a - b),
        changed_pixels: step.indices.length, bbox_yx: [y0, x0, y1, x1],
        details: {...step.details}, undo_of: undo ? step.actionId : null, redo_of: redo ? step.actionId : null
      };
    }

    undo() {
      if (this.active) return false;
      const step = this.undoStack.pop();
      if (!step) return false;
      step.indices.forEach((index, k) => { this.data[index] = step.before[k]; });
      this.selected = step.selectedBefore;
      this.lastAction = this.actionRecord("undo", step, step.after, step.before);
      this.redoStack.push(step);
      this.serial++;
      return step.description;
    }

    redo() {
      if (this.active) return false;
      const step = this.redoStack.pop();
      if (!step) return false;
      step.indices.forEach((index, k) => { this.data[index] = step.after[k]; });
      this.selected = step.selectedAfter;
      this.lastAction = this.actionRecord("redo", step, step.before, step.after);
      this.undoStack.push(step);
      this.serial++;
      return step.description;
    }

    beginPaint(details = {}) {
      const label = this.selected || this.nextLabel();
      const createsCell = !this.data.includes(label);
      this.begin(createsCell ? "Paint new cell" : "paint", "paint", {...details, creates_cell: createsCell});
      this.selected = label;
    }

    dab(x, y, radius, erase = false) {
      if (!this.selected) throw Error("Select a cell or choose New cell first");
      radius = Math.max(0.5, radius);
      const x0 = Math.max(0, Math.floor(x - radius)), x1 = Math.min(this.width - 1, Math.ceil(x + radius));
      const y0 = Math.max(0, Math.floor(y - radius)), y1 = Math.min(this.height - 1, Math.ceil(y + radius));
      for (let py = y0; py <= y1; py++) for (let px = x0; px <= x1; px++) {
        if ((px + 0.5 - x) ** 2 + (py + 0.5 - y) ** 2 > radius ** 2) continue;
        const index = py * this.width + px, old = this.data[index];
        if (erase ? old === this.selected : old === 0 || old === this.selected) this.put(index, erase ? 0 : this.selected);
      }
    }

    stroke(from, to, radius, erase = false) {
      const distance = Math.hypot(to.x - from.x, to.y - from.y);
      const steps = Math.max(1, Math.ceil(distance / Math.max(0.35, radius / 3)));
      for (let i = 0; i <= steps; i++) {
        this.dab(from.x + (to.x - from.x) * i / steps, from.y + (to.y - from.y) * i / steps, radius, erase);
      }
    }

    polygon(points, replace = false) {
      if (points.length < 3 || points.some(p => !Number.isFinite(p.x) || !Number.isFinite(p.y))) {
        throw Error("Place at least three points around the cell");
      }
      if (!this.selected) this.selected = this.nextLabel();
      this.begin(replace ? "Replace cell contour" : "Draw cell contour", replace ? "replace_contour" : "draw_contour",
        {points_xy: points.map(point => [point.x, point.y])});
      if (replace) this.data.forEach((id, i) => { if (id === this.selected) this.put(i, 0); });
      const y0 = Math.max(0, Math.floor(Math.min(...points.map(p => p.y))));
      const y1 = Math.min(this.height - 1, Math.ceil(Math.max(...points.map(p => p.y))));
      let painted = 0;
      for (let y = y0; y <= y1; y++) {
        const crossings = [];
        for (let i = 0; i < points.length; i++) {
          const a = points[i], b = points[(i + 1) % points.length], scan = y + 0.5;
          if ((a.y > scan) !== (b.y > scan)) crossings.push(a.x + (scan - a.y) * (b.x - a.x) / (b.y - a.y));
        }
        crossings.sort((a, b) => a - b);
        for (let i = 0; i + 1 < crossings.length; i += 2) {
          const left = Math.max(0, Math.ceil(crossings[i] - 0.5));
          const right = Math.min(this.width - 1, Math.ceil(crossings[i + 1] - 0.5) - 1);
          for (let x = left; x <= right; x++) {
            const index = y * this.width + x;
            if (!this.data[index] || this.data[index] === this.selected) { this.put(index, this.selected); painted++; }
          }
        }
      }
      if (!painted) { this.cancel(); throw Error("Draw around an area of the image that is not occupied by another cell"); }
      return this.commit();
    }

    deleteSelected() {
      if (!this.selected) return false;
      this.begin("Delete cell " + this.selected, "delete_cell");
      this.data.forEach((id, index) => { if (id === this.selected) this.put(index, 0); });
      this.selected = 0;
      return this.commit();
    }

    merge(ids) {
      const selected = new Set([...ids].filter(id => id > 0));
      const existing = new Set(this.data);
      if (selected.size < 2 || [...selected].some(id => !existing.has(id))) throw Error("Choose at least two existing cells to join");
      const target = selected.values().next().value;
      this.begin("Join cells " + [...selected].join(", "), "merge",
        {selected_labels: [...selected], target_label: target});
      this.data.forEach((id, index) => { if (selected.has(id)) this.put(index, target); });
      this.selected = target;
      return this.commit();
    }

    finishSplit() {
      if (!this.active || !this.active.changes.size) { this.cancel(); return false; }
      const seen = new Uint8Array(this.data.length), queue = new Uint32Array(this.data.length), components = [];
      for (let start = 0; start < this.data.length; start++) {
        if (seen[start] || this.data[start] !== this.selected) continue;
        let head = 0, tail = 1;
        queue[0] = start; seen[start] = 1;
        const component = [];
        while (head < tail) {
          const index = queue[head++], x = index % this.width, y = Math.floor(index / this.width);
          component.push(index);
          const neighbors = [];
          if (x) neighbors.push(index - 1);
          if (x + 1 < this.width) neighbors.push(index + 1);
          if (y) neighbors.push(index - this.width);
          if (y + 1 < this.height) neighbors.push(index + this.width);
          for (const next of neighbors) if (!seen[next] && this.data[next] === this.selected) {
            seen[next] = 1; queue[tail++] = next;
          }
        }
        components.push(component);
      }
      if (components.length < 2) { this.cancel(); throw Error("Draw all the way across the selected cell to split it"); }
      components.sort((a, b) => b.length - a.length);
      let id;
      try {
        id = this.nextLabel();
        if (id + components.length - 2 > 4294967295) throw Error("No unused labels available");
      } catch (error) { this.cancel(); throw error; }
      for (const component of components.slice(1)) {
        for (const index of component) this.put(index, id);
        id++;
      }
      return this.commit();
    }

    restore(labels, description = "Reset frame to starting masks", action = "reset_frame") {
      if (labels.length !== this.data.length) throw Error("Mask dimensions differ");
      this.begin(description, action);
      labels.forEach((id, index) => this.put(index, id));
      this.selected = 0;
      return this.commit();
    }

    objects() {
      const objects = new Map();
      this.data.forEach((id, index) => {
        if (!id) return;
        if (!objects.has(id)) objects.set(id, {id, area: 0, x: 0, y: 0});
        const row = objects.get(id);
        row.area++; row.x += index % this.width + 0.5; row.y += Math.floor(index / this.width) + 0.5;
      });
      return [...objects.values()].sort((a, b) => a.id - b.id).map(row => ({...row, x: row.x / row.area, y: row.y / row.area}));
    }
  }

  function decode(encoded, bytes) {
    const binary = atob(encoded), buffer = new ArrayBuffer(binary.length), raw = new Uint8Array(buffer);
    if (![1,2,4].includes(bytes) || binary.length % bytes) throw Error("Invalid pixel buffer");
    for (let i = 0; i < binary.length; i++) raw[i] = binary.charCodeAt(i);
    if (bytes === 1) return raw;
    const view = new DataView(buffer), values = bytes === 4 ? new Uint32Array(binary.length / bytes) : new Uint16Array(binary.length / bytes);
    for (let i = 0; i < values.length; i++) values[i] = bytes === 4 ? view.getUint32(i * bytes, true) : view.getUint16(i * bytes, true);
    return values;
  }

  function encode(values) {
    const buffer = new ArrayBuffer(values.length * 4), view = new DataView(buffer);
    values.forEach((value, index) => view.setUint32(index * 4, value, true));
    const raw = new Uint8Array(buffer), chunks = [];
    for (let i = 0; i < raw.length; i += 16384) chunks.push(String.fromCharCode(...raw.subarray(i, i + 16384)));
    return btoa(chunks.join(""));
  }

  const api = {MaskEditor, decode, encode};
  if (typeof module !== "undefined") module.exports = api;
  else root.SegmentationEditor = api;
})(typeof window !== "undefined" ? window : globalThis);
