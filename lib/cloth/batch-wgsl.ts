/**
 * Exact batching of cloth documents (lib/cloth/batch.ts): one launch serves every document of a batch. This module
 * rewrites a compiled WGSL module so each workgroup works on the document of its workgroup_id.z (`cbDoc`):
 *
 *  - every per-document storage binding becomes an arena of slots: `V[i]` reads `V[cbDoc * S + i]`, S the slot's
 *    element stride (a constant, or a uniform word for strides only known at bind time), and a struct of u32 arrays
 *    flattens to one u32 arena (`V.m[i]` reads `V[cbDoc * S + offset(m) + i]`);
 *  - a per-document uniform struct becomes an array of padded slots: `P.f` reads `P[cbDoc].v.f`;
 *  - every user function takes `cbDoc` as its first parameter and every call passes it on;
 *  - every entry point begins `let cbDoc = workgroup_id.z;` and exits at once for an empty slot (`cbU[cbDoc].x == 0`);
 *  - an indirectly dispatched entry also exits at once beyond its own document's counts (the dispatch carries the
 *    largest over the batch), read through a workgroup variable and workgroupUniformLoad so every barrier stays in
 *    uniform control flow, and its `num_workgroups` is its own document's counts.
 *
 * Each document's workgroups therefore run the same instructions on the same data whatever the other slots hold (the
 * module does not depend on which slots are filled). It is not the unbatched module's code bit for bit (Metal compiles
 * a slot-indexed uniform read differently), so every cloth document runs this form (batch.ts). A local that shadows an arena or uniform is renamed through its scope. Anything the rewrite cannot prove it
 * handles (a bare use of an arena variable, a parameter that shadows one, a struct of other members) fails explicitly.
 */

export interface ClothBatchWGSLArena {
  /** Slot stride in bytes (a constant), or a WGSL u32 expression for the slot stride in elements (e.g. a uniform word). */
  readonly bytes?: number;
  readonly elements?: string;
  /** arrayLength(&V) in the unbatched binding (elements); required only where the module calls arrayLength. */
  readonly length?: number;
}

export interface ClothBatchWGSLOptions {
  /** Slots the module is compiled for (the doc uniform holds capacity + 1 records: one per slot, then the batch record).
   * The cloth solver and detector always pass CLOTH_BATCH_SLOTS, so the code does not depend on a batch's size. */
  readonly capacity: number;
  /** Arena bindings by `binding` (group 0) or `group:binding`. */
  readonly arenas: Readonly<Record<string, ClothBatchWGSLArena>>;
  /** Per-document uniform structs by binding (group 0): the struct's byte size (each slot padded to 16 B). */
  readonly uniforms: Readonly<Record<string, number>>;
  /** Group-0 binding of the doc uniform `cbU: array<vec4u, capacity + 1>`. */
  readonly docBinding: number;
  /** Statements run first in an entry (after the empty-slot exit), before the arena rewrite (so they index arenas
   * unbatched). */
  readonly gates?: Readonly<Record<string, string>>;
  /** Indirectly dispatched entries: a vec3u expression (unbatched indexing) holding the document's own counts. */
  readonly indirect?: Readonly<Record<string, string>>;
}

const SCALAR_BYTES: Record<string, number> = { u32: 4, i32: 4, f32: 4, 'atomic<u32>': 4, 'atomic<i32>': 4, vec4f: 16, vec4u: 16, vec4i: 16, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<i32>': 16, vec2f: 8, vec2u: 8, 'vec2<f32>': 8, 'vec2<u32>': 8 };

function fail(message: string): never { throw new Error(`Cloth batch WGSL: ${message}`); }

/** Index of the bracket closing the one at `open` (any of ( [ { <-free). */
function closing(src: string, open: number): number {
  const pairs: Record<string, string> = { '(': ')', '[': ']', '{': '}' };
  const stack: string[] = [];
  for (let i = open; i < src.length; i++) {
    const c = src[i]!;
    if (pairs[c]) stack.push(pairs[c]!);
    else if (c === ')' || c === ']' || c === '}') {
      if (stack.pop() !== c) fail(`unbalanced ${c} at ${i}`);
      if (!stack.length) return i;
    }
  }
  return fail(`unclosed bracket at ${open}`);
}

/** The text of a generic's arguments starting at `<` (nested generics allowed). */
function generic(src: string, open: number): { inner: string; end: number } {
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    if (src[i] === '<') depth++;
    else if (src[i] === '>' && --depth === 0) return { inner: src.slice(open + 1, i), end: i };
  }
  return fail(`unclosed generic at ${open}`);
}

/** Split at top-level commas. */
function splitTop(s: string): string[] {
  const out: string[] = []; let depth = 0, at = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i]!;
    if (c === '<' || c === '(' || c === '[') depth++;
    else if (c === '>' || c === ')' || c === ']') depth--;
    else if (c === ',' && depth === 0) { out.push(s.slice(at, i)); at = i + 1; }
  }
  out.push(s.slice(at));
  return out.map(x => x.trim()).filter(x => x.length);
}

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, '');
}

const word = (name: string) => new RegExp(`(?<![\\w.])${name}(?![\\w])`, 'g');

/** The bodies of struct declarations: a member there may share a binding's name without being a use of it. */
function structBodies(src: string): [number, number][] {
  const out: [number, number][] = [];
  for (const m of src.matchAll(/\bstruct\s+\w+\s*\{/g)) out.push([m.index!, closing(src, m.index! + m[0].length - 1)]);
  return out;
}
const inside = (ranges: [number, number][], at: number) => ranges.some(([a, b]) => at > a && at < b);

function renameShadows(src: string, name: string): string {
  const re = new RegExp(`\\b(?:let|var|const)\\s+(${name})\\b(?!\\s*<)`, 'g');
  for (;;) {
    const m = re.exec(src);
    if (!m) return src;
    const at = m.index + m[0].length - name.length;
    let depth = 0, open = -1;
    for (let i = at; i >= 0 && open < 0; i--) {
      if (src[i] === '}') depth++;
      else if (src[i] === '{') { if (depth === 0) open = i; else depth--; }
    }
    if (open < 0) fail(`the local ${name} is not inside a block`);
    const end = closing(src, open), stmt = src.indexOf(';', at);
    if (stmt < 0 || stmt > end) fail(`the local ${name} has no statement end in its block`);
    const local = `cbL_${name}`;
    const tail = src.slice(stmt, end).replace(word(name), local);
    src = src.slice(0, at) + local + src.slice(at + name.length, stmt) + tail + src.slice(end);
    re.lastIndex = at + local.length;
  }
}

interface ArenaVar { name: string; elem: number; members?: Map<string, number>; stride: string; length?: number }

/** Rewrite `NAME[expr]` (and `NAME.member[expr]` for a flattened struct) everywhere, innermost first. */
function rewriteIndex(src: string, v: ArenaVar): string {
  const re = new RegExp(`(?<![\\w.])${v.name}\\s*(\\.\\s*(\\w+)\\s*)?\\[`, 'g');
  let out = '', at = 0;
  for (;;) {
    re.lastIndex = at;
    const m = re.exec(src);
    if (!m) break;
    const open = m.index + m[0].length - 1, close = closing(src, open);
    let base = `cbDoc * ${v.stride}`;
    if (v.members) {
      const member = m[2];
      if (member === undefined || !v.members.has(member)) fail(`${v.name} is a flattened struct; ${member ?? 'a whole-struct index'} is not one of its array members`);
      const offset = v.members.get(member)!;
      if (offset) base += ` + ${offset}u`;
    } else if (m[1]) fail(`${v.name}.${m[2]} indexes a member of a non-struct arena`);
    const inner = rewriteIndex(src.slice(open + 1, close), v);
    out += src.slice(at, m.index) + `${v.name}[${base} + u32(${inner})]`;
    at = close + 1;
  }
  return out + src.slice(at);
}

export function clothBatchWGSL(source: string, o: ClothBatchWGSLOptions): string {
  if (!(Number.isInteger(o.capacity) && o.capacity >= 1)) fail(`a batch needs at least one slot, got ${o.capacity}`);
  let src = stripComments(source);
  if (/\bcb[A-Z]\w*|\bcbDoc\b/.test(src)) fail('the module already uses the reserved cb prefix');
  // Module-scope bindings.
  const declRe = /@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)\s*var\s*(<[^>]*>)?\s*(\w+)\s*:\s*([^;]+);/g;
  const arenas: ArenaVar[] = [];
  const uniforms: { name: string; type: string; bytes: number }[] = [];
  const seen = new Set<string>();
  const decls: { start: number; end: number; text: string }[] = [];
  for (const m of src.matchAll(declRe)) {
    const group = m[1]!, binding = m[2]!, space = m[3] ?? '', name = m[4]!, type = m[5]!.trim();
    const key = group === '0' ? binding : `${group}:${binding}`;
    seen.add(key);
    if (o.docBinding !== undefined && group === '0' && Number(binding) === o.docBinding) fail(`binding ${binding} (${name}) collides with the doc uniform`);
    const arena = o.arenas[key], uniform = group === '0' ? o.uniforms[binding] : undefined;
    if (arena && uniform !== undefined) fail(`binding ${key} is both an arena and a uniform`);
    if (uniform !== undefined) {
      if (!/uniform/.test(space)) fail(`binding ${key} (${name}) is not a uniform`);
      uniforms.push({ name, type, bytes: uniform });
      decls.push({ start: m.index!, end: m.index! + m[0].length, text: `@group(0) @binding(${binding}) var<uniform> ${name}: array<cbSlot_${name}, ${o.capacity}>;` });
      continue;
    }
    if (!arena) continue;
    if (!/storage/.test(space)) fail(`arena binding ${key} (${name}) is not a storage buffer`);
    let elemType: string, members: Map<string, number> | undefined;
    if (type.startsWith('array')) {
      const g = generic(type, type.indexOf('<')), parts = splitTop(g.inner);
      elemType = parts[0]!;
    } else {
      // A struct of u32 arrays (fixed sizes, then optionally one runtime-sized) flattens to one u32 arena.
      const sm = new RegExp(`struct\\s+${type}\\s*\\{`).exec(src);
      if (!sm) fail(`arena binding ${key} (${name}) has type ${type}, neither an array nor a module struct`);
      const body = src.slice(sm.index + sm[0].length, closing(src, sm.index + sm[0].length - 1));
      members = new Map(); let offset = 0, runtime = false;
      for (const field of splitTop(body)) {
        const fm = /^(\w+)\s*:\s*array\s*<\s*u32\s*(?:,\s*(\d+)u?\s*)?>$/.exec(field);
        if (!fm || runtime) fail(`struct ${type} (binding ${key}) has a member other than u32 arrays: ${field}`);
        members.set(fm[1]!, offset);
        if (fm[2] === undefined) runtime = true; else offset += Number(fm[2]);
      }
      elemType = 'u32';
    }
    const elem = SCALAR_BYTES[elemType.replace(/\s+/g, '')];
    if (!elem) fail(`arena binding ${key} (${name}) has element type ${elemType}`);
    let stride: string;
    if (arena.bytes !== undefined) {
      if (!(arena.bytes > 0 && arena.bytes % elem === 0)) fail(`arena ${key} stride ${arena.bytes} B is not a whole number of ${elem} B elements`);
      stride = `${arena.bytes / elem}u`;
    } else if (arena.elements !== undefined) {
      if (elem !== 16) fail(`arena ${key} takes an element stride expression; only vec4 bindings may`);
      stride = `(${arena.elements})`;
    } else fail(`arena ${key} has no stride`);
    arenas.push({ name, elem, ...(members ? { members } : {}), stride, ...(arena.length !== undefined ? { length: arena.length } : {}) });
    const access = /read_write/.test(space) ? 'read_write' : 'read';
    decls.push({ start: m.index!, end: m.index! + m[0].length, text: `@group(${group}) @binding(${binding}) var<storage, ${access}> ${name}: array<${members ? 'u32' : elemType}>;` });
  }
  for (const key of Object.keys(o.uniforms)) if (!seen.has(key)) fail(`uniform binding ${key} is not declared`);
  // Parameters must not shadow an arena or uniform (a shadowing local is renamed below).
  for (const name of [...arenas.map(a => a.name), ...uniforms.map(u => u.name)]) {
    for (const m of src.matchAll(/\bfn\s+\w+\s*\(/g)) {
      const open = m.index! + m[0].length - 1;
      if (splitTop(src.slice(open + 1, closing(src, open))).some(p => new RegExp(`^(?:@\\w+(?:\\([^)]*\\))?\\s*)*${name}\\s*:`).test(p)))
        fail(`a parameter shadows the batched binding ${name}`);
    }
  }
  // Replace the declarations (back to front).
  for (const d of decls.sort((a, b) => b.start - a.start)) src = src.slice(0, d.start) + d.text + src.slice(d.end);
  // A local that shadows an arena or uniform is renamed through its scope (from its declaration to the end of its
  // block, its initializer excluded, as WGSL scopes it), so the rewrites below see only the binding's own uses.
  for (const name of [...arenas.map(a => a.name), ...uniforms.map(u => u.name)]) src = renameShadows(src, name);
  // Functions: entries take cbDoc from workgroup_id.z; every other function takes it as its first parameter.
  const fnRe = /\bfn\s+(\w+)\s*\(/g;
  const fns: { name: string; at: number; open: number; entry: boolean }[] = [];
  for (const m of src.matchAll(fnRe)) {
    const before = src.slice(0, m.index!), lastEnd = Math.max(before.lastIndexOf(';'), before.lastIndexOf('}'));
    fns.push({ name: m[1]!, at: m.index!, open: m.index! + m[0].length - 1, entry: /@compute/.test(before.slice(lastEnd + 1)) });
  }
  const helpers = new Set(fns.filter(f => !f.entry).map(f => f.name));
  const entries = new Set(fns.filter(f => f.entry).map(f => f.name));
  for (const name of Object.keys(o.gates ?? {})) if (!entries.has(name)) fail(`gate for unknown entry ${name}`);
  for (const name of Object.keys(o.indirect ?? {})) if (!entries.has(name)) fail(`indirect gate for unknown entry ${name}`);
  // Edit back to front so offsets stay valid: parameters and prologues.
  const workgroupVars: string[] = [];
  for (const f of [...fns].sort((a, b) => b.at - a.at)) {
    const close = closing(src, f.open), params = src.slice(f.open + 1, close);
    if (!f.entry) {
      src = src.slice(0, f.open + 1) + (params.trim() ? `cbDoc: u32, ${params}` : 'cbDoc: u32') + src.slice(close);
      continue;
    }
    const list = splitTop(params), find = (builtin: string) => {
      for (const p of list) { const pm = new RegExp(`@builtin\\(\\s*${builtin}\\s*\\)\\s*(\\w+)\\s*:`).exec(p); if (pm) return pm[1]!; }
      return undefined;
    };
    if (list.some(p => !/^@builtin/.test(p))) fail(`entry ${f.name} has a non-builtin parameter`);
    let wg = find('workgroup_id'), li = find('local_invocation_index');
    const extra: string[] = [];
    if (!wg) { wg = 'cbWG'; extra.push('@builtin(workgroup_id) cbWG: vec3u'); }
    const own = o.indirect?.[f.name];
    if (own && !li) { li = 'cbLI'; extra.push('@builtin(local_invocation_index) cbLI: u32'); }
    let newParams = [...list, ...extra];
    let prologue = `\n  let cbDoc = ${wg}.z;\n  if (cbU[cbDoc].x == 0u) { return; }\n`;
    if (own) {
      const nwg = find('num_workgroups');
      if (nwg) newParams = newParams.map(p => p.replace(new RegExp(`(@builtin\\(\\s*num_workgroups\\s*\\)\\s*)${nwg}\\b`), '$1cbNWG'));
      const v = `cbOwn_${f.name}`;
      workgroupVars.push(`var<workgroup> ${v}: vec3u;`);
      prologue += `  if (${li} == 0u) { ${v} = ${own}; }\n  let cbOwn = workgroupUniformLoad(&${v});\n  if (${wg}.x >= cbOwn.x || ${wg}.y >= cbOwn.y || cbOwn.z == 0u) { return; }\n`;
      if (nwg) prologue += `  let ${nwg} = cbOwn;\n`;
    }
    prologue += o.gates?.[f.name] ? `  ${o.gates[f.name]}\n` : '';
    const bodyOpen = src.indexOf('{', close);
    if (!/^\s*(->[^{]*)?$/.test(src.slice(close + 1, bodyOpen))) fail(`entry ${f.name} has an unexpected signature`);
    src = src.slice(0, f.open + 1) + newParams.join(', ') + src.slice(close, bodyOpen + 1) + prologue + src.slice(bodyOpen + 1);
  }
  // Calls of helpers pass cbDoc on (not the declarations, which already took it).
  for (const name of helpers) {
    src = src.replace(new RegExp(`(?<![\\w.])(fn\\s+)?${name}\\s*\\(\\s*(\\)?)`, 'g'), (all, decl: string | undefined, empty: string) =>
      decl ? all : empty ? `${name}(cbDoc)` : `${name}(cbDoc, `);
  }
  // Arena indexing and arrayLength.
  for (const v of arenas) {
    src = src.replace(new RegExp(`arrayLength\\s*\\(\\s*&\\s*${v.name}\\s*\\)`, 'g'), () => {
      if (v.length === undefined) fail(`arrayLength(&${v.name}) needs the unbatched binding length`);
      return `${v.length}u`;
    });
    src = rewriteIndex(src, v);
    // Every remaining use is the declaration or an indexed access.
    const members = structBodies(src);
    const uses = [...src.matchAll(word(v.name))].filter(m => !inside(members, m.index!)).filter(m => !/\[\s*cbDoc\s*\*/.test(src.slice(m.index! + v.name.length, m.index! + v.name.length + 12)));
    if (uses.length !== 1) fail(`${v.name} has a use the arena rewrite does not cover: ${src.slice(Math.max(0, (uses[1] ?? uses[0])!.index! - 40), (uses[1] ?? uses[0])!.index! + 40)}`);
  }
  // Per-document uniforms.
  const structs: string[] = [];
  for (const u of uniforms) {
    src = src.replace(new RegExp(`(?<![\\w.])${u.name}\\s*\\.`, 'g'), `${u.name}[cbDoc].v.`);
    const members = structBodies(src);
    const left = [...src.matchAll(word(u.name))].filter(m => !inside(members, m.index!)).filter(m => !src.startsWith('[cbDoc].v.', m.index! + u.name.length));
    if (left.length !== 1) fail(`uniform ${u.name} has a use other than a member access`);
    structs.push(`struct cbSlot_${u.name} { @align(16) @size(${Math.ceil(u.bytes / 16) * 16}) v: ${u.type} }`);
  }
  // Directives (enable, requires, diagnostic) must stay ahead of every declaration.
  const directives: string[] = [];
  src = src.replace(/^[ \t]*(?:enable|requires|diagnostic)\b[^;]*;[ \t]*$/gm, d => { directives.push(d.trim()); return ''; });
  return `${directives.join('\n')}\n${structs.join('\n')}\n${src}\n${workgroupVars.join('\n')}\n@group(0) @binding(${o.docBinding}) var<uniform> cbU: array<vec4u, ${o.capacity + 1}>;\n`;
}
