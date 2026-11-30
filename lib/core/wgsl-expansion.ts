/**
 * The size a WGSL entry point reaches once every call is inlined and every constant-trip loop is unrolled: the shape the
 * Metal compiler's LLVM pass pipeline gives a compute kernel (GPU code inlines every function; a loop whose bounds are
 * literals unrolls), and the measure its memory follows. A kernel whose expansion grows past the compiler's budget is
 * killed in MTLCompilerService (llvm::CloneBasicBlock under "exceeded mem limit"), and the pipeline never builds: the
 * scene cannot start. 2026-12-01: the brick engine's uTransfer with surface tension on cloned nbfCapillary (two
 * curvatures, each over a face's 16 finer normals) into each of its unrolled face loops' iterations, 9 copies.
 *
 * The estimate counts non-blank source characters: a function's own text once, a callee's expansion at each call
 * site, and a loop body times its trip count where `for(var v=A;v<B;v++)` (or `<=`, `+=k`) has literal bounds. A loop
 * whose bounds read anything else (a lane index, a run's ends) counts once, as the compiler cannot unroll it fully.
 * Only functions defined in the module expand; builtins count as their call text. A block under `if(X)` or `if(X&&...)`
 * with X a `const X:bool=false` is dead code the compiler drops, and counts nothing.
 */

interface WgslFunction { readonly name: string; readonly body: string }

const FN = /\bfn\s+([A-Za-z_]\w*)\s*\(/g;

/** The index just past the brace that closes the one at `open`. */
function closeBrace(code: string, open: number): number {
  let depth = 0;
  for (let i = open; i < code.length; i++) {
    const ch = code[i];
    if (ch === "{") depth++;
    else if (ch === "}" && --depth === 0) return i + 1;
  }
  throw new Error(`wgslExpansion: unbalanced braces from ${open}`);
}

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function functionsOf(code: string): Map<string, WgslFunction> {
  const out = new Map<string, WgslFunction>();
  for (const m of code.matchAll(FN)) {
    const open = code.indexOf("{", m.index! + m[0].length);
    if (open < 0) continue;
    out.set(m[1]!, { name: m[1]!, body: code.slice(open + 1, closeBrace(code, open) - 1) });
  }
  return out;
}

const INT = String.raw`(-?\d+)[iu]?`;
const LOOP = new RegExp(String.raw`^for\s*\(\s*var\s+(\w+)\s*(?::\s*\w+\s*)?=\s*${INT}\s*;\s*(\w+)\s*(<=?)\s*${INT}\s*;\s*(\w+)\s*(\+\+|\+=\s*${INT})\s*\)`);

/** A `for` header's trip count when its bounds are literals, else 1. */
function tripCount(header: string): number {
  const m = LOOP.exec(header);
  if (!m || m[1] !== m[3] || m[1] !== m[6]) return 1;
  const from = Number(m[2]), to = Number(m[5]) + (m[4] === "<=" ? 1 : 0), step = m[7] === "++" ? 1 : Number(m[8]);
  return step > 0 && to > from ? Math.ceil((to - from) / step) : 0;
}

/** The expanded size of each entry point's call tree (non-blank characters), for the named entries or every function. */
export function wgslExpansion(code: string, entries?: readonly string[]): Map<string, number> {
  const text = stripComments(code), fns = functionsOf(text), memo = new Map<string, number>();
  const off = new Set([...text.matchAll(/\bconst\s+(\w+)\s*:\s*bool\s*=\s*false\s*;/g)].map(m => m[1]!));
  const sizeOf = (name: string, stack: readonly string[]): number => {
    const known = memo.get(name);
    if (known !== undefined) return known;
    if (stack.includes(name)) throw new Error(`wgslExpansion: recursion through ${name}`);
    const size = blockSize(fns.get(name)!.body, [...stack, name]);
    memo.set(name, size);
    return size;
  };
  const blockSize = (body: string, stack: readonly string[]): number => {
    let size = 0, i = 0;
    while (i < body.length) {
      if (body.startsWith("for", i) && !/\w/.test(body[i - 1] ?? " ") && /^for\s*\(/.test(body.slice(i, i + 8))) {
        const open = body.indexOf("{", i), close = closeBrace(body, open);
        const header = body.slice(i, open);
        size += 3 + blockSize(header.slice(3), stack) + tripCount(header) * blockSize(body.slice(open + 1, close - 1), stack);
        i = close;
        continue;
      }
      const dead = /^if\s*\(\s*(\w+)\s*(\)|&&)/.exec(body.slice(i, i + 96));
      if (dead && off.has(dead[1]!) && !/\w/.test(body[i - 1] ?? " ")) {
        const open = body.indexOf("{", i);
        i = closeBrace(body, open);
        continue;
      }
      const call = /^([A-Za-z_]\w*)\s*\(/.exec(body.slice(i, i + 96));
      if (call && !/\w/.test(body[i - 1] ?? " ")) {
        if (fns.has(call[1]!) && call[1] !== stack[stack.length - 1]) size += sizeOf(call[1]!, stack);
        size += call[0].replace(/\s/g, "").length;
        i += call[0].length;
        continue;
      }
      if (!/\s/.test(body[i]!)) size++;
      i++;
    }
    return size;
  };
  const out = new Map<string, number>();
  for (const name of entries ?? [...fns.keys()]) {
    if (!fns.has(name)) throw new Error(`wgslExpansion: no function ${name}`);
    out.set(name, sizeOf(name, []));
  }
  return out;
}
