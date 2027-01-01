// Shared JS -> `mln_wire::json::Value` encoder used both by `mln_wire`'s
// wasm-bindgen bridge (`parseJsonBytesToWire`) and by browser hosts calling
// the C/Wasm API (`encodeJsonWire`).
//
// Wire tags match `mln_wire::json::Value` and `mln_style::feature::Value`:
//   0 = Null
//   1 = Bool (u8: 0 | 1)
//   2 = Uint (unsigned LEB128 varint)
//   3 = Int  (zigzag-encoded signed LEB128 varint)
//   4 = Double (IEEE 754 f64 little-endian)
//   5 = String (length varint + UTF-8 bytes)
//   6 = Array  (length varint + elements)
//   7 = Object (length varint + (key length varint + key UTF-8 + value)*)

const MAX_DEPTH = 127;
const MAX_EXACT_NEG_ZIGZAG = -0x10000000000000; // -2^52: (-v)*2 - 1 == 2^53 - 1
const MIN_I64 = -9223372036854775808n;
const MAX_U64 = 18446744073709551615n;
const INT_LITERAL_RE = /^-?(?:0|[1-9][0-9]*)$/;
const NEEDS_RAW_NUMBERS = Symbol("needsRawNumbers");
const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

function isWellFormedString(s) {
  if (typeof s.isWellFormed === "function") return s.isWellFormed();
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdfff) {
      if (c > 0xdbff || i + 1 >= s.length) return false;
      const next = s.charCodeAt(i + 1);
      if (next < 0xdc00 || next > 0xdfff) return false;
      i++;
    }
  }
  return true;
}

function encodeInternal(value, strict, retryRawNumbers) {
  let buf = new Uint8Array(256);
  let dv = new DataView(buf.buffer);
  let pos = 0;

  function ensure(extra) {
    if (pos + extra <= buf.length) return;
    let next = buf.length;
    while (next < pos + extra) next *= 2;
    const grown = new Uint8Array(next);
    grown.set(buf.subarray(0, pos));
    buf = grown;
    dv = new DataView(buf.buffer);
  }

  function writeVarint(n) {
    ensure(10);
    if (n <= 0xffffffff) {
      let x = n >>> 0;
      while (x >= 0x80) {
        buf[pos++] = (x & 0x7f) | 0x80;
        x >>>= 7;
      }
      buf[pos++] = x;
      return;
    }
    let hi = Math.floor(n / 0x100000000);
    let lo = n >>> 0;
    while (hi > 0 || lo >= 0x80) {
      buf[pos++] = (lo & 0x7f) | 0x80;
      lo = ((lo >>> 7) | (hi << 25)) >>> 0;
      hi >>>= 7;
    }
    buf[pos++] = lo;
  }

  function writeBigVarint(n) {
    ensure(10);
    let x = n;
    while (x >= 0x80n) {
      buf[pos++] = Number(x & 0x7fn) | 0x80;
      x >>= 7n;
    }
    buf[pos++] = Number(x);
  }

  function writeString(s) {
    if (strict && !isWellFormedString(s)) {
      throw new SyntaxError("unpaired UTF-16 surrogate in JSON string");
    }
    const maxBytes = s.length * 3;
    if (maxBytes < 0x80) {
      ensure(1 + maxBytes);
      const lenPos = pos++;
      const res = utf8Encoder.encodeInto(s, buf.subarray(pos));
      buf[lenPos] = res.written;
      pos += res.written;
      return;
    }
    const encoded = utf8Encoder.encode(s);
    writeVarint(encoded.length);
    ensure(encoded.length);
    buf.set(encoded, pos);
    pos += encoded.length;
  }

  function writeValue(v, depth) {
    if (v === null || v === undefined) {
      ensure(1);
      buf[pos++] = 0;
      return;
    }
    const t = typeof v;
    if (t === "boolean") {
      ensure(2);
      buf[pos++] = 1;
      buf[pos++] = v ? 1 : 0;
      return;
    }
    if (t === "bigint") {
      if (v >= 0n && v <= MAX_U64) {
        ensure(1);
        buf[pos++] = 2;
        writeBigVarint(v);
        return;
      }
      if (v < 0n && v >= MIN_I64) {
        ensure(1);
        buf[pos++] = 3;
        writeBigVarint((-v << 1n) - 1n);
        return;
      }
      const d = Number(v);
      if (!Number.isFinite(d)) {
        if (strict) throw new RangeError("JSON number out of range");
        ensure(1);
        buf[pos++] = 0;
        return;
      }
      ensure(9);
      buf[pos++] = 4;
      dv.setFloat64(pos, d, true);
      pos += 8;
      return;
    }
    if (t === "number") {
      if (!Number.isFinite(v)) {
        if (strict) throw new RangeError("JSON number out of range");
        ensure(1);
        buf[pos++] = 0;
        return;
      }
      if (Number.isInteger(v) && !Object.is(v, -0)) {
        if (v >= 0 && v <= 0x1fffffffffffff) {
          ensure(1);
          buf[pos++] = 2;
          writeVarint(v);
          return;
        }
        if (v < 0 && v >= MAX_EXACT_NEG_ZIGZAG) {
          ensure(1);
          buf[pos++] = 3;
          writeVarint(-v * 2 - 1);
          return;
        }
        if (v < MAX_EXACT_NEG_ZIGZAG && v >= -0x1fffffffffffff) {
          ensure(1);
          buf[pos++] = 3;
          writeBigVarint((BigInt(-v) << 1n) - 1n);
          return;
        }
        if (retryRawNumbers) {
          throw NEEDS_RAW_NUMBERS;
        }
      }
      ensure(9);
      buf[pos++] = 4;
      dv.setFloat64(pos, v, true);
      pos += 8;
      return;
    }
    if (t === "string") {
      ensure(1);
      buf[pos++] = 5;
      writeString(v);
      return;
    }
    if (Array.isArray(v)) {
      if (depth >= MAX_DEPTH) throw new Error("recursion limit exceeded");
      ensure(1);
      buf[pos++] = 6;
      const len = v.length;
      writeVarint(len);
      for (let i = 0; i < len; i++) {
        const item = v[i];
        writeValue(item === undefined ? null : item, depth + 1);
      }
      return;
    }
    if (t === "object") {
      if (depth >= MAX_DEPTH) throw new Error("recursion limit exceeded");
      const keys = Object.keys(v);
      const presentKeys = [];
      const presentValues = [];
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const member = v[k];
        if (member !== undefined) {
          presentKeys.push(k);
          presentValues.push(member);
        }
      }
      ensure(1);
      buf[pos++] = 7;
      writeVarint(presentKeys.length);
      for (let i = 0; i < presentKeys.length; i++) {
        writeString(presentKeys[i]);
        writeValue(presentValues[i], depth + 1);
      }
      return;
    }
    ensure(1);
    buf[pos++] = 0;
  }

  writeValue(value, 0);
  return buf.subarray(0, pos);
}

/**
 * Encodes a JavaScript JSON value into `mln_wire::json::Value` bytes suitable
 * for `MLN_JSON_VALUE_KIND_WIRE` / `MLN_JSON_DOCUMENT_KIND_WIRE`.
 *
 * Non-finite numbers (`NaN`, `Infinity`, `-Infinity`) and `undefined` array
 * elements encode as `null`, and `undefined` object properties are omitted,
 * matching `JSON.stringify`. `BigInt` values in `[i64::MIN, u64::MAX]` encode
 * losslessly as `Int`/`Uint`.
 *
 * @param {unknown} value
 * @returns {Uint8Array}
 */
export function encodeJsonWire(value) {
  return encodeInternal(value, false, false);
}

function rawNumberReviver(_key, value, context) {
  if (
    typeof value === "number" &&
    Number.isInteger(value) &&
    !Number.isSafeInteger(value) &&
    typeof context?.source === "string" &&
    INT_LITERAL_RE.test(context.source)
  ) {
    const bi = BigInt(context.source);
    if (bi >= MIN_I64 && bi <= MAX_U64) {
      return bi;
    }
  }
  return value;
}

function hasReviverSource() {
  let ok = false;
  JSON.parse("1", (_k, v, ctx) => {
    ok = typeof ctx?.source === "string";
    return v;
  });
  return ok;
}

// Exact parser fallback for valid JSON text when ES2025 `JSON.parse` reviver
// `context.source` is unavailable (e.g. Safari 16.4–18.3). Only reached after
// `JSON.parse(text)` has already validated RFC 8259 syntax and an integer
// outside JS's safe-integer range was encountered.
function parseExactJsonFallback(text) {
  let i = 0;
  const n = text.length;

  function skipWs() {
    while (i < n) {
      const c = text.charCodeAt(i);
      if (c === 32 || c === 9 || c === 10 || c === 13) i++;
      else break;
    }
  }

  function parseString() {
    const start = i++;
    while (i < n) {
      const c = text.charCodeAt(i++);
      if (c === 92) {
        i++;
      } else if (c === 34) {
        return JSON.parse(text.slice(start, i));
      }
    }
    throw new SyntaxError("unterminated JSON string");
  }

  function parseNumber() {
    const start = i;
    while (i < n) {
      const c = text.charCodeAt(i);
      if (
        (c >= 48 && c <= 57) ||
        c === 45 ||
        c === 43 ||
        c === 46 ||
        c === 101 ||
        c === 69
      ) {
        i++;
      } else {
        break;
      }
    }
    const tok = text.slice(start, i);
    if (tok.length >= 16 && INT_LITERAL_RE.test(tok)) {
      const bi = BigInt(tok);
      if (bi >= MIN_I64 && bi <= MAX_U64) return bi;
    }
    return Number(tok);
  }

  function parseVal(depth) {
    skipWs();
    const c = text.charCodeAt(i);
    if (c === 34) return parseString();
    if (c === 123) {
      if (depth >= MAX_DEPTH) throw new Error("recursion limit exceeded");
      i++;
      skipWs();
      const obj = {};
      if (text.charCodeAt(i) === 125) {
        i++;
        return obj;
      }
      while (true) {
        skipWs();
        const key = parseString();
        skipWs();
        i++; // ':'
        const val = parseVal(depth + 1);
        Object.defineProperty(obj, key, {
          value: val,
          writable: true,
          enumerable: true,
          configurable: true,
        });
        skipWs();
        if (text.charCodeAt(i++) === 125) return obj;
      }
    }
    if (c === 91) {
      if (depth >= MAX_DEPTH) throw new Error("recursion limit exceeded");
      i++;
      skipWs();
      const arr = [];
      if (text.charCodeAt(i) === 93) {
        i++;
        return arr;
      }
      while (true) {
        arr.push(parseVal(depth + 1));
        skipWs();
        if (text.charCodeAt(i++) === 93) return arr;
      }
    }
    if (c === 116) {
      i += 4;
      return true;
    }
    if (c === 102) {
      i += 5;
      return false;
    }
    if (c === 110) {
      i += 4;
      return null;
    }
    return parseNumber();
  }

  return parseVal(0);
}

/**
 * Parses UTF-8 JSON bytes using the browser's native `TextDecoder` +
 * `JSON.parse` and encodes the result as `mln_wire::json::Value` bytes.
 *
 * Rejects non-finite numeric overflows (such as `1e400`) and unpaired UTF-16
 * surrogates (`\uD800`). If any integer outside JS's safe-integer range is
 * encountered, re-parses with ES2025 `JSON.parse` reviver `context.source`
 * (or an exact-token fallback when unavailable, e.g. Safari 16.4–18.3) so
 * 64-bit integer literals (`[i64::MIN, u64::MAX]`) survive losslessly.
 *
 * @param {Uint8Array} bytes
 * @returns {Uint8Array}
 */
export function parseJsonBytesToWire(bytes) {
  const text = utf8Decoder.decode(bytes);
  const parsed = JSON.parse(text);
  try {
    return encodeInternal(parsed, true, true);
  } catch (err) {
    if (err === NEEDS_RAW_NUMBERS) {
      const exact = hasReviverSource()
        ? JSON.parse(text, rawNumberReviver)
        : parseExactJsonFallback(text);
      return encodeInternal(exact, true, false);
    }
    throw err;
  }
}

/**
 * Returns a short-decimal `f64` that rounds back bit-identically to `x` via
 * `Math.fround`, avoiding `f32`-to-`f64` widening noise (e.g. `0.3` instead
 * of `0.30000001192092896`) without linking Rust's `flt2dec` or `dec2flt`.
 *
 * @param {number} x
 * @returns {number}
 */
export function f32ToShortestF64(x) {
  if (!Number.isFinite(x) || x === 0) return x;
  for (let p = 1; p <= 9; p++) {
    const n = Number(x.toPrecision(p));
    if (Math.fround(n) === x) return n;
  }
  return x;
}
