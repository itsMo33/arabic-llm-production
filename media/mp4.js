// Minimal MP4 writer for one H.264 track with a constant frame rate and no B-frames.
const u32 = (n) => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255], u16 = (n) => [(n >> 8) & 255, n & 255];
const str = (s) => [...s].map((x) => x.charCodeAt(0)), zero = (n) => new Array(n).fill(0);
const box = (type, ...parts) => { const b = parts.flat(); return [...u32(b.length + 8), ...str(type), ...b]; };
const full = (type, flags, ...p) => box(type, u32(flags), ...p);
const MATRIX = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000].flatMap(u32);
export function mp4(chunks, avcC, w, h, fps) {
  const n = chunks.length, scale = fps * 1000, delta = 1000, dur = n * delta;
  const ftyp = box('ftyp', str('isom'), u32(512), str('isomiso2avc1mp41'));
  const moov = (offset) => {
    const avc1 = box('avc1', zero(6), u16(1), zero(16), u16(w), u16(h), u32(0x480000), u32(0x480000), u32(0), u16(1), zero(32), u16(24), u16(0xffff), box('avcC', [...avcC]));
    const keys = chunks.flatMap((k, i) => (k.key ? [i + 1] : []));
    const stbl = box('stbl', full('stsd', 0, u32(1), avc1), full('stts', 0, u32(1), u32(n), u32(delta)), full('stss', 0, u32(keys.length), keys.flatMap(u32)),
      full('stsc', 0, u32(1), u32(1), u32(n), u32(1)), full('stsz', 0, u32(0), u32(n), chunks.flatMap((k) => u32(k.d.length))), full('stco', 0, u32(1), u32(offset)));
    const minf = box('minf', full('vmhd', 1, zero(8)), box('dinf', full('dref', 0, u32(1), full('url ', 1))), stbl);
    const mdia = box('mdia', full('mdhd', 0, zero(8), u32(scale), u32(dur), u16(0x55c4), u16(0)), full('hdlr', 0, u32(0), str('vide'), zero(12), str('Video'), [0]), minf);
    const tkhd = full('tkhd', 3, zero(8), u32(1), u32(0), u32(dur), zero(8), zero(8), MATRIX, u32(w * 65536), u32(h * 65536));
    return box('moov', full('mvhd', 0, zero(8), u32(scale), u32(dur), u32(0x10000), u16(0x100), zero(10), MATRIX, zero(24), u32(2)), box('trak', tkhd, mdia));
  };
  const head = moov(0).length + ftyp.length + 8, size = chunks.reduce((a, k) => a + k.d.length, 0);
  const file = new Uint8Array(head + size);
  file.set([...ftyp, ...moov(head), ...u32(size + 8), ...str('mdat')]);
  let p = head; for (const k of chunks) { file.set(k.d, p); p += k.d.length; }
  return file;
}
