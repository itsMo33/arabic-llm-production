// Draws one frame of the video (or the poster) on a 1080x1350 canvas. All figures come from results/.
const W = 1080, H = 1350, M = 88, R = W - M;
const PAPER = '#F6B99D', INK = '#0F332D', RED = '#B80F3A', WHITE = '#FFF6F0';

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const out = (x) => 1 - Math.pow(1 - clamp(x), 4);
const inOut = (x) => { x = clamp(x); return x < 0.5 ? 4 * x ** 3 : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const at = (t, start, len = 0.6) => clamp((t - start) / len);

const ARTICLE = [
  'أعلنت وزارة التعليم اليوم عن إطلاق برنامج جديد لتدريب المعلمين على استخدام',
  'التقنيات الحديثة في الفصول الدراسية. وقالت الوزارة إن البرنامج سيبدأ في سبتمبر',
  'المقبل ويشمل خمسة آلاف معلم في المرحلة الأولى. وأضافت أن الهدف هو تحسين',
  'جودة التعليم وتقليل الفجوة بين المدارس في المدن والمناطق الريفية.',
];

let c, D;
const font = (size, weight = 700) => {
  const family = weight >= 700 ? 'Dubai' : weight >= 500 ? 'Dubai Medium' : 'Dubai';
  c.font = `${weight >= 700 ? 700 : 400} ${size}px "${family}"`;
};
function text(s, x, y, size, color, { weight = 700, align = 'right', alpha = 1 } = {}) {
  font(size, weight);
  c.save();
  c.globalAlpha *= alpha; c.fillStyle = color; c.textAlign = align; c.direction = 'rtl';
  c.fillText(s, x, y);
  c.restore();
}
// Text revealed right to left, the way it is read. It never splits joined letters.
function reveal(s, x, y, size, color, p, opts = {}) {
  if (p <= 0) return;
  font(size, opts.weight ?? 700);
  const w = c.measureText(s).width + 40;
  c.save();
  c.beginPath(); c.rect(x + 20 - w * inOut(p), y - size * 1.3, w * inOut(p), size * 2);
  c.clip();
  text(s, x, y, size, color, opts);
  c.restore();
}
// A word stretched by a kashida of any length. Returns the x of its left end.
function kashida(first, last, x, y, size, length, color) {
  font(size, 700);
  c.save();
  c.fillStyle = color; c.textAlign = 'right'; c.direction = 'rtl';
  const T = '\u0640';
  // Measured at 10x size, because browsers round glyph bounds to whole pixels.
  font(size * 10); const m = c.measureText(T); font(size);
  const top = m.actualBoundingBoxAscent / 10, bottom = m.actualBoundingBoxDescent / 10;
  const w1 = c.measureText(first + T).width;
  c.fillText(first + T, x, y);
  c.fillRect(x - w1 - length - 10, y - top, length + 20, top + bottom);
  c.fillText(T + last, x - w1 - length + 1, y);
  const end = x - w1 - length - c.measureText(T + last).width;
  c.restore();
  return end;
}
function bg(color) { c.fillStyle = color; c.fillRect(0, 0, W, H); }
const time = (s) => `${Math.floor(s)}`;

function sOpen(t) {
  bg(PAPER);
  const squeeze = inOut(at(t, 1.0, 1.1));
  const mid = 610;
  if (squeeze < 1) {
    for (let i = 0; i < 25; i++) {
      const y = 100 + i * 50, yy = y + (mid - y) * squeeze;
      c.save();
      c.translate(0, yy); c.scale(1, Math.max(0.03, 1 - squeeze)); c.globalAlpha = 0.9;
      font(30, 400); c.fillStyle = INK; c.textAlign = 'right'; c.direction = 'rtl';
      const line = ARTICLE[i % 4], w = c.measureText(line).width;
      c.scale(i % 4 === 3 ? 1 : (W - 2 * M) / w, 1);
      c.fillText(line, i % 4 === 3 ? R : R / ((W - 2 * M) / w), 0);
      c.restore();
    }
  }
  const k = at(t, 1.85, 0.7);
  if (k > 0) {
    const len = 560 * (1 - 0.0 * k);
    c.save(); c.globalAlpha = out(k * 2);
    kashida('خبـ'.slice(0, 2), 'ر', R, mid + 20, 170, len, RED);
    c.restore();
  }
  reveal('درّبت نموذجًا يلخّص الخبر', R, 850, 80, INK, at(t, 2.4, 0.7));
  reveal('العربي في جملة واحدة', R, 960, 80, INK, at(t, 2.8, 0.7));
}

function sMachine(t) {
  bg(PAPER);
  reveal('على جهازي في البيت', R, 270, 100, INK, at(t, 0.1, 0.7));
  const rows = [
    ['كرت شاشة ألعاب واحد', 'RTX 3070 بذاكرة 8 جيجابايت'],
    ['12,000 خبر للتدريب', 'أخبار بي بي سي عربي من مجموعة XL-Sum'],
    ['500 خبر للاختبار', 'لم يرها النموذج أثناء التدريب'],
  ];
  rows.forEach(([a, b], i) => {
    const y = 520 + i * 250, s = 0.8 + i * 0.55;
    reveal(a, R, y, 72, i === 0 ? RED : INK, at(t, s, 0.6));
    reveal(b, R, y + 76, 46, INK, at(t, s + 0.2, 0.6), { weight: 500 });
  });
}

function sCrash(t) {
  bg(INK);
  reveal('قبل ما يبدأ التدريب', R, 270, 64, PAPER, at(t, 0.1, 0.6), { weight: 500 });
  reveal('امتلأ القرص وتوقف كل شيء', R, 375, 82, WHITE, at(t, 0.5, 0.7));
  // The disk fills completely, then most of it comes back.
  const x = M, w = W - 2 * M, y = 530, h = 250;
  const fill = t < 3 ? 0.55 + 0.45 * inOut(at(t, 0.7, 1.5)) : 1 - 0.3 * inOut(at(t, 3.0, 0.9));
  c.fillStyle = '#1D4A42'; c.fillRect(x, y, w, h);
  c.fillStyle = fill > 0.995 ? RED : PAPER; c.fillRect(x + w * (1 - fill), y, w * fill, h);
  if (fill > 0.995) text('المساحة الفارغة: 0', W / 2, y + 152, 76, WHITE, { align: 'center' });
  reveal('السبب: الذاكرة طلبت 11 جيجابايت', R, 910, 56, PAPER, at(t, 2.3, 0.6), { weight: 500 });
  reveal('من كرت فيه 8 فقط', R, 985, 56, PAPER, at(t, 2.6, 0.6), { weight: 500 });
  reveal('ما ضاعت أي نتيجة، وكمّلت', R, 1130, 72, WHITE, at(t, 3.4, 0.7));
}

function lossCurve(p, x0, y0, w, h, color) {
  const max = 2.75, min = 1.15, n = D.loss.length, last = p * (n - 1);
  c.save();
  c.strokeStyle = color; c.lineWidth = 6; c.lineJoin = 'round'; c.lineCap = 'round';
  c.beginPath();
  for (let i = 0; i <= Math.ceil(last); i++) {
    const k = Math.min(i, last), a = D.loss[Math.floor(k)], b = D.loss[Math.min(n - 1, Math.ceil(k))];
    const v = a + (b - a) * (k - Math.floor(k));
    const px = x0 - (k / (n - 1)) * w, py = y0 + (1 - (v - min) / (max - min)) * h;
    i ? c.lineTo(px, py) : c.moveTo(px, py);
  }
  c.stroke();
  c.restore();
}
function sTrain(t) {
  bg(PAPER);
  const p = inOut(at(t, 0.5, 3.6));
  kashida('تدري', 'ب', R, 330, 170, 20 + 350 * p, RED);
  text(time(53 * p), R, 640, 250, INK);
  font(250); const nw = c.measureText(time(53 * p)).width;
  text('دقيقة', R - nw - 30, 640, 90, INK);
  lossCurve(p, R, 800, W - 2 * M, 270, INK);
  text(D.loss[0].toFixed(2), R - 40, 830, 50, INK);
  if (p === 1) text(D.loss.at(-1).toFixed(2), M, 1000, 50, INK, { align: 'left' });
  reveal('متوسط خطأ النموذج أثناء التدريب', R, 1190, 50, INK, at(t, 1.0, 0.7), { weight: 500 });
}

function sResults(t) {
  bg(PAPER);
  reveal('النتيجة', R, 240, 100, INK, at(t, 0.1, 0.5));
  reveal('تشابه الملخص مع ملخص المحرر (ROUGE-L)', R, 320, 42, INK, at(t, 0.35, 0.6), { weight: 500 });
  const unit = 24.5, a = inOut(at(t, 0.8, 0.9)), b = inOut(at(t, 1.7, 1.2));
  stretched('قب', 'ل', 13.76, unit, a, 560, INK);
  stretched('بع', 'د', 23.04, unit, b, 850, RED);
  reveal('أعلى بنسبة 67%', R, 1040, 84, INK, at(t, 2.9, 0.6));
  reveal('والنموذج الأكبر 7B: من 15.0 إلى 25.9', R, 1150, 50, INK, at(t, 3.5, 0.6), { weight: 500 });
  reveal('بعد 3 ساعات و45 دقيقة تدريب', R, 1220, 50, INK, at(t, 3.8, 0.6), { weight: 500 });
}
// The whole word, letters included, is exactly value * unit wide, so lengths compare fairly.
function stretched(first, last, value, unit, p, y, color, size = 170) {
  if (p <= 0) return;
  font(size);
  const bare = c.measureText(first + '\u0640').width + c.measureText('\u0640' + last).width;
  const target = value * unit;
  c.save(); c.globalAlpha *= clamp(p * 6);
  const end = kashida(first, last, R, y, size, Math.max(0, (target - bare) * p), color);
  text((value * p).toFixed(1), Math.max(end - 28, M + 150), y, 88, color, { align: 'right' });
  c.restore();
}

function sSpeed(t) {
  bg(PAPER);
  reveal('20 طلبًا في نفس الوقت', R, 260, 92, INK, at(t, 0.1, 0.6));
  for (let i = 0; i < 20; i++) {
    const col = i % 4, row = Math.floor(i / 4), w = 196, gap = 40;
    const p = inOut(at(t, 0.7 + i * 0.09, 0.45));
    const x = R - col * (w + gap), y = 380 + row * 78;
    c.fillStyle = INK; c.globalAlpha = 0.16; c.fillRect(x - w, y, w, 26); c.globalAlpha = 1;
    c.fillStyle = RED; c.fillRect(x - w * p, y, w * p, 26);
  }
  reveal('6 ملخصات كل ثانية', R, 925, 92, RED, at(t, 2.0, 0.6));
  reveal('اختبار الضغط كله: 1,105 طلبات بدون خطأ', R, 1035, 56, INK, at(t, 2.4, 0.6), { weight: 500 });
  reveal('وطلب واحد لحاله يأخذ نصف ثانية تقريبًا', R, 1115, 56, INK, at(t, 2.7, 0.6), { weight: 500 });
}

function sHonest(t) {
  bg(INK);
  reveal('لكنه أحيانًا يضيف من عنده', R, 270, 86, WHITE, at(t, 0.1, 0.7));
  reveal('كتب النموذج:', R, 440, 46, PAPER, at(t, 0.7, 0.5), { weight: 500 });
  const p = at(t, 0.9, 0.8), size = 64;
  // Real output of the fine-tuned 3B model for the article shown in the first scene.
  const before = '«أعلنت وزارة التعليم ', extra = 'في مصر', after = ' عن';
  font(size); 
  const w1 = c.measureText(before).width, w2 = c.measureText(extra).width;
  const m = inOut(at(t, 2.1, 0.5));
  c.fillStyle = RED; c.fillRect(R - w1 - (w2 + 14) * m + 7, 548 - 62, (w2 + 14) * m, 90);
  reveal(before + extra + after, R, 548, size, WHITE, p);
  reveal('إطلاق برنامج جديد لتدريب', R, 645, size, WHITE, at(t, 1.2, 0.7));
  reveal('المعلمين...»', R, 742, size, WHITE, at(t, 1.5, 0.6));
  reveal('والخبر التجريبي ما ذكر مصر', R, 910, 72, PAPER, at(t, 2.7, 0.6));
  reveal('الأرقام وحدها ما تكفي،', R, 1090, 60, WHITE, at(t, 3.5, 0.6), { weight: 500 });
  reveal('لازم تقرأ مخرجات نموذجك', R, 1170, 60, WHITE, at(t, 3.8, 0.6), { weight: 500 });
}

function sEnd(t) {
  bg(PAPER);
  c.save(); c.globalAlpha = out(at(t, 0, 0.4));
  kashida('خب', 'ر', R, 460, 170, 40 + 520 * inOut(at(t, 0.1, 1.0)), RED);
  c.restore();
  reveal('في جملة واحدة', R, 640, 110, INK, at(t, 0.8, 0.7));
  reveal('تدريب وتشغيل كامل على جهاز شخصي', R, 780, 54, INK, at(t, 1.3, 0.7), { weight: 500 });
  reveal('Qwen2.5، QLoRA، vLLM، FastAPI، Grafana', R, 1150, 44, INK, at(t, 1.8, 0.7), { weight: 500 });
  reveal('كل الأرقام من تجارب فعلية', R, 1222, 44, INK, at(t, 2.0, 0.7), { weight: 500 });
}

const SCENES = [[0, sOpen], [4.6, sMachine], [9.2, sCrash], [15.0, sTrain], [20.6, sResults], [27.4, sSpeed], [32.6, sHonest], [39.2, sEnd]];
export const TOTAL = 43.6;
const WIPE = 0.45;

export function frame(ctx, t, data) {
  c = ctx; D = data;
  c.setTransform(1, 0, 0, 1, 0, 0); c.globalAlpha = 1;
  let i = SCENES.length - 1;
  while (t < SCENES[i][0]) i--;
  const since = t - SCENES[i][0];
  if (i > 0 && since < WIPE) {
    // The next scene opens out of a thin line, like a stroke growing into a page.
    SCENES[i - 1][1](t - SCENES[i - 1][0]);
    const h = H * inOut(since / WIPE);
    c.save(); c.beginPath(); c.rect(0, 610 - (610 * h) / H, W, h); c.clip();
    SCENES[i][1](since); c.restore();
  } else SCENES[i][1](since);
}

export function poster(ctx, data) {
  c = ctx; D = data; c.setTransform(1, 0, 0, 1, 0, 0); c.globalAlpha = 1;
  bg(PAPER);
  text('درّبت نموذجًا يلخّص الأخبار', R, 190, 80, INK);
  text('العربية على جهازي في البيت', R, 292, 80, INK);
  stretched('قب', 'ل', 13.76, 24.5, 1, 580, INK);
  stretched('بع', 'د', 23.04, 24.5, 1, 850, RED);
  text('تشابه الملخص مع ملخص المحرر على 500 خبر (ROUGE-L)', R, 1000, 40, INK, { weight: 500 });
  [['53 دقيقة', 'مدة التدريب'], ['8 جيجابايت', 'ذاكرة الكرت'], ['6 ملخصات', 'كل ثانية']].forEach(([a, b], i) => {
    const x = R - i * 310;
    text(a, x, 1165, 62, INK); text(b, x, 1228, 42, INK, { weight: 500 });
  });
}
