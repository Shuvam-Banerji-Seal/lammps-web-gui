// A progressive WebGL2 renderer for spheres and sticks. Every frame is the average of N passes; each pass takes one point
// of the pixel, of the lens, of the shutter time and of one light, with its own shadow map.
const VS_SPH = `#version 300 es
layout(location=0) in vec2 q; layout(location=1) in vec3 a; layout(location=2) in vec3 b; layout(location=3) in float r; layout(location=4) in float m;
uniform mat4 V, P; uniform vec3 off; uniform float mixT; uniform bool ortho; out vec3 vc, vp; flat out float vr; flat out int vm;
void main() { vec3 w = mix(a, b, mixT) + off; vec3 c = (V * vec4(w, 1.)).xyz; vr = r; vm = int(m + .5); vc = c; vec3 p;
  if (r <= 0.) { gl_Position = vec4(2., 2., 2., 1.); return; }
  if (ortho) p = c + vec3(q * r, 0.); else { float d = length(c); vec3 z = c / d; vec3 x = normalize(cross(vec3(0., 1., 0.), z)); vec3 y = cross(z, x); float s = r * d / sqrt(max(d * d - r * r, 1e-4)); p = c + (x * q.x + y * q.y) * s; }
  vp = p; gl_Position = P * vec4(p, 1.); }`;
const VS_CYL = `#version 300 es
layout(location=0) in vec3 q; layout(location=1) in vec3 a; layout(location=2) in vec3 b; layout(location=3) in float r; layout(location=4) in float m;
uniform mat4 V, P; uniform vec3 off; uniform float zlift; out vec3 vp, vn; flat out int vm;
void main() { vec3 A = a + off, B = b + off; vec3 d = normalize(B - A); vec3 x = normalize(abs(d.z) < .9 ? cross(d, vec3(0, 0, 1)) : cross(d, vec3(1, 0, 0))); vec3 y = cross(d, x);
  vec3 n = x * q.x + y * q.y; vec3 w = mix(A, B, q.z) + n * r; vp = (V * vec4(w, 1.)).xyz; vn = mat3(V) * n; vm = int(m + .5); gl_Position = P * vec4(vp, 1.); }`;
const SHADE = `
uniform vec3 Ldir, Lcol, bg; uniform mat4 SM; uniform mat4 Vi; uniform highp sampler2DShadow sh; uniform vec4 mats[16]; uniform vec4 mprop[16]; uniform float fog0, fog1, envK; uniform vec3 Rj; uniform float specK;
out vec4 o;
vec3 env(vec3 d) { // a studio: cool overhead softbox, warm strip low on one side, faint floor
  float top = smoothstep(.55, .95, d.z); float strip = smoothstep(.10, .0, abs(d.z - .12)) * smoothstep(.3, .9, dot(normalize(d.xy + 1e-5), normalize(vec2(-1., -.25)))); float back = smoothstep(.35, .0, abs(d.z - .35)) * smoothstep(.5, 1., d.y);
  return vec3(.55, .75, 1.) * (1.5 * top + 1.3 * back + .10) + vec3(1., .46, .14) * 2.6 * strip; }
void shade(vec3 p, vec3 n, int mi) {
  vec3 v = -normalize(p); vec3 l = Ldir; vec3 h = normalize(l + v); vec4 M = mats[mi], K = mprop[mi]; vec3 base = M.rgb; float rough = K.x, metal = K.y, coat = K.z;
  float nl = max(dot(n, l), 0.), nv = max(dot(n, v), .02), nh = max(dot(n, h), 0.), vh = max(dot(v, h), 0.);
  vec3 wp = (Vi * vec4(p, 1.)).xyz; vec3 wn = mat3(Vi) * n; vec4 s = SM * vec4(wp + wn * .06, 1.); vec3 sc = s.xyz * .5 + .5; float vis = texture(sh, vec3(sc.xy, sc.z - .0009));
  if (sc.x < 0. || sc.x > 1. || sc.y < 0. || sc.y > 1.) vis = 1.;
  float a = rough * rough, a2 = a * a; float D = a2 / (3.14159 * pow(nh * nh * (a2 - 1.) + 1., 2.)); float k = a * .5; float G = 1. / ((nl * (1. - k) + k) * (nv * (1. - k) + k)); vec3 F0 = mix(vec3(.04), base, metal); vec3 F = F0 + (1. - F0) * pow(1. - vh, 5.);
  vec3 spec = min(D * G * .25, 60.) * F; float ca = .012; float cD = ca / (3.14159 * pow(nh * nh * (ca - 1.) + 1., 2.)); spec += coat * min(cD * .25, 40.) * (.04 + .96 * pow(1. - vh, 5.));
  vec3 dif = base * (1. - metal) / 3.14159; vec3 c = (dif + spec * specK) * Lcol * nl * vis;
  vec3 r = reflect(-v, normalize(n + Rj * a)); vec3 wr = mat3(Vi) * r; vec3 Fe = F0 + (max(vec3(1. - rough), F0) - F0) * pow(1. - nv, 5.); float occ = mix(.25, 1., vis); c += env(wr) * Fe * envK * occ * (1. + coat * .6);
  c += base * M.a; float f = smoothstep(fog0, fog1, length(p)); o = vec4(mix(c, bg, f), 1.); }`;
const FS_SPH = `#version 300 es
precision highp float; precision highp int; in vec3 vc, vp; flat in float vr; flat in int vm; uniform mat4 P;
${SHADE}
void main() { vec3 d = normalize(vp); float b = dot(d, vc); float q = b * b - dot(vc, vc) + vr * vr; if (q < 0.) discard; vec3 p = d * (b - sqrt(q)); vec4 c = P * vec4(p, 1.); gl_FragDepth = c.z / c.w * .5 + .5; shade(p, normalize(p - vc), vm); }`;
const FS_CYL = `#version 300 es
precision highp float; precision highp int; in vec3 vp, vn; flat in int vm;
${SHADE}
void main() { shade(vp, normalize(vn), vm); }`;
const FS_DS = `#version 300 es
precision highp float; in vec3 vc, vp; flat in float vr; flat in int vm; uniform mat4 P; void main() { vec2 e = vp.xy - vc.xy; float q = vr * vr - dot(e, e); if (q < 0.) discard; vec4 c = P * vec4(vc.xy, vc.z + sqrt(q), 1.); gl_FragDepth = c.z / c.w * .5 + .5; }`;
const FS_DC = `#version 300 es
precision highp float; void main() {}`;
const VS_Q = `#version 300 es
layout(location=0) in vec2 q; out vec2 uv; void main() { uv = q * .5 + .5; gl_Position = vec4(q, 0., 1.); }`;
const FS_BRIGHT = `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D t; uniform float k; out vec4 o; void main() { vec3 c = texture(t, uv).rgb * k; float l = max(c.r, max(c.g, c.b)); o = vec4(c * smoothstep(.8, 2.2, l), 1.); }`;
const FS_BLUR = `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D t; uniform vec2 d; out vec4 o; void main() { vec3 s = vec3(0.); float w = 0.; for (int i = -12; i <= 12; i++) { float g = exp(-float(i * i) / 50.); s += texture(t, uv + d * float(i)).rgb * g; w += g; } o = vec4(s / w, 1.); }`;
const FS_OUT = `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D t, b1, b2, b3; uniform float k, bloom, expo; out vec4 o;
vec3 aces(vec3 x) { const mat3 A = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777), B = mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602); vec3 v = A * x; v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081); return clamp(B * v, 0., 1.); }
void main() { vec3 c = texture(t, uv).rgb * k + bloom * (texture(b1, uv).rgb * .5 + texture(b2, uv).rgb * .35 + texture(b3, uv).rgb * .3); vec2 e = uv - .5; c *= 1. - .85 * dot(e, e); c = aces(c * expo); c = mix(12.92 * c, 1.055 * pow(c, vec3(1. / 2.4)) - .055, step(.0031308, c)); o = vec4(c, 1.); }`;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], norm = (a) => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; };
const viewOf = (x, y, z, e) => new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
const invView = (x, y, z, e) => new Float32Array([x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, e[0], e[1], e[2], 1]);
const frac = (x) => x - Math.floor(x), halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
export const ease = (u) => { u = Math.min(1, Math.max(0, u)); return u * u * (3 - 2 * u); };

export class Renderer {
  constructor(canvas, W, H) {
    canvas.width = W; canvas.height = H; this.W = W; this.H = H; const g = this.g = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!g.getExtension('EXT_color_buffer_float') || !g.getExtension('EXT_float_blend')) throw new Error('no float targets'); g.getExtension('OES_texture_float_linear');
    const prog = (v, f) => { const p = g.createProgram(); for (const [t, s] of [[g.VERTEX_SHADER, v], [g.FRAGMENT_SHADER, f]]) { const x = g.createShader(t); g.shaderSource(x, s); g.compileShader(x); if (!g.getShaderParameter(x, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(x)); g.attachShader(p, x); } g.linkProgram(p); if (!g.getProgramParameter(p, g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(p)); const u = {}; return { p, u: (n) => u[n] ??= g.getUniformLocation(p, n) }; };
    this.ps = prog(VS_SPH, FS_SPH); this.pc = prog(VS_CYL, FS_CYL); this.ds = prog(VS_SPH, FS_DS); this.dc = prog(VS_CYL, FS_DC); this.pb = prog(VS_Q, FS_BRIGHT); this.pl = prog(VS_Q, FS_BLUR); this.po = prog(VS_Q, FS_OUT);
    const tex = (w, h, i, f, t, lin) => { const x = g.createTexture(); g.bindTexture(g.TEXTURE_2D, x); g.texImage2D(g.TEXTURE_2D, 0, i, w, h, 0, f, t, null); for (const k of [g.TEXTURE_MIN_FILTER, g.TEXTURE_MAG_FILTER]) g.texParameteri(g.TEXTURE_2D, k, lin ? g.LINEAR : g.NEAREST); for (const k of [g.TEXTURE_WRAP_S, g.TEXTURE_WRAP_T]) g.texParameteri(g.TEXTURE_2D, k, g.CLAMP_TO_EDGE); return x; };
    const fbo = (c, d) => { const f = g.createFramebuffer(); g.bindFramebuffer(g.FRAMEBUFFER, f); if (c) g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, c, 0); if (d) g.framebufferTexture2D(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.TEXTURE_2D, d, 0); return f; };
    this.one = tex(W, H, g.RGBA16F, g.RGBA, g.HALF_FLOAT, true); this.fone = fbo(this.one, tex(W, H, g.DEPTH_COMPONENT32F, g.DEPTH_COMPONENT, g.FLOAT)); this.acc = tex(W, H, g.RGBA32F, g.RGBA, g.FLOAT, true); this.facc = fbo(this.acc);
    this.S = 2048; this.sh = tex(this.S, this.S, g.DEPTH_COMPONENT32F, g.DEPTH_COMPONENT, g.FLOAT, true); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_COMPARE_MODE, g.COMPARE_REF_TO_TEXTURE); this.fsh = fbo(null, this.sh); g.drawBuffers([g.NONE]); g.readBuffer(g.NONE);
    this.bl = [4, 8, 16].map((k) => { const w = W / k | 0, h = H / k | 0; const a = tex(w, h, g.RGBA16F, g.RGBA, g.HALF_FLOAT, true), b = tex(w, h, g.RGBA16F, g.RGBA, g.HALF_FLOAT, true); return { w, h, a, b, fa: fbo(a), fb: fbo(b) }; });
    this.quad = g.createVertexArray(); g.bindVertexArray(this.quad); const b = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, b); g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), g.STATIC_DRAW); g.enableVertexAttribArray(0); g.vertexAttribPointer(0, 2, g.FLOAT, false, 0, 0); this.qb = b;
    const c = []; for (let i = 0; i <= 16; i++) { const t = i / 16 * 2 * Math.PI; c.push(Math.cos(t), Math.sin(t), 0, Math.cos(t), Math.sin(t), 1); } this.cb = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, this.cb); g.bufferData(g.ARRAY_BUFFER, new Float32Array(c), g.STATIC_DRAW); this.sets = [];
    this.copy = prog(VS_Q, `#version 300 es\nprecision highp float; in vec2 uv; uniform sampler2D t; out vec4 o; void main() { o = min(texture(t, uv), vec4(40.)); }`);
  }
  /** n instances of 8 floats: ax ay az bx by bz r material; spheres go from a to b during the shutter, sticks join a and b */
  set(kind) { const g = this.g, v = g.createVertexArray(), b = g.createBuffer(); g.bindVertexArray(v); g.bindBuffer(g.ARRAY_BUFFER, kind === 'sph' ? this.qb : this.cb); g.enableVertexAttribArray(0); g.vertexAttribPointer(0, kind === 'sph' ? 2 : 3, g.FLOAT, false, 0, 0); g.bindBuffer(g.ARRAY_BUFFER, b);
    [[1, 3, 0], [2, 3, 12], [3, 1, 24], [4, 1, 28]].forEach(([l, n, o]) => { g.enableVertexAttribArray(l); g.vertexAttribPointer(l, n, g.FLOAT, false, 32, o); g.vertexAttribDivisor(l, 1); }); const s = { kind, v, b, n: 0, offs: [[0, 0, 0]], put: (d) => { g.bindBuffer(g.ARRAY_BUFFER, b); g.bufferData(g.ARRAY_BUFFER, d, g.DYNAMIC_DRAW); s.n = d.length / 8; } }; this.sets.push(s); return s; }
  draw(sph, cyl, V, P, common, mixT, ortho) { const g = this.g; for (const [pr, kind] of [[sph, 'sph'], [cyl, 'cyl']]) { g.useProgram(pr.p); g.uniformMatrix4fv(pr.u('V'), false, V); g.uniformMatrix4fv(pr.u('P'), false, P); g.uniform1i(pr.u('ortho'), ortho ? 1 : 0); g.uniform1f(pr.u('mixT'), mixT); common?.(pr); for (const s of this.sets) if (s.kind === kind && s.n) { g.bindVertexArray(s.v); for (const o of s.offs) { g.uniform3fv(pr.u('off'), o); g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, kind === 'sph' ? 4 : 34, s.n); } } } }
  /** cam(t in 0..1 of the shutter) -> { eye, at, fov, focus, lens, roll }; lights: { dir|pos, size, col, share } */
  render({ cam, lights, mats, passes = 96, bg = [.0015, .0025, .006], fog = [90, 170], envK = .55, expo = 1, bloom = .5, radius = 62, center = [0, 0, 0], seed = 0 }) {
    const g = this.g, { W, H } = this; g.bindFramebuffer(g.FRAMEBUFFER, this.facc); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT);
    const tot = lights.reduce((a, l) => a + l.share, 0), plan = []; { const c = lights.map(() => 0); for (let i = 0; i < passes; i++) { let b = 0, bv = -1e9; lights.forEach((l, k) => { const v = l.share / tot * (i + 1) - c[k]; if (v > bv) { bv = v; b = k; } }); c[b]++; plan.push(b); } this.count = c; }
    const mc = new Float32Array(64), mp = new Float32Array(64); mats.forEach((m, i) => { mc.set([...m.col, m.emit ?? 0], 4 * i); mp.set([m.rough, m.metal ?? 0, m.coat ?? 0, 0], 4 * i); });
    const seen = lights.map(() => 0);
    for (let i = 0; i < passes; i++) {
      const tm = frac((i + .5) * .61803399 + seed), c = cam(tm), z = norm(sub(c.eye, c.at)); let x = norm(cross([0, 0, 1], z)), y = cross(z, x); if (c.roll) { const C = Math.cos(c.roll), S = Math.sin(c.roll), X = x; x = add([X[0] * C, X[1] * C, X[2] * C], y, S); y = add([y[0] * C, y[1] * C, y[2] * C], X, -S); }
      const lr = Math.sqrt(halton(i + 1, 5)) * (c.lens ?? 0), la = 2 * Math.PI * halton(i + 1, 7), du = lr * Math.cos(la), dv = lr * Math.sin(la), e = add(add(c.eye, x, du), y, dv), V = viewOf(x, y, z, e), Vi = invView(x, y, z, e);
      const n = .5, f = 700, t = n * Math.tan(c.fov / 2), r = t * W / H, sx = -du * n / c.focus + (halton(i + 1, 2) - .5) * 2 * r / W, sy = -dv * n / c.focus + (halton(i + 1, 3) - .5) * 2 * t / H; const P = new Float32Array([n / r, 0, 0, 0, 0, n / t, 0, 0, sx / r, sy / t, -(f + n) / (f - n), -1, 0, 0, -2 * f * n / (f - n), 0]);
      const k = plan[i], L = lights[k], j = seen[k]++, h1 = halton(j + 1 + 13 * k, 2), h2 = halton(j + 1 + 13 * k, 3); let ld, w;
      if (L.dome) { const cz = Math.sqrt(1 - h1 * .98), ph = 2 * Math.PI * h2, s = Math.sqrt(1 - cz * cz); ld = [s * Math.cos(ph), s * Math.sin(ph), cz * (L.dome > 0 ? 1 : -1)]; w = 1 / Math.max(cz, .15) * .5; }
      else { const p = [L.pos[0] + (h1 - .5) * L.size, L.pos[1] + (h2 - .5) * L.size, L.pos[2] + (frac(h1 * 7.3 + h2 * 3.1) - .5) * L.size * .5]; ld = norm(p); w = 1; }
      const lx = norm(cross(Math.abs(ld[2]) < .95 ? [0, 0, 1] : [1, 0, 0], ld)), ly = cross(ld, lx), le = add(center, ld, 220), LV = viewOf(lx, ly, ld, le), R = radius, LP = new Float32Array([1 / R, 0, 0, 0, 0, 1 / R, 0, 0, 0, 0, -2 / 400, 0, 0, 0, -1.1, 1]), SM = mul(LP, LV);
      g.enable(g.DEPTH_TEST); g.disable(g.BLEND); g.bindFramebuffer(g.FRAMEBUFFER, this.fsh); g.viewport(0, 0, this.S, this.S); g.clear(g.DEPTH_BUFFER_BIT); this.draw(this.ds, this.dc, LV, LP, null, tm, true);
      g.bindFramebuffer(g.FRAMEBUFFER, this.fone); g.viewport(0, 0, W, H); g.clearColor(...bg, 1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, this.sh);
      const lv = [dot(x, ld), dot(y, ld), dot(z, ld)], sc = w * passes / this.count[k]; const rj = [halton(i + 1, 11) - .5, halton(i + 1, 13) - .5, halton(i + 1, 17) - .5].map((q) => q * 1.6);
      this.draw(this.ps, this.pc, V, P, (p) => { g.uniform3fv(p.u('Ldir'), lv); g.uniform3fv(p.u('Lcol'), L.col.map((q) => q * sc)); g.uniform3fv(p.u('bg'), bg); g.uniformMatrix4fv(p.u('SM'), false, SM); g.uniformMatrix4fv(p.u('Vi'), false, Vi); g.uniform1i(p.u('sh'), 0); g.uniform4fv(p.u('mats'), mc); g.uniform4fv(p.u('mprop'), mp); g.uniform1f(p.u('fog0'), fog[0]); g.uniform1f(p.u('fog1'), fog[1]); g.uniform1f(p.u('envK'), envK); g.uniform3fv(p.u('Rj'), rj); g.uniform1f(p.u('specK'), L.spec ?? 1); }, tm, false);
      g.disable(g.DEPTH_TEST); g.enable(g.BLEND); g.blendFunc(g.ONE, g.ONE); g.bindFramebuffer(g.FRAMEBUFFER, this.facc); this.full(this.copy, { t: this.one });
    }
    g.disable(g.BLEND); const k = 1 / passes; let src = this.acc; for (const b of this.bl) { g.viewport(0, 0, b.w, b.h); g.bindFramebuffer(g.FRAMEBUFFER, b.fa); this.full(this.pb, { t: this.acc }, (p) => g.uniform1f(p.u('k'), k)); for (let q = 0; q < 2; q++) { g.bindFramebuffer(g.FRAMEBUFFER, b.fb); this.full(this.pl, { t: b.a }, (p) => g.uniform2f(p.u('d'), 1 / b.w, 0)); g.bindFramebuffer(g.FRAMEBUFFER, b.fa); this.full(this.pl, { t: b.b }, (p) => g.uniform2f(p.u('d'), 0, 1 / b.h)); } }
    g.viewport(0, 0, W, H); g.bindFramebuffer(g.FRAMEBUFFER, null); this.full(this.po, { t: this.acc, b1: this.bl[0].a, b2: this.bl[1].a, b3: this.bl[2].a }, (p) => { g.uniform1f(p.u('k'), k); g.uniform1f(p.u('bloom'), bloom); g.uniform1f(p.u('expo'), expo); });
  }
  full(p, tex, f) { const g = this.g; g.useProgram(p.p); Object.entries(tex).forEach(([n, t], i) => { g.activeTexture(g.TEXTURE0 + i); g.bindTexture(g.TEXTURE_2D, t); g.uniform1i(p.u(n), i); }); f?.(p); g.bindVertexArray(this.quad); g.drawArrays(g.TRIANGLE_STRIP, 0, 4); }
}
