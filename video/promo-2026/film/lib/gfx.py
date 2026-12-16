"""OpenGL (moderngl, Mesa llvmpipe on Xvfb) renderer for the promo film.

Atoms are drawn as perspective-correct ray-cast sphere impostors (one instanced draw call, like the app),
with alpha-to-coverage MSAA on their silhouettes. Screenshots of the app are drawn as textured cards in 3D.
"""
import math
import numpy as np
import moderngl

W, H = 1920, 1080

SPHERE_VS = """
#version 330
uniform mat4 view;
uniform mat4 proj;
uniform float rscale;
in vec2 corner;
in vec3 center;
in float radius;
in vec4 color;
out vec3 v_quad;
out vec3 v_center;
out float v_radius;
out vec4 v_color;
void main() {
    vec4 c = view * vec4(center, 1.0);
    float r = radius * rscale;
    // expand the billboard enough to cover the projected sphere under perspective
    float d = length(c.xyz);
    float grow = 1.0 / sqrt(max(1e-4, 1.0 - (r * r) / (d * d)));
    vec3 q = c.xyz + vec3(corner * r * grow * 1.15, 0.0);
    v_quad = q; v_center = c.xyz; v_radius = r; v_color = color;
    gl_Position = proj * vec4(q, 1.0);
}
"""

SPHERE_FS = """
#version 330
uniform mat4 proj;
uniform vec3 key_dir;
uniform vec3 fill_dir;
uniform vec3 rim_color;
uniform vec3 fog_color;
uniform float fog_near;
uniform float fog_far;
uniform float spec_amt;
uniform float alpha_mul;
in vec3 v_quad;
in vec3 v_center;
in float v_radius;
in vec4 v_color;
out vec4 frag;
void main() {
    vec3 rd = normalize(v_quad);
    float b = dot(rd, v_center);
    float c = dot(v_center, v_center) - v_radius * v_radius;
    float h = b * b - c;
    // distance of the ray from the centre, in units of the radius: soft coverage at the silhouette
    float dist = sqrt(max(0.0, dot(v_center, v_center) - b * b)) / v_radius;
    float px = fwidth(dist);
    float cover = clamp((1.0 - dist) / max(px, 1e-4) + 0.5, 0.0, 1.0);
    if (cover <= 0.0) discard;
    float t = b - sqrt(max(h, 0.0));
    vec3 p = rd * t;
    vec3 n = normalize(p - v_center);
    vec3 v = -rd;
    vec3 L1 = normalize(key_dir);
    vec3 L2 = normalize(fill_dir);
    float ao = v_color.a;
    vec3 albedo = v_color.rgb;
    float hemi = 0.5 + 0.5 * n.y;
    vec3 amb = albedo * mix(vec3(0.10, 0.09, 0.08), vec3(0.30, 0.29, 0.27), hemi);
    float d1 = max(dot(n, L1), 0.0);
    float d2 = max(dot(n, L2), 0.0);
    vec3 col = amb * ao + albedo * (0.92 * d1 + 0.22 * d2) * mix(0.55, 1.0, ao);
    vec3 hv = normalize(L1 + v);
    float sp = pow(max(dot(n, hv), 0.0), 60.0) * spec_amt;
    float sp2 = pow(max(dot(n, hv), 0.0), 8.0) * spec_amt * 0.12;
    col += vec3(1.0, 0.97, 0.92) * (sp + sp2) * mix(0.4, 1.0, ao);
    float fr = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    col += rim_color * fr * 0.55 * ao;
    float z = -p.z;
    float fog = clamp((z - fog_near) / max(1e-3, fog_far - fog_near), 0.0, 1.0);
    col = mix(col, fog_color, fog * fog);
    vec4 cp = proj * vec4(p, 1.0);
    gl_FragDepth = 0.5 * (cp.z / cp.w) + 0.5;
    frag = vec4(col, cover * alpha_mul);
}
"""

CARD_VS = """
#version 330
uniform mat4 mvp;
in vec3 pos;
in vec2 uv;
out vec2 v_uv;
void main() { v_uv = uv; gl_Position = mvp * vec4(pos, 1.0); }
"""

CARD_FS = """
#version 330
uniform sampler2D tex;
uniform float opacity;
uniform float sheen;      // position of a light sweep across the card, -1..2
uniform float sheen_amt;
uniform vec3 tint;
uniform float tint_amt;
in vec2 v_uv;
out vec4 frag;
void main() {
    vec4 c = texture(tex, v_uv);
    float s = exp(-pow((v_uv.x + (1.0 - v_uv.y) * 0.35 - sheen) * 7.0, 2.0)) * sheen_amt;
    vec3 rgb = mix(c.rgb, tint, tint_amt) + vec3(s);
    frag = vec4(rgb * c.a * opacity, c.a * opacity);   // premultiplied
}
"""


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect; m[1, 1] = f
    m[2, 2] = (far + near) / (near - far); m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, np.float64); target = np.asarray(target, np.float64); up = np.asarray(up, np.float64)
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s; m[1, :3] = u; m[2, :3] = -f
    m[0, 3] = -s @ eye; m[1, 3] = -u @ eye; m[2, 3] = f @ eye
    return m


def orbit_eye(target, dist, yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    t = np.asarray(target, np.float64)
    return t + dist * np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])


class Gfx:
    def __init__(self, w=W, h=H, samples=4):
        self.w, self.h = w, h
        self.ctx = moderngl.create_standalone_context(require=330)
        ctx = self.ctx
        self.msfbo = ctx.framebuffer(
            color_attachments=[ctx.renderbuffer((w, h), 4, samples=samples, dtype='f2')],
            depth_attachment=ctx.depth_renderbuffer((w, h), samples=samples))
        self.fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4, dtype='f2')])
        self.sphere = ctx.program(vertex_shader=SPHERE_VS, fragment_shader=SPHERE_FS)
        self.card_prog = ctx.program(vertex_shader=CARD_VS, fragment_shader=CARD_FS)
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.corner_buf = ctx.buffer(corners)
        self.inst_buf = None
        self.inst_cap = 0
        self.card_vbo = ctx.buffer(reserve=6 * 5 * 4 * 64)
        self.textures = {}

    # ------------------------------------------------------------------ frame
    def begin(self, bg=(0.0, 0.0, 0.0, 0.0)):
        self.msfbo.use()
        self.ctx.clear(*bg, depth=1.0)

    def end(self):
        """Resolve MSAA and read back premultiplied RGBA float32 (H, W, 4), top row first."""
        self.ctx.copy_framebuffer(self.fbo, self.msfbo)
        raw = self.fbo.color_attachments[0].read()
        a = np.frombuffer(raw, dtype=np.float16).reshape(self.h, self.w, 4).astype(np.float32)
        return a[::-1]

    # ------------------------------------------------------------------ atoms
    def spheres(self, centers, radii, colors, view, proj, *, key=(-0.5, 0.8, 0.6), fill=(0.7, -0.1, 0.4),
                rim=(0.55, 0.45, 0.35), fog=(0.06, 0.05, 0.04), fog_near=1e4, fog_far=2e4, spec=0.55,
                alpha=1.0, rscale=1.0):
        n = len(centers)
        if n == 0:
            return
        data = np.empty((n, 8), np.float32)
        data[:, 0:3] = centers
        data[:, 3] = radii
        data[:, 4:8] = colors
        need = data.nbytes
        if self.inst_buf is None or need > self.inst_cap:
            self.inst_cap = max(need, 1 << 20)
            self.inst_buf = self.ctx.buffer(reserve=self.inst_cap, dynamic=True)
        self.inst_buf.write(data.tobytes())
        vao = self.ctx.vertex_array(self.sphere, [
            (self.corner_buf, '2f', 'corner'),
            (self.inst_buf, '3f 1f 4f/i', 'center', 'radius', 'color'),
        ])
        p = self.sphere
        p['view'].write(view.T.astype(np.float32).tobytes())
        p['proj'].write(proj.T.astype(np.float32).tobytes())
        # light directions are given in view space
        p['key_dir'].value = tuple(key); p['fill_dir'].value = tuple(fill)
        p['rim_color'].value = tuple(rim); p['fog_color'].value = tuple(fog)
        p['fog_near'].value = fog_near; p['fog_far'].value = fog_far
        p['spec_amt'].value = spec; p['alpha_mul'].value = alpha; p['rscale'].value = rscale
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable_direct(0x809E)  # GL_SAMPLE_ALPHA_TO_COVERAGE
        ctx.disable(moderngl.BLEND)
        vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        ctx.disable_direct(0x809E)
        vao.release()

    # ------------------------------------------------------------------ cards
    def texture(self, key, rgba):
        """rgba: uint8 (h, w, 4), top row first."""
        if key in self.textures:
            return self.textures[key]
        h, w = rgba.shape[:2]
        t = self.ctx.texture((w, h), 4, np.ascontiguousarray(rgba[::-1]).tobytes())
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = 16.0
        t.repeat_x = False; t.repeat_y = False
        self.textures[key] = t
        return t

    def card(self, tex, model, view, proj, *, opacity=1.0, sheen=-5.0, sheen_amt=0.0, tint=(0, 0, 0), tint_amt=0.0,
             depth=True):
        """Draw a unit quad (x, y in -0.5..0.5, z=0) transformed by model, textured with tex."""
        v = np.array([
            [-0.5, -0.5, 0, 0, 0], [0.5, -0.5, 0, 1, 0], [-0.5, 0.5, 0, 0, 1],
            [0.5, -0.5, 0, 1, 0], [0.5, 0.5, 0, 1, 1], [-0.5, 0.5, 0, 0, 1]], np.float32)
        self.card_vbo.write(v.tobytes())
        vao = self.ctx.vertex_array(self.card_prog, [(self.card_vbo, '3f 2f', 'pos', 'uv')])
        mvp = proj @ view @ model
        self.card_prog['mvp'].write(mvp.T.astype(np.float32).tobytes())
        self.card_prog['opacity'].value = opacity
        self.card_prog['sheen'].value = sheen
        self.card_prog['sheen_amt'].value = sheen_amt
        self.card_prog['tint'].value = tuple(tint)
        self.card_prog['tint_amt'].value = tint_amt
        tex.use(0)
        self.card_prog['tex'].value = 0
        ctx = self.ctx
        if depth:
            ctx.enable(moderngl.DEPTH_TEST)
        else:
            ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        vao.render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)
        vao.release()


def model_matrix(pos=(0, 0, 0), size=(1, 1), rot=(0, 0, 0)):
    """Scale (w, h), then rotate X, Y, Z (degrees), then translate."""
    rx, ry, rz = [math.radians(a) for a in rot]
    S = np.diag([size[0], size[1], 1, 1]).astype(np.float64)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]])
    Ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]])
    Rz = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    T = np.eye(4); T[:3, 3] = pos
    return (T @ Rz @ Ry @ Rx @ S).astype(np.float32)
