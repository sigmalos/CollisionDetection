"""OpenGL 离屏渲染（EGL + FBO，不依赖 X11 / 窗口系统）。

小球用 instanced impostor 绘制：每个球一个面向相机的四边形，片元着色器里解析
求 ray-sphere 交点并写入精确的 ``gl_FragDepth``，因此轮廓与遮挡都是球面精确解，
顶点量恒定（不随球数增加）。可选地把 3D Gaussian Splatting 的渲染结果（颜色 +
期望深度）作为背景纹理注入，并据此初始化深度缓冲，使小球与 3DGS 场景之间的
遮挡关系正确。

用法见 :class:`Renderer`，示例：
    r = Renderer(1280, 720)
    r.set_camera(eye, target)
    r.draw(pos, radius, color)
    frame = r.read()          # (H, W, 3) uint8
"""
from __future__ import division

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402
from OpenGL import EGL  # noqa: E402
from OpenGL.EGL import (EGL_NO_CONTEXT, EGL_NO_DISPLAY, EGL_NO_SURFACE,  # noqa: E402
                        EGL_OPENGL_API, EGL_OPENGL_BIT, EGL_PBUFFER_BIT,
                        EGL_CONTEXT_MAJOR_VERSION, EGL_CONTEXT_MINOR_VERSION,
                        EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_NONE, EGL_RENDERABLE_TYPE,
                        EGL_SURFACE_TYPE, EGLConfig, EGLDisplay, EGLint,
                        eglBindAPI, eglChooseConfig, eglCreateContext, eglGetDisplay,
                        eglInitialize, eglMakeCurrent, eglQueryString, EGL_VENDOR)
from OpenGL import GL  # noqa: E402

SPHERE_VS = """#version 430 core
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec3 i_center;
layout(location = 2) in float i_radius;
layout(location = 3) in vec3 i_color;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_campos;
out vec3 v_center;
out float v_radius;
out vec3 v_color;
void main() {
    vec4 c = u_view * vec4(i_center, 1.0);
    // 面向相机的四边形；1.2 倍余量覆盖透视下球面轮廓的投影外扩
    vec3 right = vec3(1.0, 0.0, 0.0);
    vec3 up = vec3(0.0, 1.0, 0.0);
    vec4 p = c + vec4((a_corner.x * right + a_corner.y * up) * i_radius * 1.2, 0.0);
    v_campos = p.xyz;
    v_center = c.xyz;
    v_radius = i_radius;
    v_color = i_color;
    gl_Position = u_proj * p;
}
"""

SPHERE_FS = """#version 430 core
in vec3 v_campos;
in vec3 v_center;
in float v_radius;
in vec3 v_color;
uniform mat4 u_proj;
uniform vec3 u_light;      // 相机空间光照方向（指向光源）
uniform vec3 u_fog_color;
uniform float u_fog_density;
out vec4 frag;
void main() {
    vec3 dir = normalize(v_campos);
    float b = dot(dir, v_center);
    float c2 = dot(v_center, v_center) - v_radius * v_radius;
    float disc = b * b - c2;
    if (disc < 0.0) discard;
    float t = b - sqrt(disc);          // 近交点
    if (t <= 0.0) discard;
    vec3 hit = t * dir;
    vec3 n = normalize(hit - v_center);
    vec4 clip = u_proj * vec4(hit, 1.0);
    gl_FragDepth = 0.5 * clip.z / clip.w + 0.5;

    vec3 L = normalize(u_light);
    vec3 V = normalize(-hit);
    float diff = max(dot(n, L), 0.0);
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    float spec = pow(max(dot(reflect(-L, n), V), 0.0), 48.0);
    vec3 col = v_color * (0.22 + 0.78 * diff) + vec3(0.28) * spec
             + v_color * 0.25 * rim;
    // 距离雾，增强大场景的纵深感
    float fog = 1.0 - exp(-u_fog_density * length(hit));
    col = mix(col, u_fog_color, clamp(fog, 0.0, 0.55));
    frag = vec4(col, 1.0);
}
"""

FLOOR_VS = """#version 430 core
layout(location = 0) in vec3 a_pos;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_world;
void main() {
    v_world = a_pos;
    gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}
"""

FLOOR_FS = """#version 430 core
in vec3 v_world;
uniform float u_grid;
uniform vec3 u_bg;
out vec4 frag;
void main() {
    // 抗锯齿网格线
    vec2 g = abs(fract(v_world.xz / u_grid - 0.5) - 0.5) / fwidth(v_world.xz / u_grid);
    float line = min(g.x, g.y);
    float grid = 1.0 - min(line, 1.0);
    vec3 base = u_bg * 0.55;
    vec3 col = mix(base, base + vec3(0.06), grid * 0.9);
    frag = vec4(col, 1.0);
}
"""

QUAD_VS = """#version 430 core
layout(location = 0) in vec2 a_corner;
out vec2 v_uv;
void main() {
    v_uv = a_corner * 0.5 + 0.5;
    gl_Position = vec4(a_corner, 0.0, 1.0);
}
"""

BG_FS = """#version 430 core
in vec2 v_uv;
uniform sampler2D u_color;
out vec4 frag;
void main() {
    frag = vec4(texture(u_color, vec2(v_uv.x, 1.0 - v_uv.y)).rgb, 1.0);
}
"""

DEPTH_FS = """#version 430 core
in vec2 v_uv;
uniform sampler2D u_depth;
uniform float u_near;
uniform float u_far;
out vec4 frag;
void main() {
    // 3DGS 的 depth 为沿相机轴的视深度；换算到 OpenGL 窗口深度
    float d = texture(u_depth, vec2(v_uv.x, 1.0 - v_uv.y)).r;
    if (d <= 0.0) { gl_FragDepth = 1.0; frag = vec4(0.0); return; }
    float ndc = ((u_far + u_near) / (u_near - u_far) * (-d)
                 + (2.0 * u_far * u_near) / (u_near - u_far)) / d;
    gl_FragDepth = clamp(0.5 * ndc + 0.5, 0.0, 1.0);
    frag = vec4(0.0);
}
"""


def perspective(fovy_deg, aspect, znear, zfar):
    f = 1.0 / np.tan(np.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def perspective_fx(fx, fy, w, h, znear, zfar):
    """由针孔相机内参构造投影矩阵（与 3DGS / cameras.json 对齐用）。"""
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 * fx / w
    m[1, 1] = 2.0 * fy / h
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    """OpenGL 视图矩阵（相机看向 -Z）。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-8:
        s = np.cross(f, np.array([1.0, 0.0, 0.0]))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -s.dot(eye)
    m[1, 3] = -u.dot(eye)
    m[2, 3] = f.dot(eye)
    return m


class Renderer(object):
    """EGL 离屏渲染器。所有 draw 调用都在同一上下文内提交，最后 read() 回读。"""

    def __init__(self, width=1280, height=720, background=(0.05, 0.06, 0.08),
                 verbose=True):
        self.width = int(width)
        self.height = int(height)
        self.background = background
        self._init_egl()
        self._init_fbo()
        self._init_gl_objects()
        self.eye = np.array([0.0, 10.0, 60.0])
        self.target = np.array([0.0, 0.0, 0.0])
        self.up = np.array([0.0, 1.0, 0.0])
        self.fov = 45.0
        self.znear, self.zfar = 0.05, 2000.0
        self.view = look_at(self.eye, self.target, self.up)
        self.proj = perspective(self.fov, self.width / float(self.height), self.znear,
                                self.zfar)
        self._bg_rgb = None
        self._bg_depth = None
        if verbose:
            print("[render] EGL %s | GL %s | %s | %dx%d"
                  % (self.egl_version(), GL.glGetString(GL.GL_VERSION).decode(),
                     GL.glGetString(GL.GL_RENDERER).decode(), self.width, self.height))

    # -- 初始化 ------------------------------------------------------------
    def _init_egl(self):
        self.dpy = eglGetDisplay(None)  # None == EGL_DEFAULT_DISPLAY
        assert self.dpy != EGL_NO_DISPLAY, "EGL 初始化失败：无可用显示设备"
        major, minor = EGLint(), EGLint()
        assert eglInitialize(self.dpy, major, minor), "eglInitialize 失败"
        self._maj, self._min = major.value, minor.value
        # EGL_RED/GREEN/BLUE/ALPHA_SIZE = 0x3024/0x3023/0x3022/0x3021
        attrs = (EGLint * 13)(EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                              EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                              0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, EGL_NONE)
        cfg, n = EGLConfig(), EGLint()
        assert eglChooseConfig(self.dpy, attrs, cfg, 1, n) and n.value > 0, \
            "eglChooseConfig 失败"
        eglBindAPI(EGL_OPENGL_API)
        ctx_attrs = (EGLint * 7)(EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION,
                                 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                 EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE)
        self.ctx = eglCreateContext(self.dpy, cfg, EGL_NO_CONTEXT, ctx_attrs)
        assert self.ctx is not None, "eglCreateContext 失败"
        assert eglMakeCurrent(self.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, self.ctx), \
            "eglMakeCurrent 失败"

    def egl_version(self):
        return "%d.%d (%s)" % (self._maj, self._min,
                               eglQueryString(self.dpy, EGL_VENDOR).decode())

    def _init_fbo(self):
        w, h = self.width, self.height
        self.fbo = GL.glGenFramebuffers(1)
        self.color_rb = GL.glGenRenderbuffers(1)
        self.depth_rb = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.color_rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, w, h)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth_rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0,
                                     GL.GL_RENDERBUFFER, self.color_rb)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                     GL.GL_RENDERBUFFER, self.depth_rb)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        assert status == GL.GL_FRAMEBUFFER_COMPLETE, "离屏 FBO 不完整: 0x%x" % status
        GL.glViewport(0, 0, w, h)

    def _compile(self, vs_src, fs_src, name=""):
        def build(src, kind):
            s = GL.glCreateShader(kind)
            GL.glShaderSource(s, src)
            GL.glCompileShader(s)
            if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
                raise RuntimeError("着色器编译失败(%s): %s"
                                   % (name, GL.glGetShaderInfoLog(s).decode()))
            return s
        vs, fs = build(vs_src, GL.GL_VERTEX_SHADER), build(fs_src, GL.GL_FRAGMENT_SHADER)
        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, vs)
        GL.glAttachShader(prog, fs)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            raise RuntimeError("着色器链接失败(%s): %s"
                               % (name, GL.glGetProgramInfoLog(prog).decode()))
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        return prog

    def _init_gl_objects(self):
        self.sphere_prog = self._compile(SPHERE_VS, SPHERE_FS, "sphere")
        self.floor_prog = self._compile(FLOOR_VS, FLOOR_FS, "floor")
        self.bg_prog = self._compile(QUAD_VS, BG_FS, "bg")
        self.depth_prog = self._compile(QUAD_VS, DEPTH_FS, "depth")

        # 四边形两三角（impostor 与全屏共用）
        self.quad_vbo = GL.glGenBuffers(1)
        quad = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]],
                        dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.quad_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)

        self.sphere_vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.sphere_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.quad_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        # 每实例数据：中心(3) 半径(1) 颜色(3)
        self.inst_vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.inst_vbo)
        stride = 7 * 4
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
        GL.glVertexAttribDivisor(1, 1)
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, GL.GL_FALSE, stride,
                                 GL.ctypes.c_void_p(12))
        GL.glVertexAttribDivisor(2, 1)
        GL.glEnableVertexAttribArray(3)
        GL.glVertexAttribPointer(3, 3, GL.GL_FLOAT, GL.GL_FALSE, stride,
                                 GL.ctypes.c_void_p(16))
        GL.glVertexAttribDivisor(3, 1)
        GL.glBindVertexArray(0)

        self.full_vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.full_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.quad_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        GL.glBindVertexArray(0)

        self.floor_vao = GL.glGenVertexArrays(1)
        self.floor_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.floor_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.floor_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        GL.glBindVertexArray(0)
        self._floor_built = None

        self.bg_tex = GL.glGenTextures(1)
        self.depth_tex = GL.glGenTextures(1)
        for t in (self.bg_tex, self.depth_tex):
            GL.glBindTexture(GL.GL_TEXTURE_2D, t)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)

    # -- 相机与背景 --------------------------------------------------------
    def set_camera(self, eye, target, up=(0.0, 1.0, 0.0), fov=45.0, znear=None, zfar=None):
        self.eye = np.asarray(eye, dtype=np.float64)
        self.target = np.asarray(target, dtype=np.float64)
        self.up = np.asarray(up, dtype=np.float64)
        self.fov = float(fov)
        if znear is not None:
            self.znear = float(znear)
        if zfar is not None:
            self.zfar = float(zfar)
        self.view = look_at(self.eye, self.target, self.up)
        self.proj = perspective(self.fov, self.width / float(self.height), self.znear,
                                self.zfar)

    def set_camera_intrinsics(self, view, fx, fy, znear=0.05, zfar=2000.0):
        """直接给定视图矩阵与针孔内参（对齐 3DGS 的 cameras.json）。"""
        self.view = np.asarray(view, dtype=np.float32)
        self.znear, self.zfar = float(znear), float(zfar)
        self.proj = perspective_fx(fx, fy, self.width, self.height, self.znear, self.zfar)

    def set_background(self, rgb, depth=None):
        """设置 3DGS 背景图（H,W,3 uint8）与可选期望深度（H,W float32）。"""
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.bg_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0, GL.GL_RGB,
                        GL.GL_UNSIGNED_BYTE, rgb)
        if depth is not None:
            depth = np.ascontiguousarray(depth, dtype=np.float32)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R32F, w, h, 0, GL.GL_RED,
                            GL.GL_FLOAT, depth)
        self._bg_rgb = rgb
        self._bg_depth = depth

    # -- 绘制 --------------------------------------------------------------
    @staticmethod
    def _set_mat4(prog, name, mat):
        # PyOpenGL 把 numpy 的 C 序数组当作行主序传入，需置 transpose=GL_TRUE
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, name), 1, GL.GL_TRUE, mat)

    def _clear(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glClearColor(self.background[0], self.background[1], self.background[2], 1.0)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    def _draw_background(self):
        if self._bg_rgb is None:
            return
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.bg_prog)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.bg_tex)
        GL.glBindVertexArray(self.full_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        if self._bg_depth is not None:
            # 用 3DGS 的期望深度初始化深度缓冲，使小球与场景相互遮挡
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
            GL.glUseProgram(self.depth_prog)
            GL.glUniform1f(GL.glGetUniformLocation(self.depth_prog, "u_near"), self.znear)
            GL.glUniform1f(GL.glGetUniformLocation(self.depth_prog, "u_far"), self.zfar)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
            GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def draw_floor(self, y=-1.0, size=600.0, grid=2.0):
        key = (y, size, grid)
        if self._floor_built != key:
            y, sz = float(y), float(size)
            verts = np.array([[-sz, y, -sz], [sz, y, -sz], [sz, y, sz],
                              [-sz, y, -sz], [sz, y, sz], [-sz, y, sz]],
                             dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.floor_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
            self._floor_built = key
        GL.glUseProgram(self.floor_prog)
        self._set_mat4(self.floor_prog, "u_view", self.view)
        self._set_mat4(self.floor_prog, "u_proj", self.proj)
        GL.glUniform1f(GL.glGetUniformLocation(self.floor_prog, "u_grid"), float(grid))
        GL.glUniform3f(GL.glGetUniformLocation(self.floor_prog, "u_bg"),
                       self.background[0], self.background[1], self.background[2])
        GL.glBindVertexArray(self.floor_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

    def draw_spheres(self, pos, radius, color=None, light=(0.4, 0.8, 0.5),
                     fog_density=0.0):
        """``pos`` (n,3)、``radius`` (n,)、``color`` (n,3) 均为 numpy float32。"""
        pos = np.ascontiguousarray(pos, dtype=np.float32)
        radius = np.ascontiguousarray(radius, dtype=np.float32).reshape(-1)
        n = pos.shape[0]
        if color is None:
            color = np.tile(np.array([0.65, 0.72, 0.85], dtype=np.float32), (n, 1))
        color = np.ascontiguousarray(color, dtype=np.float32)
        inst = np.concatenate([pos, radius.reshape(-1, 1), color], axis=1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.inst_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, inst.nbytes, inst, GL.GL_DYNAMIC_DRAW)

        prog = self.sphere_prog
        GL.glUseProgram(prog)
        self._set_mat4(prog, "u_view", self.view)
        self._set_mat4(prog, "u_proj", self.proj)
        GL.glUniform3f(GL.glGetUniformLocation(prog, "u_light"), *light)
        GL.glUniform3f(GL.glGetUniformLocation(prog, "u_fog_color"), *self.background)
        GL.glUniform1f(GL.glGetUniformLocation(prog, "u_fog_density"), float(fog_density))
        GL.glBindVertexArray(self.sphere_vao)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, 6, n)
        GL.glBindVertexArray(0)

    def render(self, pos, radius, color=None, floor_y=None, floor_size=600.0,
               grid=2.0, light=(0.4, 0.8, 0.5), fog_density=0.0):
        """一帧：清屏 -> 背景(可选) -> 地面(可选) -> 小球。"""
        self._clear()
        GL.glDisable(GL.GL_CULL_FACE)
        self._draw_background()
        if floor_y is not None:
            self.draw_floor(floor_y, floor_size, grid)
        self.draw_spheres(pos, radius, color, light, fog_density)
        GL.glFinish()
        return self.read()

    def read(self):
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        buf = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA,
                              GL.GL_UNSIGNED_BYTE)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 4)
        return img[::-1, :, :3].copy()


def write_video(path, frames, fps=30, quality=8):
    """用 imageio-ffmpeg 把帧序列写成 mp4（系统无 ffmpeg 亦可）。"""
    import imageio
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, quality=quality, macro_block_size=None)
    return path
