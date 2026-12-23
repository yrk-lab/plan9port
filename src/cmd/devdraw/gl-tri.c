#include <u.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "gl-tri.h"

/*
 * Triangles ('T') through OpenGL, M4 step 2: images stay on the GPU.
 *
 * An image drawn by 'T' (dst), its depth buffer, and the images it
 * samples (src) get a texture of their own, which outlives the call:
 * a Gimg, hung on the image's Memdata (hw). Each keeps two dirty
 * rectangles: pixels the CPU changed since the texture was last
 * loaded (cpudirty), and pixels the GPU changed since they were last
 * read back (gpudirty). memdraw calls memsync (libmemdraw) before it
 * touches pixels; glsync then reads back what the GPU changed, and
 * marks what the CPU is about to change. Before the GPU uses a
 * texture, what the CPU changed is loaded. Fills of a whole image
 * (draw with a plain colour, hwdraw) and depth clears (hwbufcopy) are
 * done on the GPU, so a frame drawn offscreen crosses to the CPU once,
 * when it is copied to the window. An image the window system shows
 * is drawn where it shows it, if the platform can share that buffer
 * with GL (glwinbuf, glbindwin: an X pixmap through DRI3): the CPU's
 * writes reach it through the window system, which is waited for
 * (glwinsync) before GL uses it, and GL's are finished before the
 * window system reads it or writes it again (glwinfinish), so it is
 * read back only when memdraw needs its pixels. Otherwise it is read
 * back after each 'T' (tridone), as in step 1.
 *
 * The mapping is the hosted one of the spec (§7.1, Q39): the vertex
 * shader passes through clip-space positions (x·w, y·w, z·w, w), w =
 * max q/q, so the GPU does the perspective of u and v; c is
 * noperspective, z is the GPU's window z (glClipControl ZERO_TO_ONE),
 * x and y in pixels map to a power-of-2 viewport so that they are exact
 * in float. Triangles reaching past the viewport are clipped here to
 * the area plus a pixel (§7.3). The fragment shader samples with
 * texelFetch, following draw's rules for clipr and replication
 * (§5.3), multiplies by c as CALC11 does, and discards zero fragments
 * under SoverD (§4). Depth tests and Drawops are the GPU's fixed
 * function (Q40); the Drawops are Porter–Duff blend factors, which
 * saturate (Q30).
 *
 * Depth: Z16 in DEPTH_COMPONENT16, Z24X8 in DEPTH24_STENCIL8, the
 * same bits as memdraw's (x as stencil), ZAUTO in DEPTH_COMPONENT32F
 * (§2.2, Q38), with the floats last exchanged with the CPU kept, so
 * that a read back changes only the depths the GPU changed. The
 * start-up test (glinit) measures the tier of each (§5.5, Q41) and
 * checks coverage on shared edges.
 *
 * GLES 2 with extensions (es: the Raspberry Pi 3's VC4), where there
 * is no GL 3.1: the sampler path alone (else memdraw), in a GLSL ES
 * shader; depth by window z (no glClipControl) in Z16 and Z24X8, and
 * ZAUTO as Z24X8 (the same word: 24 bits of depth, the low 8 kept as
 * stencil, so depths the GPU leaves come back exact); clears by glClear; copies as two triangles (escopy). VC4 breaks ties on
 * edges bottom-right, not top-left: "exactly one", which §5.5 allows
 * (the start-up test reports it); its depth is bronze (§7.1). It puts
 * a vertex a 1/16 pixel step off when 1/w is inexact, which emit makes
 * up for. Used where it pays: see glinit.
 *
 * Refused, so memdraw draws: dst not one of the 32-bit formats with
 * 8-bit channels, src sharing dst's pixels, an image larger than the
 * GPU's textures, a depth buffer not aligned with dst's texture, or GL
 * not working. A src in another format is converted by memdraw and
 * loaded for the call.
 */

extern int memtriexact;	/* libmemdraw/tri.c */

Gltest gltest;

enum
{
	Vmax	= 16384,	/* largest viewport used: x, y exact in float */
	Nz	= 3,	/* depth formats: Z16, Z24X8, ZAUTO */
	Kgrey	= Nz,	/* Gimg kind: 8-bit values of a mask or a video plane (GREY1 to GREY8), never drawn on */
	GLluminance	= 0x1909,	/* GL_LUMINANCE: GLES 2's one-channel texture, not in core GL */
};

typedef struct Gv Gv;
struct Gv
{
	float	pos[4];	/* clip space, w = max q/q */
	float	c[4];	/* 0..255 */
	float	uv[2];	/* texels, from base */
	int	base[2];	/* whole texels of the triangle's first vertex */
	float	fbase[2];	/* the same, for GLES 2, which has no integer attributes */
};

typedef struct Gimg Gimg;
struct Gimg
{
	Memdata	*md;
	Rectangle	r;	/* the texture's pixels, as the first image that used it */
	u32int	chan;
	int	width;	/* of the image, words */
	uchar	*addr;	/* byteaddr of r.min */
	int	kind;	/* -1 colour, the depth format 0 to Nz-1, or Kgrey */
	GLuint	tex, fbo;	/* fbo: tex alone, to clear and read back */
	Rectangle	cpudirty, gpudirty;
	Rectangle	cpuvalid;	/* within gpudirty, read back all the same (glsync) */
	float	*shadow;	/* ZAUTO: the depths the CPU and GPU agree on */
	void	*win;	/* tex is the window system's buffer (glbindwin) */
	uintptr	winbuf;
	int	winsync;	/* the window system may have writes to it pending */
	Gimg	*next;
};

typedef struct Pair Pair;
struct Pair
{
	Gimg	*c, *z;
	GLuint	fbo;
};

enum
{
	Npair	= 16,
};

static int	inited, on;
static GLuint	vao, vbo;
static GLuint	stex;
static int	sw, sh;	/* allocated size of stex */
static int	maxtex, vmax;
static Gimg	*gimgs;
static int	ctxdepth;
static int	glpending;	/* GL drew in a window system's buffer, not yet finished */
static int	nowin;	/* $devdrawgl has nowin: read back for the window (for comparing) */
static int	es;	/* GLES 2 (glctxes): the sampler path alone, ZAUTO as Z24X8 */
static int	escopying;	/* escopy is drawing: src within its rectangle and clipr */
static int	vc4;	/* VC4: emit puts vertices half a step out; depth bronze */
static void	(*cleartex)(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void*);

static void	pflush(void);
static int	pending(void);
static int	pendingon(Gimg*);

/*
 * The context current, nested: memsync may come while it is. Taking
 * it draws what lines and polys wait (pflush), so that all else the
 * GPU does comes after them.
 */
static void
acq(void)
{
	if(ctxdepth++ == 0){
		glctxacquire();
		if(pending())
			pflush();
	}
}

static void
rel(void)
{
	if(--ctxdepth == 0)
		glctxrelease();
}
static Pair	pairs[Npair];
static int	npair;
typedef struct Prog Prog;
struct Prog
{
	GLuint	p;
	GLint	sp, clip, sr, tr, zdisc, tex, tsize, noalpha;
};
static Prog	progs[2][2];	/* [replicated src][bilinear], sampling by hand */
static Prog	progsampler;	/* sampling by the GPU's sampler */
static int	nosampler;	/* the start-up test's reference */
static int	samplersmooth = 1;	/* bilinear through the sampler: its tier is not iron */
static Gv	*gv;
static int	ngv;
static float	*zf;
static int	nzf;

static char vs[] =
	"in vec4 pos;\n"
	"in vec4 col;\n"
	"in vec2 uv;\n"
	"in ivec2 base;\n"
	"noperspective out vec4 vc;\n"
	"smooth out vec2 vuv;\n"
	"flat out ivec2 vbase;\n"
	"void main(){ gl_Position = pos; vc = col; vuv = uv; vbase = base; }\n";

/*
 * Compiled four times, for REPL (src replicated) and SMOOTH (bilinear),
 * so that each program does only what it needs: a GPU such as V3D
 * runs fewer fragments at once when a shader needs many registers.
 */
static char fs[] =
	"noperspective in vec4 vc;\n"
	"smooth in vec2 vuv;\n"
	"flat in ivec2 vbase;\n"
	"uniform sampler2D tex;\n"
	"uniform ivec2 sp;\n"
	"uniform ivec4 clip;\n"	/* src->clipr */
	"uniform ivec4 sr;\n"	/* src->r */
	"uniform ivec4 tr;\n"	/* the texels in tex */
	"uniform int zdiscard;\n"
	"uniform vec2 tsize;\n"	/* the sampler path's texture, texels */
	"out vec4 o;\n"
	/* a mod n, n > 0; in float where exact: V3D divides integers in software */
	"int wrap(int a, int n){\n"
	"	if(abs(a) >= 4194304) return a >= 0 ? a % n : n-1 - (-a-1) % n;\n"
	"	int r = a - n*int(floor(float(a)/float(n)));\n"
	"	if(r < 0) r += n; else if(r >= n) r -= n;\n"
	"	return r;\n"
	"}\n"
	"ivec2 wrap2(ivec2 p){\n"
	"#if REPL\n"
	"	return sr.xy + ivec2(wrap(p.x - sr.x, sr.z - sr.x), wrap(p.y - sr.y, sr.w - sr.y));\n"
	"#else\n"
	"	return p;\n"
	"#endif\n"
	"}\n"
	/* p after clipr and replication */
	"vec4 fetch(ivec2 p){\n"
	"	if(p.x < tr.x || p.y < tr.y || p.x >= tr.z || p.y >= tr.w) return vec4(0.0);\n"
	"	return round(texelFetch(tex, p - tr.xy, 0) * 255.0);\n"
	"}\n"
	"void main(){\n"
	"	vec4 s;\n"
	"#if SAMPLER\n"
	"	s = round(texture(tex, (vec2(vbase) + vuv) / tsize) * 255.0);\n"
	"#elif SMOOTH\n"
	"	vec2 a = vuv - 0.5, f = floor(a), g = a - f;\n"
	"	ivec2 p = vbase + ivec2(f) + sp, q = p + 1;\n"
	"	ivec2 wp = wrap2(p), wq = wp + 1;\n"
	"#if REPL\n"
	"	if(wq.x >= sr.z) wq.x = sr.x;\n"
	"	if(wq.y >= sr.w) wq.y = sr.y;\n"
	"#endif\n"
	"	bool x0 = p.x >= clip.x && p.x < clip.z, x1 = q.x >= clip.x && q.x < clip.z;\n"
	"	bool y0 = p.y >= clip.y && p.y < clip.w, y1 = q.y >= clip.y && q.y < clip.w;\n"
	"	vec4 s0 = x0 && y0 ? fetch(wp) : vec4(0.0);\n"
	"	vec4 s1 = x1 && y0 ? fetch(ivec2(wq.x, wp.y)) : vec4(0.0);\n"
	"	vec4 s2 = x0 && y1 ? fetch(ivec2(wp.x, wq.y)) : vec4(0.0);\n"
	"	vec4 s3 = x1 && y1 ? fetch(wq) : vec4(0.0);\n"
	"	s = floor(mix(mix(s0, s1, g.x), mix(s2, s3, g.x), g.y) + 0.5);\n"
	"#else\n"
	"	ivec2 p = vbase + ivec2(floor(vuv)) + sp;\n"
	"	if(p.x < clip.x || p.y < clip.y || p.x >= clip.z || p.y >= clip.w) s = vec4(0.0);\n"
	"	else s = fetch(wrap2(p));\n"
	"#endif\n"
	"	uvec4 c = uvec4(clamp(floor(vc + 0.5), 0.0, 255.0));\n"
	"	uvec4 t = uvec4(s)*c + 128u;\n"	/* CALC11 */
	"	t = (t + (t >> 8u)) >> 8u;\n"
	"	if(zdiscard != 0 && t == uvec4(0u)) discard;\n"
	"	o = vec4(t) / 255.0;\n"
	"}\n";

/*
 * GLES 2 (GLSL ES 1.00): the sampler path alone. No noperspective: c
 * comes multiplied by w, and gl_FragCoord.w, 1/w interpolated on the
 * screen, undoes the GPU's perspective; no flat or integer attributes:
 * base is a float, the same at each vertex, rounded. CALC11 in float,
 * exact below 2^24.
 */
static char vses[] =
	"attribute vec4 pos;\n"
	"attribute vec4 col;\n"
	"attribute vec2 uv;\n"
	"attribute vec2 base;\n"
	"varying vec4 vc;\n"
	"varying vec2 vuv;\n"
	"varying vec2 vbase;\n"
	"void main(){ gl_Position = pos; vc = col; vuv = uv; vbase = base; }\n";

static char fses[] =
	"precision highp float;\n"
	"varying vec4 vc;\n"
	"varying vec2 vuv;\n"
	"varying vec2 vbase;\n"
	"uniform sampler2D tex;\n"
	"uniform vec2 tsize;\n"
	"uniform int zdiscard;\n"
	"uniform int noalpha;\n"
	"void main(){\n"
	"	vec4 s = floor(texture2D(tex, (floor(vbase + 0.5) + vuv) / tsize) * 255.0 + 0.5);\n"
	"	if(noalpha != 0) s.a = 255.0;\n"
	"	vec4 c = clamp(floor(vc * gl_FragCoord.w + 0.5), 0.0, 255.0);\n"
	"	vec4 t = s*c + 128.0;\n"
	"	t = floor((t + floor(t / 256.0)) / 256.0);\n"
	"	if(zdiscard != 0 && t == vec4(0.0)) discard;\n"
	"	gl_FragColor = t / 255.0;\n"
	"}\n";

/*
 * 'd' on the GPU (hwgen): memdraw's arithmetic for every op, exactly
 * (CALC11 and CALC12 in float, exact below 2^24), on src, mask and a
 * copy of dst's pixels (dtex), as libmemdraw's alphacalc functions.
 * Values 0..255; positions in image coordinates, the pixel's top left.
 */
static char dvs[] =
	"IN vec4 pos;\n"
	"void main(){ gl_Position = pos; }\n";

static char dfs[] =
	"uniform vec2 dmin;\n"	/* the image point at the framebuffer's (0, 0) */
	"uniform float op;\n"
	"uniform float smode, srepl, salpha;\n"	/* smode 0: scol */
	"uniform vec4 scol, sr;\n"	/* sr: src->r */
	"uniform vec2 sdelta, sorg, ssize;\n"	/* src point = p + sdelta; its texture's origin and size */
	"uniform sampler2D stex;\n"
	"uniform float mmode, mrepl, mval;\n"	/* mmode 0: mval; 1: the texture's alpha; 2: its grey */
	"uniform vec4 mr;\n"
	"uniform vec2 mdelta, morg, msize;\n"
	"uniform sampler2D mtex;\n"
	"uniform float dread, dalpha;\n"
	"uniform vec2 dorg, dsize;\n"
	"uniform sampler2D dtex;\n"
	"float wrap(float a, float n){\n"
	"	float r = a - n*floor(a/n);\n"
	"	if(r < 0.0) r += n; else if(r >= n) r -= n;\n"
	"	return r;\n"
	"}\n"
	"vec2 wrap2(vec2 q, vec4 r){ return r.xy + vec2(wrap(q.x - r.x, r.z - r.x), wrap(q.y - r.y, r.w - r.y)); }\n"
	"vec4 fetch(sampler2D t, vec2 q, vec2 org, vec2 size){\n"
	"	return floor(TEX(t, (q - org + 0.5) / size) * 255.0 + 0.5);\n"
	"}\n"
	"float c11(float a, float v){ float t = a*v + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"vec4 c11v(float a, vec4 v){ vec4 t = a*v + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"vec4 c12v(float a1, vec4 v1, float a2, vec4 v2){ vec4 t = a1*v1 + a2*v2 + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"void main(){\n"
	"	vec2 p = floor(gl_FragCoord.xy) + dmin;\n"
	"	vec4 s, d, o;\n"
	"	float ma, sa, da, fs, fd;\n"
	"	if(smode < 0.5) s = scol;\n"
	"	else{\n"
	"		vec2 q = p + sdelta;\n"
	"		if(srepl > 0.5) q = wrap2(q, sr);\n"
	"		s = fetch(stex, q, sorg, ssize);\n"
	"		if(salpha < 0.5) s.a = 255.0;\n"
	"	}\n"
	"	if(mmode < 0.5) ma = mval;\n"
	"	else{\n"
	"		vec2 q = p + mdelta;\n"
	"		if(mrepl > 0.5) q = wrap2(q, mr);\n"
	"		vec4 m = fetch(mtex, q, morg, msize);\n"
	"		ma = mmode < 1.5 ? m.a : m.r;\n"
	"	}\n"
	"	d = dread > 0.5 ? fetch(dtex, p, dorg, dsize) : vec4(0.0);\n"
	"	sa = s.a;\n"
	"	da = dalpha > 0.5 ? d.a : 255.0;\n"
	"	d.a = da;\n"
	"	if(op < 0.5)\n"	/* Clear */
	"		o = vec4(0.0);\n"
	"	else if(op == 1.0 || op == 4.0){\n"	/* DoutS, DinS */
	"		fd = c11(sa, ma);\n"
	"		if(op == 1.0) fd = 255.0 - fd;\n"
	"		o = c11v(fd, d);\n"
	"	}else if(op == 2.0 || op == 8.0 || op == 10.0){\n"	/* SoutD, SinD, S */
	"		if(op == 2.0) da = 255.0 - da;\n"
	"		fs = ma;\n"
	"		if(op != 10.0) fs = c11(fs, da);\n"
	"		o = c11v(fs, s);\n"
	"	}else if(op == 11.0){\n"	/* SoverD */
	"		fd = 255.0 - c11(sa, ma);\n"
	"		o = c12v(ma, s, fd, d);\n"
	"	}else{\n"	/* SxorD, DatopS, DoverS, SatopD */
	"		fs = op == 9.0 ? c11(ma, da) : c11(ma, 255.0 - da);\n"
	"		if(op == 7.0) fd = 255.0;\n"
	"		else{\n"
	"			fd = c11(sa, ma);\n"
	"			if(op != 6.0) fd = 255.0 - fd;\n"
	"		}\n"
	"		o = c12v(fs, s, fd, d);\n"
	"	}\n"
	/* as memdraw stores bytes: colour over alpha (not premultiplied) wraps */
	"	o -= 256.0*floor(o / 256.0);\n"
	"	OUT = o / 255.0;\n"
	"}\n";

typedef struct Dprog Dprog;
struct Dprog
{
	GLuint	p;
	GLint	dmin, op, smode, srepl, salpha, scol, sr, sdelta, sorg, ssize, stex;
	GLint	mmode, mrepl, mval, mr, mdelta, morg, msize, mtex;
	GLint	dread, dalpha, dorg, dsize, dtex;
};
static Dprog	dprog;
static GLuint	dcopy[2];	/* dst's pixels for the shader: [dst has alpha] */
static int	dcw[2], dch[2];
static int	nohwgen;	/* hwgen failed: memdraw draws 'd' */

/*
 * 'V' on the GPU (glyuv): memyuv's arithmetic in its fixed point, so
 * its pixels. taps: where each column (rows 0 and 1: luma, chroma)
 * and row (2 and 3) drawn samples, from _memyuvtaps. Not with GLES 2,
 * which has no integers to count on.
 */
static char yfs[] =
	"uniform ivec2 org;\n"	/* the framebuffer's pixel of the first tap */
	"uniform int smooth_;\n"
	"uniform int m[6];\n"	/* Memyuvmatrix */
	"uniform isampler2D taps;\n"
	"uniform sampler2D yt, ut, vt;\n"
	"out vec4 o;\n"
	"int px(sampler2D t, int x, int y){ return int(texelFetch(t, ivec2(x, y), 0).r*255.0 + 0.5); }\n"
	/* a tap: i, j, and the fraction of j, 12 bits */
	"int row(sampler2D t, ivec4 h, int y){\n"
	"	int a = px(t, h.x, y), b = px(t, h.y, y);\n"
	"	return ((a<<12) + h.z*(b-a) + 8)>>4;\n"
	"}\n"
	"int bi(sampler2D t, ivec4 h, ivec4 v){\n"
	"	return (row(t, h, v.x)*(4096-v.z) + row(t, h, v.y)*v.z + 4096)>>13;\n"
	"}\n"
	"void main(){\n"
	"	ivec2 p = ivec2(gl_FragCoord.xy) - org;\n"
	"	ivec4 hy = texelFetch(taps, ivec2(p.x, 0), 0), hc = texelFetch(taps, ivec2(p.x, 1), 0);\n"
	"	ivec4 ly = texelFetch(taps, ivec2(p.y, 2), 0), lc = texelFetch(taps, ivec2(p.y, 3), 0);\n"
	"	int l, u, v, s = 0;\n"
	"	if(smooth_ != 0){\n"
	"		s = 7;\n"
	"		l = bi(yt, hy, ly); u = bi(ut, hc, lc); v = bi(vt, hc, lc);\n"
	"	}else{\n"
	"		l = px(yt, hy.x, ly.x); u = px(ut, hc.x, lc.x); v = px(vt, hc.x, lc.x);\n"
	"	}\n"
	"	l = (l - (m[0]<<s))*m[1] + (4096<<s);\n"
	"	u -= 128<<s;\n"
	"	v -= 128<<s;\n"
	"	ivec3 c = ivec3(l + m[2]*v, l + m[3]*u + m[4]*v, l + m[5]*u) >> (13+s);\n"
	"	o = vec4(vec3(clamp(c, 0, 255)), 255.0) / 255.0;\n"
	"}\n";

typedef struct Yprog Yprog;
struct Yprog
{
	GLuint	p;
	GLint	org, smooth_, m, taps, yt, ut, vt;
};
static Yprog	yprog;
static GLuint	taptex;
static int	tapw;	/* its width */
/*
 * Smaller 'd's are left to memdraw, on the rows glsync reads back:
 * on a tiler (V3D, VC4) each draw that copies dst flushes the tiles,
 * and text, a 'd' a glyph, took 19 ms a frame on the Pi 5 against
 * 14 (teapot3d's stats). $devdrawglmin sets it (0: every 'd').
 */
static int	hwgenmin = 64*64;
static int	hwgen(Memdrawparam*, Gimg*);

/* how a Memimage's pixels go to and from GL: 32 bits, 8-bit channels */
static int
pixfmt(u32int chan, GLenum *f, GLenum *t, int *alpha)
{
	if(es){
		/* bytes in memory order: BGRA (EXT_texture_format_BGRA8888) or RGBA; RGBA32's reversed (pixswap) */
		*t = GL_UNSIGNED_BYTE;
		switch(chan){
		case ARGB32:
		case XRGB32:
			*f = GL_BGRA;
			*alpha = chan == ARGB32;
			return 1;
		case RGBA32:
		case ABGR32:
		case XBGR32:
			*f = GL_RGBA;
			*alpha = chan != XBGR32;
			return 1;
		}
		return 0;
	}
	switch(chan){
	case RGBA32:
		*f = GL_RGBA; *t = GL_UNSIGNED_INT_8_8_8_8; *alpha = 1;
		return 1;
	case ARGB32:
		*f = GL_BGRA; *t = GL_UNSIGNED_INT_8_8_8_8_REV; *alpha = 1;
		return 1;
	case XRGB32:
		*f = GL_BGRA; *t = GL_UNSIGNED_INT_8_8_8_8_REV; *alpha = 0;
		return 1;
	case ABGR32:
		*f = GL_RGBA; *t = GL_UNSIGNED_INT_8_8_8_8_REV; *alpha = 1;
		return 1;
	case XBGR32:
		*f = GL_RGBA; *t = GL_UNSIGNED_INT_8_8_8_8_REV; *alpha = 0;
		return 1;
	}
	return 0;
}

/* GLES 2 has no packed types: RGBA32's bytes are reversed in each pixel on the way */
static int
pixswap(u32int chan)
{
	return es && chan == RGBA32;
}

static uchar	*swb;
static int	nswb;

static uchar*
swapbuf(int n)
{
	if(n > nswb){
		free(swb);
		swb = malloc(n);
		nswb = swb != nil ? n : 0;
	}
	return swb;
}

/* w×h pixels of 4 bytes from s to d, each pixel's bytes reversed (pixswap) */
static void
swaprows(uchar *d, int dstride, uchar *s, int sstride, int w, int h)
{
	uchar *p, *q;
	int x;

	for(; h > 0; h--, d += dstride, s += sstride)
		for(x=0, p=d, q=s; x<w; x++, p+=4, q+=4){
			p[0] = q[3];
			p[1] = q[2];
			p[2] = q[1];
			p[3] = q[0];
		}
}

/* depth texture tex of kind as the bound framebuffer's depth */
static void
attachz(GLuint tex, int kind)
{
	if(kind == 1 && es){
		/* no DEPTH_STENCIL_ATTACHMENT in GLES 2 */
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
		return;
	}
	glFramebufferTexture2D(GL_FRAMEBUFFER, kind == 1 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT,
		GL_TEXTURE_2D, tex, 0);
}

static int
zindex(u32int chan)
{
	switch(chan){
	case Z16:
		return 0;
	case Z24X8:
		return 1;
	case ZAUTO:
		return es ? 1 : 2;	/* GLES 2: no float depth; the same word as Z24X8 */
	}
	return -1;
}

/* GLSL 1.40, as GL 3.1 has (the Raspberry Pi 5's V3D) */
static GLuint
shader(GLenum type, char *defs, char *s)
{
	GLuint sh;
	GLint ok;
	char log[1024];
	char *src[3];

	src[0] = es ? "#version 100\n" : "#version 140\n";
	src[1] = defs != nil ? defs : "";
	src[2] = s;
	sh = glCreateShader(type);
	glShaderSource(sh, 3, (const char**)src, nil);
	glCompileShader(sh);
	glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if(!ok){
		glGetShaderInfoLog(sh, sizeof log, nil, log);
		fprint(2, "devdraw: gl shader: %s\n", log);
		return 0;
	}
	return sh;
}

static int
mkprog(Prog *g, int repl, int smooth, int sampler)
{
	char defs[96];
	GLint ok;

	snprint(defs, sizeof defs, "#define REPL %d\n#define SMOOTH %d\n#define SAMPLER %d\n",
		repl, smooth, sampler);
	g->p = glCreateProgram();
	glAttachShader(g->p, shader(GL_VERTEX_SHADER, nil, es ? vses : vs));
	glAttachShader(g->p, shader(GL_FRAGMENT_SHADER, defs, es ? fses : fs));
	glBindAttribLocation(g->p, 0, "pos");
	glBindAttribLocation(g->p, 1, "col");
	glBindAttribLocation(g->p, 2, "uv");
	glBindAttribLocation(g->p, 3, "base");
	if(!es)
		glBindFragDataLocation(g->p, 0, "o");
	glLinkProgram(g->p);
	glGetProgramiv(g->p, GL_LINK_STATUS, &ok);
	if(!ok)
		return 0;
	g->sp = glGetUniformLocation(g->p, "sp");
	g->clip = glGetUniformLocation(g->p, "clip");
	g->sr = glGetUniformLocation(g->p, "sr");
	g->tr = glGetUniformLocation(g->p, "tr");
	g->zdisc = glGetUniformLocation(g->p, "zdiscard");
	g->tex = glGetUniformLocation(g->p, "tex");
	g->tsize = glGetUniformLocation(g->p, "tsize");
	g->noalpha = glGetUniformLocation(g->p, "noalpha");
	return 1;
}

static int
mkdprog(void)
{
	char *vdefs, *fdefs;
	GLuint v, f;
	GLint ok;
	Dprog *g;

	g = &dprog;
	if(es){
		vdefs = "#define IN attribute\n";
		fdefs = "precision highp float;\n#define TEX texture2D\n#define OUT gl_FragColor\n";
	}else{
		vdefs = "#define IN in\n";
		fdefs = "#define TEX texture\n#define OUT dout\nout vec4 dout;\n";
	}
	if((v = shader(GL_VERTEX_SHADER, vdefs, dvs)) == 0 || (f = shader(GL_FRAGMENT_SHADER, fdefs, dfs)) == 0)
		return 0;
	g->p = glCreateProgram();
	glAttachShader(g->p, v);
	glAttachShader(g->p, f);
	glBindAttribLocation(g->p, 0, "pos");
	if(!es)
		glBindFragDataLocation(g->p, 0, "dout");
	glLinkProgram(g->p);
	glGetProgramiv(g->p, GL_LINK_STATUS, &ok);
	if(!ok)
		return 0;
#define U(x) g->x = glGetUniformLocation(g->p, #x)
	U(dmin); U(op);
	U(smode); U(srepl); U(salpha); U(scol); U(sr); U(sdelta); U(sorg); U(ssize); U(stex);
	U(mmode); U(mrepl); U(mval); U(mr); U(mdelta); U(morg); U(msize); U(mtex);
	U(dread); U(dalpha); U(dorg); U(dsize); U(dtex);
#undef U
	return 1;
}

static int
mkyprog(void)
{
	GLuint v, f;
	GLint ok;
	Yprog *g;

	g = &yprog;
	if((v = shader(GL_VERTEX_SHADER, "#define IN in\n", dvs)) == 0 || (f = shader(GL_FRAGMENT_SHADER, nil, yfs)) == 0)
		return 0;
	g->p = glCreateProgram();
	glAttachShader(g->p, v);
	glAttachShader(g->p, f);
	glBindAttribLocation(g->p, 0, "pos");
	glBindFragDataLocation(g->p, 0, "o");
	glLinkProgram(g->p);
	glGetProgramiv(g->p, GL_LINK_STATUS, &ok);
	if(!ok)
		return 0;
#define U(x) g->x = glGetUniformLocation(g->p, #x)
	U(org); U(smooth_); U(m); U(taps); U(yt); U(ut); U(vt);
#undef U
	return 1;
}

static GLuint
newtex(GLenum ifmt, int w, int h, GLenum f, GLenum t)
{
	GLuint x;

	glGenTextures(1, &x);
	glBindTexture(GL_TEXTURE_2D, x);
	glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w, h, 0, f, t, nil);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	if(!es)
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
	return x;
}

static int
roundup(int n)
{
	return (n + 255) & ~255;
}

static Rectangle
runion(Rectangle a, Rectangle b)
{
	if(Dx(a) <= 0 || Dy(a) <= 0)
		return b;
	if(Dx(b) <= 0 || Dy(b) <= 0)
		return a;
	combinerect(&a, b);
	return a;
}

static int
rempty(Rectangle r)
{
	return Dx(r) <= 0 || Dy(r) <= 0;
}

/* m's pixels are laid out as g's: the same data seen through the same rectangle */
static int
samelayout(Gimg *g, Memimage *m)
{
	return m->chan == g->chan && m->width == g->width && rectinrect(m->r, g->r)
		&& byteaddr(m, g->r.min) == g->addr;
}

static Gimg*
gimg(Memimage *m, int kind)
{
	Gimg *g;
	GLenum f = 0, t = 0;
	int a;

	g = m->data->hw;
	if(g != nil)
		return samelayout(g, m) ? g : nil;
	if(Dx(m->r) > maxtex || Dy(m->r) > maxtex)
		return nil;
	if(kind < 0 && !pixfmt(m->chan, &f, &t, &a))
		return nil;
	if(kind == Kgrey && m->chan != GREY1 && m->chan != GREY2 && m->chan != GREY4 && m->chan != GREY8)
		return nil;
	if(kind == 2 && es)
		return nil;	/* no float depth in GLES 2 */
	g = mallocz(sizeof *g, 1);
	if(g == nil)
		return nil;
	g->md = m->data;
	g->r = m->r;
	g->chan = m->chan;
	g->width = m->width;
	g->addr = byteaddr(m, m->r.min);
	g->kind = kind;
	switch(kind){
	case -1:
		if(!nowin && glwinbuf(m) != 0){
			glGenTextures(1, &g->tex);
			if(glbindwin(glwinbuf(m), g->tex, &g->win)){
				g->winbuf = glwinbuf(m);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				if(!es)
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
				break;
			}
			glDeleteTextures(1, &g->tex);
			g->win = nil;
		}
		if(es)	/* the internal format is the format */
			g->tex = newtex(f, Dx(m->r), Dy(m->r), f, t);
		else
			g->tex = newtex(GL_RGBA8, Dx(m->r), Dy(m->r), GL_RGBA, GL_UNSIGNED_BYTE);
		break;
	case 0:
		g->tex = newtex(es ? GL_DEPTH_COMPONENT : GL_DEPTH_COMPONENT16, Dx(m->r), Dy(m->r),
			GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT);
		break;
	case 1:
		g->tex = newtex(es ? GL_DEPTH_STENCIL : GL_DEPTH24_STENCIL8, Dx(m->r), Dy(m->r),
			GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8);
		break;
	case 2:
		g->tex = newtex(GL_DEPTH_COMPONENT32F, Dx(m->r), Dy(m->r), GL_DEPTH_COMPONENT, GL_FLOAT);
		g->shadow = malloc(Dx(m->r)*Dy(m->r)*sizeof(float));
		if(g->shadow == nil){
			glDeleteTextures(1, &g->tex);
			free(g);
			return nil;
		}
		break;
	case Kgrey:
		/* sampled, never drawn on: no framebuffer */
		g->tex = es ? newtex(GLluminance, Dx(m->r), Dy(m->r), GLluminance, GL_UNSIGNED_BYTE)
			: newtex(GL_R8, Dx(m->r), Dy(m->r), GL_RED, GL_UNSIGNED_BYTE);
		goto Done;
	}
	glGenFramebuffers(1, &g->fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
	if(kind < 0)
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g->tex, 0);
	else{
		attachz(g->tex, kind);
		if(!es){
			glDrawBuffer(GL_NONE);
			glReadBuffer(GL_NONE);
		}
	}
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE){
		fprint(2, "devdraw: gl: framebuffer of %R incomplete\n", m->r);
		glDeleteFramebuffers(1, &g->fbo);
		glDeleteTextures(1, &g->tex);
		if(g->win != nil)
			glunbindwin(g->win);
		free(g->shadow);
		free(g);
		return nil;
	}
Done:
	g->cpudirty = g->r;	/* nothing loaded yet */
	if(g->win != nil){
		g->cpudirty = Rect(0, 0, 0, 0);	/* the window system has every pixel */
		g->winsync = 1;
	}
	g->next = gimgs;
	gimgs = g;
	m->data->hw = g;
	return g;
}

static uchar*
gaddr(Gimg *g, Point p)
{
	return g->addr + (p.y - g->r.min.y)*g->width*sizeof(u32int)
		+ (p.x - g->r.min.x)*(g->kind == 0 ? 2 : 4);
}

/* GLES 2: r of the CPU's pixels to g's texture, or back (read) */
static void
esmove(Gimg *g, Rectangle r, int read)
{
	GLenum f = 0, t = 0;
	Rectangle q;
	uchar *b;
	int a, n;

	n = g->kind == 0 ? 2 : 4;
	switch(g->kind){
	case -1:
		pixfmt(g->chan, &f, &t, &a);
		break;
	case 0:
		f = GL_DEPTH_COMPONENT;
		t = GL_UNSIGNED_SHORT;
		break;
	case 1:
		f = GL_DEPTH_STENCIL;
		t = GL_UNSIGNED_INT_24_8;
		break;
	}
	q = rectsubpt(r, g->r.min);
	b = nil;
	if(pixswap(g->chan) && (b = swapbuf(4*Dx(r)*Dy(r))) == nil)
		return;
	if(read){
		glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
		glPixelStorei(GL_PACK_ALIGNMENT, n);
		glPixelStorei(GL_PACK_ROW_LENGTH, b != nil ? Dx(r) : 4*g->width/n);
		glReadPixels(q.min.x, q.min.y, Dx(q), Dy(q), f, t, b != nil ? b : gaddr(g, r.min));
		if(b != nil)
			swaprows(gaddr(g, r.min), 4*g->width, b, 4*Dx(r), Dx(r), Dy(r));
	}else{
		if(b != nil)
			swaprows(b, 4*Dx(r), gaddr(g, r.min), 4*g->width, Dx(r), Dy(r));
		glBindTexture(GL_TEXTURE_2D, g->tex);
		glPixelStorei(GL_UNPACK_ALIGNMENT, n);
		glPixelStorei(GL_UNPACK_ROW_LENGTH, b != nil ? Dx(r) : 4*g->width/n);
		glTexSubImage2D(GL_TEXTURE_2D, 0, q.min.x, q.min.y, Dx(q), Dy(q), f, t, b != nil ? b : gaddr(g, r.min));
	}
}

/* a Kgrey texture's r from the CPU's GREY1 to GREY8 pixels: the 8-bit values memdraw's masks give */
static void
loadgrey(Gimg *g, Rectangle r)
{
	uchar *b, *row, *q;
	int x, y, d, n, v, sh;

	d = chantodepth(g->chan);
	if(d == 8){
		glBindTexture(GL_TEXTURE_2D, g->tex);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		glPixelStorei(GL_UNPACK_ROW_LENGTH, g->width*sizeof(u32int));
		glTexSubImage2D(GL_TEXTURE_2D, 0, r.min.x - g->r.min.x, r.min.y - g->r.min.y, Dx(r), Dy(r),
			es ? GLluminance : GL_RED, GL_UNSIGNED_BYTE,
			g->addr + (r.min.y - g->r.min.y)*g->width*sizeof(u32int) + (r.min.x - g->r.min.x));
		return;
	}
	if((b = swapbuf(Dx(r)*Dy(r))) == nil)
		return;
	q = b;
	for(y=r.min.y; y<r.max.y; y++){
		row = g->addr + (y - g->r.min.y)*g->width*sizeof(u32int);
		for(x=r.min.x; x<r.max.x; x++){
			n = (x - g->r.min.x) + ((g->r.min.x*d) & 7)/d;	/* pixels from row's first byte */
			v = row[n*d/8];
			sh = 8 - d - (n*d & 7);
			v = (v >> sh) & ((1<<d) - 1);
			*q++ = v*255/((1<<d) - 1);
		}
	}
	glBindTexture(GL_TEXTURE_2D, g->tex);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, Dx(r));
	glTexSubImage2D(GL_TEXTURE_2D, 0, r.min.x - g->r.min.x, r.min.y - g->r.min.y, Dx(r), Dy(r),
		es ? GLluminance : GL_RED, GL_UNSIGNED_BYTE, b);
}

/* load r of the CPU's pixels into g's texture */
static void
load(Gimg *g, Rectangle r)
{
	GLenum f = 0, t = 0;
	float *fp;
	u32int *zp;
	int a, x, y, w;

	if(!rectclip(&r, g->r))
		return;
	if(g->kind == Kgrey){
		loadgrey(g, r);
		return;
	}
	if(es){
		esmove(g, r, 0);
		return;
	}
	glBindTexture(GL_TEXTURE_2D, g->tex);
	glPixelStorei(GL_UNPACK_ALIGNMENT, g->kind == 0 ? 2 : 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, g->kind == 0 ? 2*g->width : g->width);
	x = r.min.x - g->r.min.x;
	y = r.min.y - g->r.min.y;
	switch(g->kind){
	case -1:
		pixfmt(g->chan, &f, &t, &a);
		glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, Dx(r), Dy(r), f, t, gaddr(g, r.min));
		break;
	case 0:
		glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, Dx(r), Dy(r), GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, gaddr(g, r.min));
		break;
	case 1:
		glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, Dx(r), Dy(r), GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, gaddr(g, r.min));
		break;
	case 2:
		w = Dx(g->r);
		for(y=r.min.y; y<r.max.y; y++){
			zp = (u32int*)gaddr(g, Pt(r.min.x, y));
			fp = g->shadow + (y - g->r.min.y)*w + (r.min.x - g->r.min.x);
			for(x=0; x<Dx(r); x++)
				fp[x] = zp[x] * (1.0/4294967296.0);
		}
		glPixelStorei(GL_UNPACK_ROW_LENGTH, w);
		glTexSubImage2D(GL_TEXTURE_2D, 0, r.min.x - g->r.min.x, r.min.y - g->r.min.y, Dx(r), Dy(r),
			GL_DEPTH_COMPONENT, GL_FLOAT, g->shadow + (r.min.y - g->r.min.y)*w + (r.min.x - g->r.min.x));
		break;
	}
}

/* read r of g's texture back into the CPU's pixels */
static void
readback(Gimg *g, Rectangle r)
{
	GLenum f = 0, t = 0;
	float *fp, *sp;
	u32int *zp;
	double d;
	int a, x, y, w;

	if(!rectclip(&r, g->r))
		return;
	if(es){
		esmove(g, r, 1);
		return;
	}
	glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
	glPixelStorei(GL_PACK_ALIGNMENT, g->kind == 0 ? 2 : 4);
	glPixelStorei(GL_PACK_ROW_LENGTH, g->kind == 0 ? 2*g->width : g->width);
	x = r.min.x - g->r.min.x;
	y = r.min.y - g->r.min.y;
	switch(g->kind){
	case -1:
		pixfmt(g->chan, &f, &t, &a);
		glReadPixels(x, y, Dx(r), Dy(r), f, t, gaddr(g, r.min));
		break;
	case 0:
		glReadPixels(x, y, Dx(r), Dy(r), GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, gaddr(g, r.min));
		break;
	case 1:
		glReadPixels(x, y, Dx(r), Dy(r), GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, gaddr(g, r.min));
		break;
	case 2:
		/* only depths that changed: float keeps 24 of the 32 bits */
		w = Dx(r);
		if(nzf < w*Dy(r)){
			free(zf);
			nzf = w*Dy(r);
			zf = malloc(nzf*sizeof zf[0]);
			if(zf == nil){
				nzf = 0;
				return;
			}
		}
		glPixelStorei(GL_PACK_ROW_LENGTH, w);
		glReadPixels(x, y, w, Dy(r), GL_DEPTH_COMPONENT, GL_FLOAT, zf);
		fp = zf;
		for(y=r.min.y; y<r.max.y; y++){
			zp = (u32int*)gaddr(g, Pt(r.min.x, y));
			sp = g->shadow + (y - g->r.min.y)*Dx(g->r) + (r.min.x - g->r.min.x);
			for(x=0; x<w; x++, fp++){
				if(*fp == sp[x])
					continue;
				sp[x] = *fp;
				d = *fp * 4294967296.0;
				zp[x] = d >= 4294967295.0 ? 0xFFFFFFFF : d <= 0 ? 0 : (u32int)d;
			}
		}
		break;
	}
}

/* the texture up to date, for the GPU */
static void
gpuready(Gimg *g)
{
	if(g->winsync){
		glwinsync(g->winbuf);
		g->winsync = 0;
	}
	if(!rempty(g->cpudirty)){
		load(g, g->cpudirty);
		g->cpudirty = Rect(0, 0, 0, 0);
	}
}

/* m's pixels are drawn where the window system shows them: what the GPU draws needs no put */
static int
winheld(Memimage *m)
{
	Gimg *g;

	g = m->data->hw;
	return g != nil && g->win != nil;
}

/* GL's writes to window system buffers done: they may be read or written there */
static void
winfinish(void)
{
	if(pending()){
		acq();
		rel();
	}
	if(glpending){
		acq();
		glFinish();
		rel();
		glpending = 0;
	}
}

/* the GPU changed r of g */
static void
gpuwrote(Gimg *g, Rectangle r)
{
	g->gpudirty = runion(g->gpudirty, r);
	if(rectXrect(g->cpuvalid, r))
		g->cpuvalid = Rect(0, 0, 0, 0);
}

/* the CPU's copy of s is not current: the GPU changed it since */
static int
stale(Gimg *g, Rectangle s)
{
	return rectclip(&s, g->gpudirty) && !rectinrect(s, g->cpuvalid);
}

/*
 * memsynchook: memdraw is about to read, change or overwrite r of m.
 * Called with the context released.
 */
static void
glsync(Memimage *m, Rectangle r, int mode)
{
	Gimg *g;

	g = m->data->hw;
	if(pendingon(g)){
		acq();	/* the lines and polys waiting are drawn first */
		rel();
	}
	if(!samelayout(g, m) || !rectclip(&r, g->r))
		r = g->r;	/* another view of the pixels: all of them */
	if(g->win != nil && mode != Mread){
		/* the CPU's writes go to the window system's buffer too */
		winfinish();
		g->winsync = 1;
	}
	if(mode == Mover && rectinrect(g->gpudirty, r))
		g->gpudirty = g->cpuvalid = Rect(0, 0, 0, 0);
	else if(!rempty(g->gpudirty)){
		Rectangle b, u;

		/*
		 * Only the rows of r come back (text over a frame drawn on
		 * the GPU): cpuvalid then says where the CPU's copy is
		 * current within gpudirty. What the CPU changed (cpudirty,
		 * a bounding box) must stay inside the current pixels, and
		 * is loaded before any read back, which would undo it.
		 */
		u = mode != Mread && g->win == nil ? runion(g->cpudirty, r) : r;
		if(!stale(g, r) && stale(g, u)){
			acq();
			gpuready(g);
			rel();
		}else if(stale(g, r)){
			/*
			 * cpuvalid grows to a band of whole rows taking in r's,
			 * reading back only the rows it gains (the spans of a
			 * line or poly come in any order). What the CPU changed
			 * lies within cpuvalid, so needs no loading first:
			 * loading it for each span cost a load and a read back
			 * a span (wireframe over a frame drawn on the GPU).
			 */
			Rectangle v;

			v = g->cpuvalid;
			if(rempty(v) || v.min.x != g->r.min.x || v.max.x != g->r.max.x){
				v = Rect(0, 0, 0, 0);
				b = Rect(g->r.min.x, r.min.y, g->r.max.x, r.max.y);
			}else{
				int n;

				/* at least doubled, toward r: a few read backs a frame */
				b = runion(v, Rect(g->r.min.x, r.min.y, g->r.max.x, r.max.y));
				n = 2*Dy(v) - Dy(b);
				if(n > 0){
					if(r.min.y < v.min.y)
						b.min.y -= n;
					else
						b.max.y += n;
					if(b.min.y < g->r.min.y)
						b.min.y = g->r.min.y;
					if(b.max.y > g->r.max.y)
						b.max.y = g->r.max.y;
				}
			}
			acq();
			if(g->winsync || (!rempty(g->cpudirty) && (rempty(v) || !rectinrect(g->cpudirty, v)))){
				gpuready(g);
				v = Rect(0, 0, 0, 0);	/* nothing kept: read all of b */
			}
			if(rempty(v)){
				u = b;
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
			}else{
				u = Rect(b.min.x, b.min.y, b.max.x, v.min.y);
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
				u = Rect(b.min.x, v.max.y, b.max.x, b.max.y);
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
			}
			if(rectinrect(g->gpudirty, b))
				g->gpudirty = g->cpuvalid = Rect(0, 0, 0, 0);
			else
				g->cpuvalid = b;
			rel();
		}
	}
	if(mode != Mread && g->win == nil)
		g->cpudirty = runion(g->cpudirty, r);
}

static void
dropgimg(Gimg *g)
{
	Gimg **l;
	int i;

	for(i=0; i<npair; ){
		if(pairs[i].c == g || pairs[i].z == g){
			glDeleteFramebuffers(1, &pairs[i].fbo);
			pairs[i] = pairs[--npair];
		}else
			i++;
	}
	glDeleteFramebuffers(1, &g->fbo);
	glDeleteTextures(1, &g->tex);
	if(g->win != nil){
		glFinish();
		glunbindwin(g->win);
	}
	for(l=&gimgs; *l!=nil; l=&(*l)->next)
		if(*l == g){
			*l = g->next;
			break;
		}
	free(g->shadow);
	free(g);
}

/* memfreehook: the pixels are going */
static void
glfree(Memdata *md)
{
	acq();
	dropgimg(md->hw);
	rel();
	md->hw = nil;
}

/* the framebuffer of colour c and depth z (or none) */
static GLuint
pairfbo(Gimg *c, Gimg *z)
{
	Pair *p;
	int i;

	for(i=0; i<npair; i++)
		if(pairs[i].c == c && pairs[i].z == z)
			return pairs[i].fbo;
	if(z == nil)
		return c->fbo;
	if(npair == Npair){
		glDeleteFramebuffers(1, &pairs[0].fbo);
		pairs[0] = pairs[--npair];
	}
	p = &pairs[npair];
	p->c = c;
	p->z = z;
	glGenFramebuffers(1, &p->fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, p->fbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, c->tex, 0);
	attachz(z->tex, z->kind);
	if(glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE){
		glDeleteFramebuffers(1, &p->fbo);
		return 0;
	}
	npair++;
	return p->fbo;
}

/*
 * Vertices for the GPU. The area's top left pixel is the framebuffer's
 * (0, 0); its rows go down in memory, and GL's window y follows memory
 * order, so there is no flip.
 */
typedef struct Map Map;
struct Map
{
	vlong	ox, oy;	/* the texture's origin, 28.4 */
	Rectangle	clip;	/* the area and a pixel round it, from the origin */
	int	vx, vy, v;	/* viewport */
	int	fast;	/* src through the sampler (§5.3): bases from src->r.min */
	int	repl;	/* and wrapped into it */
	int	bx, by;	/* sp - src->r.min */
	int	tw, th;	/* Dx, Dy of src->r */
};

static void
emit(Map *m, Gv *g, double x, double y, double z, double c[4],
	double q, double u, double v, int bu, int bv)
{
	double w, nx, ny;
	int i;

	/*
	 * x, y: 28.4 from the texture's origin; q in (0, 1], the
	 * triangle's largest is 1. In double, not long double: on arm64
	 * that is 128 bits in software, and it all goes to float.
	 */
	w = 1/q;
	nx = (x/16 - m->vx)*2/m->v - 1;
	ny = (y/16 - m->vy)*2/m->v - 1;
	if(vc4){
		/*
		 * VC4 takes x·(1/w) to its 1/16 pixel grid from the viewport's
		 * centre toward zero, and its 1/w is not exact: w = 3 put
		 * vertices a step off. Half a step further out, it lands on
		 * the step meant.
		 */
		if(nx != 0)
			nx += (nx > 0 ? 1 : -1)/(16.0*m->v);
		if(ny != 0)
			ny += (ny > 0 ? 1 : -1)/(16.0*m->v);
	}
	g->pos[0] = nx*w;
	g->pos[1] = ny*w;
	/* GLES 2 has no glClipControl: window z is (z+1)/2 */
	g->pos[2] = (es ? z/2147483648.0 - 1 : z/4294967296.0)*w;
	g->pos[3] = w;
	for(i=0; i<4; i++)
		g->c[i] = es ? c[i]*w : c[i];	/* GLES 2: no noperspective, undone by gl_FragCoord.w */
	g->uv[0] = u;
	g->uv[1] = v;
	g->base[0] = bu;
	g->base[1] = bv;
	g->fbase[0] = bu;
	g->fbase[1] = bv;
}

typedef struct Pt2 Pt2;
struct Pt2
{
	long double	x, y;
};

static int
cliphalf(Pt2 *in, int n, Pt2 *out, int axis, long double lim, int keepless)
{
	Pt2 a, b, p;
	long double ac, bc, t;
	int i, m, ain, bin;

	m = 0;
	for(i=0; i<n; i++){
		a = in[i];
		b = in[(i+1)%n];
		ac = axis ? a.y : a.x;
		bc = axis ? b.y : b.x;
		ain = keepless ? ac <= lim : ac >= lim;
		bin = keepless ? bc <= lim : bc >= lim;
		if(ain)
			out[m++] = a;
		if(ain != bin){
			t = (lim - ac)/(bc - ac);
			if(axis){
				p.y = lim;
				p.x = a.x + (b.x - a.x)*t;
			}else{
				p.x = lim;
				p.y = a.y + (b.y - a.y)*t;
			}
			/* to the GPU's 1/256 pixel grid */
			p.x = roundl(p.x*16)/16;
			p.y = roundl(p.y*16)/16;
			out[m++] = p;
		}
	}
	return m;
}

/* one triangle into g; returns the number of vertices */
static int
tri(Map *m, Vertex *v, u32int mode, Gv *g)
{
	vlong x[3], y[3], o, cx, cy, lim;
	double c[3][4], q[3], u[3], vv[3], dc[4];
	long double lam[3], A, lc[4], lq, lu, lv, lz;
	Pt2 a[16], b[16];
	u32int qmax;
	int i, j, k, n, bu, bv, front, cull, inside;
	vlong eu, ev;

	o = ((vlong)v[1].xy.x - v[0].xy.x)*((vlong)v[2].xy.y - v[0].xy.y)
		- ((vlong)v[1].xy.y - v[0].xy.y)*((vlong)v[2].xy.x - v[0].xy.x);
	if(o == 0)
		return 0;
	front = (mode&Tcw) ? o > 0 : o < 0;
	cull = mode&Cullmask;
	if((cull == Noback && !front) || (cull == Nofront && front))
		return 0;

	qmax = v[0].q;
	if(v[1].q > qmax)
		qmax = v[1].q;
	if(v[2].q > qmax)
		qmax = v[2].q;
	bu = v[0].uv.x >> 16;
	bv = v[0].uv.y >> 16;
	eu = bu;
	ev = bv;
	if(m->fast){
		/* the texel base in the texture, wrapped: float keeps its fraction */
		eu += m->bx;
		ev += m->by;
		if(m->repl){
			eu = (eu % m->tw + m->tw) % m->tw;
			ev = (ev % m->th + m->th) % m->th;
		}
	}
	cx = 16*(vlong)(m->vx + m->v/2);
	cy = 16*(vlong)(m->vy + m->v/2);
	lim = 16*(vlong)(m->v/2 - 1);
	inside = 1;
	for(i=0; i<3; i++){
		x[i] = v[i].xy.x - m->ox;
		y[i] = v[i].xy.y - m->oy;
		if(x[i] - cx < -lim || x[i] - cx > lim || y[i] - cy < -lim || y[i] - cy > lim)
			inside = 0;
		for(j=0; j<4; j++)
			c[i][j] = v[i].c >> (24-8*j) & 0xFF;
		q[i] = (double)v[i].q / qmax;
		u[i] = ((vlong)v[i].uv.x - ((vlong)bu<<16)) / 65536.0;
		vv[i] = ((vlong)v[i].uv.y - ((vlong)bv<<16)) / 65536.0;
	}
	if(inside){
		for(i=0; i<3; i++)
			emit(m, &g[i], x[i], y[i], v[i].z, c[i], q[i], u[i], vv[i], eu, ev);
		return 3;
	}

	/* clip to the area and a pixel round it (§7.3) */
	for(i=0; i<3; i++){
		a[i].x = x[i];
		a[i].y = y[i];
	}
	n = cliphalf(a, 3, b, 0, 16*m->clip.min.x, 0);
	n = cliphalf(b, n, a, 0, 16*m->clip.max.x, 1);
	n = cliphalf(a, n, b, 1, 16*m->clip.min.y, 0);
	n = cliphalf(b, n, a, 1, 16*m->clip.max.y, 1);
	if(n < 3)
		return 0;
	A = o;
	for(j=0; j<n; j++){
		/* the new vertex's attributes, from its exact barycentrics; all linear on the screen */
		for(i=0; i<3; i++){
			int p, r;

			p = (i+1)%3;
			r = (i+2)%3;
			lam[i] = ((long double)(x[r] - x[p])*(a[j].y - y[p])
				- (long double)(y[r] - y[p])*(a[j].x - x[p])) / A;
		}
		lz = lq = lu = lv = 0;
		lc[0] = lc[1] = lc[2] = lc[3] = 0;
		for(i=0; i<3; i++){
			lz += lam[i]*v[i].z;
			lq += lam[i]*q[i];
			lu += lam[i]*q[i]*u[i];
			lv += lam[i]*q[i]*vv[i];
			for(k=0; k<4; k++)
				lc[k] += lam[i]*c[i][k];
		}
		for(k=0; k<4; k++)
			dc[k] = lc[k];
		emit(m, &g[3*n+j], a[j].x, a[j].y, lz, dc, lq, lu/lq, lv/lq, eu, ev);
	}
	/* a fan; the polygon's vertices were put after the 3(n-2) used */
	k = 0;
	for(j=1; j+1<n; j++){
		g[k++] = g[3*n];
		g[k++] = g[3*n+j];
		g[k++] = g[3*n+j+1];
	}
	return k;
}

/* the most vertices tri can write, scratch included */
enum
{
	Maxpoly	= 9,
	Maxgv	= 4*Maxpoly,
};

static void
setblend(int op, int alpha)
{
	GLenum s, d;

	/* Porter–Duff on premultiplied alpha, as memdraw composites (Q18) */
	switch(op){
	default:
	case Clear:	s = GL_ZERO; d = GL_ZERO; break;
	case DoutS:	s = GL_ZERO; d = GL_ONE_MINUS_SRC_ALPHA; break;
	case SoutD:	s = GL_ONE_MINUS_DST_ALPHA; d = GL_ZERO; break;
	case SxorD:	s = GL_ONE_MINUS_DST_ALPHA; d = GL_ONE_MINUS_SRC_ALPHA; break;
	case DinS:	s = GL_ZERO; d = GL_SRC_ALPHA; break;
	case D:	s = GL_ZERO; d = GL_ONE; break;
	case DatopS:	s = GL_ONE_MINUS_DST_ALPHA; d = GL_SRC_ALPHA; break;
	case DoverS:	s = GL_ONE_MINUS_DST_ALPHA; d = GL_ONE; break;
	case SinD:	s = GL_DST_ALPHA; d = GL_ZERO; break;
	case SatopD:	s = GL_DST_ALPHA; d = GL_ONE_MINUS_SRC_ALPHA; break;
	case S:	s = GL_ONE; d = GL_ZERO; break;
	case SoverD:	s = GL_ONE; d = GL_ONE_MINUS_SRC_ALPHA; break;
	}
	if(!alpha){
		/* no alpha channel: alpha is 255 */
		if(s == GL_DST_ALPHA)
			s = GL_ONE;
		else if(s == GL_ONE_MINUS_DST_ALPHA)
			s = GL_ZERO;
	}
	glEnable(GL_BLEND);
	glBlendEquation(GL_FUNC_ADD);
	glBlendFunc(s, d);
}

static GLenum zfunc[8] = {
	GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL, GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS,
};

/* the texels the call can sample, in src's coordinates, before wrapping */
static Rectangle
reach(Memtriparam *p)
{
	vlong u0, u1, v0, v1;
	int i;

	u0 = v0 = 1LL<<40;
	u1 = v1 = -(1LL<<40);
	for(i=0; i<p->n; i++){
		if(p->v[i].uv.x < u0) u0 = p->v[i].uv.x;
		if(p->v[i].uv.x > u1) u1 = p->v[i].uv.x;
		if(p->v[i].uv.y < v0) v0 = p->v[i].uv.y;
		if(p->v[i].uv.y > v1) v1 = p->v[i].uv.y;
	}
	return Rect(p->sp.x + (u0>>16) - 2, p->sp.y + (v0>>16) - 2,
		p->sp.x + (u1>>16) + 3, p->sp.y + (v1>>16) + 3);
}

/*
 * Whether src can go through the GPU's sampler (§5.3), the fast path:
 * its own texture covers src->r, and clipr cuts nothing the sampler
 * would not: replicated, a clipr holding every point the call reaches
 * (REPEAT); else a clipr holding src->r, a transparent border beyond
 * (CLAMP_TO_BORDER), and an alpha channel, since the swizzle that
 * makes a missing alpha 1 would make the border opaque. Otherwise the
 * shader samples by hand, exactly.
 */
static int
fastsrc(Memtriparam *p)
{
	Memimage *s;
	GLenum f, t;
	Gimg *g;
	int alpha;

	s = p->src;
	if(nosampler || ((p->mode&Tsmooth) && !samplersmooth))
		return 0;
	if(!pixfmt(s->chan, &f, &t, &alpha) || (g = gimg(s, -1)) == nil || !eqrect(g->r, s->r))
		return 0;
	if(s->flags&Frepl)
		return rectinrect(reach(p), s->clipr);
	return (alpha || escopying) && rectinrect(s->r, s->clipr);
}

/*
 * The texture to sample src from, bound: src's own if GL takes its
 * format, else the texels the call can read, converted by memdraw:
 * all of src->r if replicated, else src->r ∩ clipr near the u, v of
 * the vertices (u, v inside a triangle lie between its vertices', and
 * bilinear reaches a texel further).
 */
static int
srcbind(Memtriparam *p, Rectangle *tr, int *alpha)
{
	Memimage *s, *tmp;
	Rectangle r, sc;
	GLenum f = 0, t = 0;
	Gimg *g;

	s = p->src;
	if(pixfmt(s->chan, &f, &t, alpha) && (g = gimg(s, -1)) != nil){
		gpuready(g);
		glBindTexture(GL_TEXTURE_2D, g->tex);
		*tr = g->r;
		return 1;
	}
	if(s->flags&Frepl)
		r = s->r;
	else{
		r = reach(p);
		if(!rectclip(&r, s->r) || !rectclip(&r, s->clipr))
			r = Rect(0, 0, 0, 0);
	}
	*tr = r;
	if(Dx(r) > maxtex || Dy(r) > maxtex)
		return 0;
	if(Dx(r) > sw || Dy(r) > sh){
		if(stex)
			glDeleteTextures(1, &stex);
		sw = roundup(Dx(r) > sw ? Dx(r) : sw);
		sh = roundup(Dy(r) > sh ? Dy(r) : sh);
		if(sw > maxtex) sw = maxtex;
		if(sh > maxtex) sh = maxtex;
		stex = newtex(GL_RGBA8, sw, sh, GL_RGBA, GL_UNSIGNED_BYTE);
	}
	glBindTexture(GL_TEXTURE_2D, stex);
	*alpha = 1;
	if(Dx(r) == 0 || Dy(r) == 0)
		return 1;
	tmp = allocmemimage(r, ARGB32);
	if(tmp == nil)
		return 0;
	/* all of r, even outside clipr: a replicated src wraps into r */
	sc = s->clipr;
	s->clipr = s->r;
	memimagedraw(tmp, r, s, r.min, memopaque, ZP, S);
	s->clipr = sc;
	pixfmt(tmp->chan, &f, &t, alpha);
	glBindTexture(GL_TEXTURE_2D, stex);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, tmp->width);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, Dx(r), Dy(r), f, t, byteaddr(tmp, r.min));
	freememimage(tmp);
	return 1;
}

static int
gldraw(Memtriparam *p)
{
	Memimage *dst, *zb, *src;
	Rectangle r, tr;
	Gimg *gd, *gz;
	GLuint fb;
	Prog *pg;
	static float zero4[4];
	Map m;
	GLenum f = 0, t = 0;
	int i, k, n, alpha, salpha, zi;

	dst = p->dst;
	zb = p->zbuf;
	src = p->src;
	r = p->r;
	if(!pixfmt(dst->chan, &f, &t, &alpha))
		return 0;
	if(src->data == dst->data)
		return 0;	/* read while drawn: memdraw's order */
	zi = -1;
	if(zb != nil && (zi = zindex(zb->chan)) < 0)
		return 0;
	if((gd = gimg(dst, -1)) == nil)
		return 0;
	if(Dx(r) + 4 > vmax || Dy(r) + 4 > vmax)
		return 0;	/* the area and a pixel round it in the viewport */
	gz = nil;
	if(zb != nil){
		/* the depth of dst's texel (x, y) must be the depth texture's (x, y) */
		if((gz = gimg(zb, zi)) == nil)
			return 0;
		if(!eqpt(subpt(gd->r.min, dst->r.min), subpt(gz->r.min, zb->r.min)))
			return 0;
		if(!rectinrect(rectaddpt(r, subpt(zb->r.min, dst->r.min)), gz->r))
			return 0;
	}

	/* vertices, culled and clipped, from the texture's origin */
	m.ox = 16*(vlong)gd->r.min.x;
	m.oy = 16*(vlong)gd->r.min.y;
	m.clip = insetrect(rectsubpt(r, gd->r.min), -1);
	m.v = vmax;
	m.vx = (m.clip.min.x + m.clip.max.x)/2 - m.v/2;
	m.vy = (m.clip.min.y + m.clip.max.y)/2 - m.v/2;
	m.fast = fastsrc(p);
	if(es && !m.fast)
		return 0;	/* GLES 2 has the sampler path alone */
	m.repl = (src->flags&Frepl) != 0;
	m.bx = p->sp.x - src->r.min.x;
	m.by = p->sp.y - src->r.min.y;
	m.tw = Dx(src->r);
	m.th = Dy(src->r);
	if(ngv < (p->n/3)*Maxgv){
		ngv = (p->n/3)*Maxgv;
		free(gv);
		gv = malloc(ngv*sizeof gv[0]);
		if(gv == nil){
			ngv = 0;
			return 0;
		}
	}
	n = 0;
	for(i=0; i+3<=p->n; i+=3)
		n += tri(&m, &p->v[i], p->mode, &gv[n]);
	if(n == 0)
		return 1;	/* nothing to draw */

	glActiveTexture(GL_TEXTURE0);
	/* before src is bound: loading binds the texture loaded */
	gpuready(gd);
	if(gz != nil)
		gpuready(gz);
	salpha = 1;
	if(!srcbind(p, &tr, &salpha))
		return 0;
	if(!es)	/* GLES 2: the shader's noalpha */
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, salpha ? GL_ALPHA : GL_ONE);
	if(m.fast){
		k = (p->mode&Tsmooth) ? GL_LINEAR : GL_NEAREST;
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, k);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, k);
		k = m.repl ? GL_REPEAT : GL_CLAMP_TO_BORDER;
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, k);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, k);
		glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, zero4);
	}
	if((fb = pairfbo(gd, gz)) == 0)
		return 0;
	glBindFramebuffer(GL_FRAMEBUFFER, fb);
	if(!es)
		glDrawBuffer(GL_COLOR_ATTACHMENT0);

	pg = m.fast ? &progsampler : &progs[(src->flags&Frepl) != 0][(p->mode&Tsmooth) != 0];
	glUseProgram(pg->p);
	glUniform2f(pg->tsize, m.tw, m.th);
	glUniform1i(pg->tex, 0);
	glUniform2i(pg->sp, p->sp.x, p->sp.y);
	glUniform4i(pg->clip, src->clipr.min.x, src->clipr.min.y, src->clipr.max.x, src->clipr.max.y);
	glUniform4i(pg->sr, src->r.min.x, src->r.min.y, src->r.max.x, src->r.max.y);
	glUniform4i(pg->tr, tr.min.x, tr.min.y, tr.max.x, tr.max.y);
	glUniform1i(pg->zdisc, p->op == SoverD);
	if(pg->noalpha >= 0)
		glUniform1i(pg->noalpha, !salpha);

	glViewport(m.vx, m.vy, m.v, m.v);
	glScissor(r.min.x - gd->r.min.x, r.min.y - gd->r.min.y, Dx(r), Dy(r));
	setblend(p->op, alpha);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, alpha ? GL_TRUE : GL_FALSE);
	if(zb != nil){
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(zfunc[p->mode&Zfuncmask]);
		glDepthMask((p->mode&Zwrite) ? GL_TRUE : GL_FALSE);
	}else
		glDisable(GL_DEPTH_TEST);

	if(!es)	/* GLES 2: the attributes set once, no vertex array object */
		glBindVertexArray(vao);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, n*sizeof gv[0], gv, GL_STREAM_DRAW);
	glDrawArrays(GL_TRIANGLES, 0, n);
	if((k = glGetError()) != GL_NO_ERROR){
		fprint(2, "devdraw: gl error %#x: triangles by memdraw from now on\n", k);
		on = gltest.on = 0;
		return 0;
	}
	gpuwrote(gd, r);
	if(gz != nil && (p->mode&Zwrite))
		gpuwrote(gz, rectaddpt(r, subpt(zb->r.min, dst->r.min)));
	return 1;
}

/*
 * GLES 2's copy: r of dst from src at sp, as a quad of two triangles
 * through gldraw: vertices on r's corners, u, v from 0 at r.min, so
 * each pixel's centre samples the texel it copies, nearest. Within
 * src->r and clipr already (drawclip), so fastsrc need not ask for
 * an alpha channel to make the border transparent (escopying).
 */

static int
escopy(Memimage *dst, Memimage *src, Rectangle r, Point sp)
{
	Memtriparam p;
	Vertex v[6];
	static int c[6][2] = { 0,0, 1,0, 1,1, 0,0, 1,1, 0,1 };
	int i, ok;

	memset(v, 0, sizeof v);
	for(i=0; i<6; i++){
		v[i].xy.x = 16*(c[i][0] ? r.max.x : r.min.x);
		v[i].xy.y = 16*(c[i][1] ? r.max.y : r.min.y);
		v[i].uv.x = (c[i][0] ? Dx(r) : 0) << 16;
		v[i].uv.y = (c[i][1] ? Dy(r) : 0) << 16;
		v[i].c = 0xFFFFFFFF;
		v[i].q = 1;
	}
	memset(&p, 0, sizeof p);
	p.dst = dst;
	p.src = src;
	p.zbuf = nil;
	p.sp = sp;
	p.v = v;
	p.n = 6;
	p.mode = 0;
	p.op = S;
	p.r = r;
	escopying = 1;
	ok = gldraw(&p);
	escopying = 0;
	return ok;
}

/*
 * A copy from one image on the GPU to another, as memdraw's S, or
 * SoverD of an opaque src: a frame drawn offscreen copied to the
 * window, without crossing to the CPU when the window's buffer is
 * GL's too.
 */
static int
hwcopy(Memdrawparam *par, Gimg *g)
{
	Memimage *dst, *src;
	Gimg *gs;
	Rectangle r, sr;
	GLenum f = 0, t = 0;
	int dalpha, salpha, m;

	dst = par->dst;
	src = par->src;
	m = Simplemask|Fullmask;
	if((par->state&(m|Replsrc)) != m || src->data == dst->data)
		return 0;
	if((gs = src->data->hw) == nil || gs->kind != -1 || !samelayout(gs, src))
		return 0;
	if(!pixfmt(dst->chan, &f, &t, &dalpha) || !pixfmt(src->chan, &f, &t, &salpha))
		return 0;
	if(!(par->op == S || (par->op == SoverD && !salpha)) || (dalpha && !salpha))
		return 0;	/* a blend, or alpha the texture does not hold */
	r = par->r;
	sr = par->sr;
	if(Dx(sr) != Dx(r) || Dy(sr) != Dy(r))
		return 0;
	acq();
	gpuready(gs);
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);
	else
		gpuready(g);
	if(es){
		/* no glBlitFramebuffer: two triangles, src nearest, white */
		if(!escopy(dst, src, r, sr.min)){
			rel();
			return 0;
		}
		if(g->win != nil){
			glFlush();
			glpending = 1;
		}
		rel();
		return 1;
	}
	r = rectsubpt(r, g->r.min);
	sr = rectsubpt(sr, gs->r.min);
	glBindFramebuffer(GL_READ_FRAMEBUFFER, gs->fbo);
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->fbo);
	glDisable(GL_SCISSOR_TEST);
	glBlitFramebuffer(sr.min.x, sr.min.y, sr.max.x, sr.max.y,
		r.min.x, r.min.y, r.max.x, r.max.y, GL_COLOR_BUFFER_BIT, GL_NEAREST);
	glEnable(GL_SCISSOR_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if(g->win != nil){
		glFlush();
		glpending = 1;
	}
	rel();
	gpuwrote(g, par->r);
	return 1;
}

/*
 * GLES 2 has no glClearTexSubImage: clears are glClear, scissored.
 * The float that clears depth to given bits depends on how the driver
 * converts it, so it is found by trying, on a 1×1 texture, and kept.
 */
typedef struct Zclr Zclr;
struct Zclr
{
	int	kind;
	u32int	bits;
	float	f;
};
static Zclr	zclr[8];
static int	nzclr;

static float
zclearf(int kind, u32int bits)
{
	static GLuint tex[2], fb[2];
	Zclr *z;
	double t;
	float f, c;
	u32int got;
	ushort h;
	int i, k;

	for(z=zclr; z<zclr+nzclr; z++)
		if(z->kind == kind && z->bits == bits)
			return z->f;
	t = kind == 0 ? bits/65535.0 : bits/16777215.0;
	f = t;
	if(fb[kind] == 0){
		tex[kind] = kind == 0 ? newtex(GL_DEPTH_COMPONENT, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT)
			: newtex(GL_DEPTH_STENCIL, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8);
		glGenFramebuffers(1, &fb[kind]);
		glBindFramebuffer(GL_FRAMEBUFFER, fb[kind]);
		attachz(tex[kind], kind);
	}
	glBindFramebuffer(GL_FRAMEBUFFER, fb[kind]);
	glDisable(GL_SCISSOR_TEST);
	glDepthMask(GL_TRUE);
	glPixelStorei(GL_PACK_ALIGNMENT, 2);
	glPixelStorei(GL_PACK_ROW_LENGTH, 0);
	c = t;
	for(i=0; i<9; i++){
		/* f, then the floats next to it, out to 4 either side */
		c = f;
		for(k=0; k<(i+1)/2; k++)
			c = nextafterf(c, i&1 ? 2.0f : -1.0f);
		if(c < 0 || c > 1)
			continue;
		glClearDepthf(c);
		glClear(GL_DEPTH_BUFFER_BIT);
		if(kind == 0){
			glReadPixels(0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &h);
			got = h;
		}else{
			glReadPixels(0, 0, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &got);
			got >>= 8;
		}
		if(got == bits)
			break;
	}
	glEnable(GL_SCISSOR_TEST);
	if(i == 9)
		c = f;	/* none: the nearest */
	z = &zclr[nzclr < nelem(zclr) ? nzclr++ : 0];
	z->kind = kind;
	z->bits = bits;
	z->f = c;
	return c;
}

/* GLES 2: r of g set to pixel value v, as memdraw lays it out */
static void
esclear(Gimg *g, Rectangle r, u32int v)
{
	Rectangle q;
	uchar b[4];
	int i;

	q = rectsubpt(r, g->r.min);
	glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
	glScissor(q.min.x, q.min.y, Dx(q), Dy(q));
	switch(g->kind){
	case -1:
		/* the bytes in memory, as the texture holds them (pixfmt, pixswap) */
		for(i=0; i<4; i++)
			b[i] = v >> 8*(pixswap(g->chan) ? 3-i : i);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		if(g->chan == ARGB32 || g->chan == XRGB32)	/* BGRA */
			glClearColor(b[2]/255.0, b[1]/255.0, b[0]/255.0, b[3]/255.0);
		else	/* RGBA */
			glClearColor(b[0]/255.0, b[1]/255.0, b[2]/255.0, b[3]/255.0);
		glClear(GL_COLOR_BUFFER_BIT);
		break;
	case 0:
		glClearDepthf(zclearf(0, v & 0xFFFF));
		glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
		glDepthMask(GL_TRUE);
		glClear(GL_DEPTH_BUFFER_BIT);
		break;
	case 1:
		glClearDepthf(zclearf(1, v >> 8));
		glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
		glDepthMask(GL_TRUE);
		glStencilMask(0xFF);
		glClearStencil(v & 0xFF);
		glClear(GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
		break;
	}
}

/*
 * hwdraw: an opaque colour over an image on the GPU (memoptdraw's
 * memset of sdval) is a clear there, so the image need not come back
 * to the CPU. Fullsrc, so that x11's xdraw fills the X pixmap too.
 * And copies between images on the GPU (hwcopy).
 */
/*
 * Lines, polys and small fills (§8.2 point 4, tolerance tier "within
 * one pixel"): a convex poly of one value that hides what is under it
 * (S, or SoverD with an opaque src) is the same drawn once or many
 * times, so those of one dst, value and clipping wait in one batch of
 * triangles, drawn in one draw (pflush) when anything else is done
 * with GL or the CPU's copy (acq, glsync, winfinish). The GPU decides
 * coverage at pixel centres, as fillpoly does, but with fewer bits
 * below the pixel and without fillpoly's rule that keeps a thin line
 * a pixel on every row: pixels on edges may differ. Disc ends and
 * fills (rectangles) are exact. Concave polys are left to memdraw.
 */
enum { Pmax = 3*4096 };	/* vertices a batch */

static struct
{
	Gimg	*g;
	int	dalpha;
	u32int	rgba;
	Rectangle	clip;	/* dst->clipr when they came */
	Rectangle	bb;	/* what they cover */
	Gv	*v;
	int	n;
	int	busy;	/* in pflush */
} pb;

static int	nobatch;	/* $devdrawglpoly=0: memdraw draws them */

static int
pending(void)
{
	return pb.n > 0 && !pb.busy;
}

static int
pendingon(Gimg *g)
{
	return pending() && pb.g == g;
}

static void
pflush(void)
{
	Gimg *g;
	Dprog *d;
	Rectangle rr;
	u32int c;
	GLenum k;

	if(!pending())
		return;
	pb.busy = 1;
	acq();
	g = pb.g;
	gpuready(g);
	glBindFramebuffer(GL_FRAMEBUFFER, g->fbo);
	if(!es)
		glDrawBuffer(GL_COLOR_ATTACHMENT0);
	d = &dprog;
	glUseProgram(d->p);
	glActiveTexture(GL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D, 0);
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, 0);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glUniform1f(d->dread, 0);
	glUniform1f(d->dalpha, pb.dalpha);
	glUniform2f(d->dmin, g->r.min.x, g->r.min.y);
	glUniform1f(d->op, S);
	glUniform1f(d->smode, 0);
	c = pb.rgba;
	glUniform4f(d->scol, c>>24, (c>>16)&0xFF, (c>>8)&0xFF, c&0xFF);
	glUniform1f(d->mmode, 0);
	glUniform1f(d->mval, 255);
	rr = rectsubpt(pb.clip, g->r.min);
	glViewport(0, 0, Dx(g->r), Dy(g->r));
	glScissor(rr.min.x, rr.min.y, Dx(rr), Dy(rr));
	glDisable(GL_BLEND);
	glDisable(GL_DEPTH_TEST);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, pb.dalpha ? GL_TRUE : GL_FALSE);
	if(!es)
		glBindVertexArray(vao);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, pb.n*sizeof(Gv), pb.v, GL_STREAM_DRAW);
	glDrawArrays(GL_TRIANGLES, 0, pb.n);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if((k = glGetError()) != GL_NO_ERROR)
		fprint(2, "devdraw: gl error %#x drawing lines and polys\n", k);
	if(g->win != nil){
		glFlush();
		glpending = 1;
	}
	gpuwrote(g, pb.bb);
	pb.n = 0;
	pb.g = nil;
	rel();
	pb.busy = 0;
}

/*
 * Ready to take n more vertices of value rgba (memdraw's, of src) for
 * dst: 0 when it cannot (memdraw draws it). Another dst, value or
 * clipping first draws those waiting.
 */
static Gimg*
pbatch(Memimage *dst, Memimage *src, int op, int n)
{
	Gimg *g;
	GLenum f = 0, t = 0;
	u32int rgba;
	int alpha;

	if(!on || nobatch || nohwgen || dprog.p == 0)
		return nil;
	g = dst->data->hw;
	if(g == nil || g->kind != -1 || !samelayout(g, dst) || !pixfmt(dst->chan, &f, &t, &alpha))
		return nil;
	if(!(src->flags&Frepl) || Dx(src->r) != 1 || Dy(src->r) != 1 || src->data == dst->data)
		return nil;
	if(Dx(dst->clipr) > vmax || Dy(dst->clipr) > vmax || !rectinrect(dst->clipr, g->r))
		return nil;
	memsync(src, src->r, Mread);
	rgba = _imgtorgba(src, pixelbits(src, src->r.min));
	if(op != S && !(op == SoverD && (rgba&0xFF) == 0xFF))
		return nil;
	if(n > Pmax)
		return nil;
	if(pb.n > 0 && (pb.g != g || pb.rgba != rgba || !eqrect(pb.clip, dst->clipr) || pb.n+n > Pmax))
		pflush();
	if(pb.v == nil && (pb.v = mallocz(Pmax*sizeof(Gv), 1)) == nil)
		return nil;
	if(pb.n == 0){
		pb.g = g;
		pb.dalpha = alpha;
		pb.rgba = rgba;
		pb.clip = dst->clipr;
		pb.bb = Rect(0, 0, 0, 0);
	}
	return g;
}

/* a vertex at x, y in dst's coordinates, pixels (centres at +0.5) */
static void
pvert(Gimg *g, double x, double y)
{
	Gv *v;

	v = &pb.v[pb.n++];
	v->pos[0] = 2*(x - g->r.min.x)/Dx(g->r) - 1;
	v->pos[1] = 2*(y - g->r.min.y)/Dy(g->r) - 1;
	v->pos[2] = 0;
	v->pos[3] = 1;
}

static void
pcover(Rectangle r)
{
	if(!rectclip(&r, pb.clip))
		return;
	if(rempty(pb.bb))
		pb.bb = r;
	else
		combinerect(&pb.bb, r);
}

static void
prect(Gimg *g, Rectangle r)
{
	pvert(g, r.min.x, r.min.y);
	pvert(g, r.max.x, r.min.y);
	pvert(g, r.min.x, r.max.y);
	pvert(g, r.max.x, r.min.y);
	pvert(g, r.max.x, r.max.y);
	pvert(g, r.min.x, r.max.y);
	pcover(r);
}

/* memfillpolyhook: a convex poly, as a fan */
static int
glfillpoly(Memimage *dst, Point *vert, int nvert, int wind, Memimage *src, int fixshift, int op)
{
	Gimg *g;
	vlong cr;
	int i, sign, s1;
	double f;
	Point a, b, c;
	Rectangle bb;

	USED(wind);
	if(nvert < 3)
		return 0;
	/* convex: every turn the same way (ignoring straight ones) */
	sign = 0;
	for(i=0; i<nvert; i++){
		a = vert[i];
		b = vert[(i+1)%nvert];
		c = vert[(i+2)%nvert];
		cr = (vlong)(b.x-a.x)*(c.y-b.y) - (vlong)(b.y-a.y)*(c.x-b.x);
		if(cr == 0)
			continue;
		s1 = cr > 0 ? 1 : -1;
		if(sign == 0)
			sign = s1;
		else if(s1 != sign)
			return 0;
	}
	if(sign == 0)
		return 0;	/* no area: memdraw's detail may still draw pixels */
	/*
	 * simple too: it turns once, not round and round as a star does;
	 * then going round it x changes direction twice
	 */
	{
		int d, d0, nch;

		d0 = 0;
		nch = 0;
		for(i=0; i<=nvert; i++){
			d = vert[(i+1)%nvert].x - vert[i%nvert].x;
			d = d > 0 ? 1 : d < 0 ? -1 : 0;
			if(d == 0)
				continue;
			if(d0 != 0 && d != d0)
				nch++;
			d0 = d;
		}
		if(nch > 2)	/* the first edge again closes the loop */
			return 0;
	}
	if((g = pbatch(dst, src, op, 3*(nvert-2))) == nil)
		return 0;
	f = 1.0/(1<<fixshift);
	bb = Rect(vert[0].x, vert[0].y, vert[0].x, vert[0].y);
	for(i=1; i+1<nvert; i++){
		pvert(g, vert[0].x*f, vert[0].y*f);
		pvert(g, vert[i].x*f, vert[i].y*f);
		pvert(g, vert[i+1].x*f, vert[i+1].y*f);
	}
	for(i=0; i<nvert; i++){
		if(vert[i].x < bb.min.x) bb.min.x = vert[i].x;
		if(vert[i].y < bb.min.y) bb.min.y = vert[i].y;
		if(vert[i].x > bb.max.x) bb.max.x = vert[i].x;
		if(vert[i].y > bb.max.y) bb.max.y = vert[i].y;
	}
	bb.min.x >>= fixshift;
	bb.min.y >>= fixshift;
	bb.max.x = (bb.max.x >> fixshift) + 1;
	bb.max.y = (bb.max.y >> fixshift) + 1;
	pcover(bb);
	return 1;
}

/* memdischook: a line's disc end, the brush's rows of set pixels (exact) */
static int
gldisc(Memimage *dst, Rectangle r, Memimage *brush, Memimage *src, int op)
{
	Gimg *g;
	uchar *b;
	int x, y, x0, n;

	if(op != SoverD || brush->depth != 1)
		return 0;	/* under S the brush's clear pixels are zeroed */
	n = 0;
	for(y=0; y<Dy(r); y++){
		b = byteaddr(brush, Pt(0, y));
		for(x=0; x<Dx(r); x++)
			if((b[x>>3]>>(7-(x&7)) & 1) && (x == 0 || !(b[(x-1)>>3]>>(7-((x-1)&7)) & 1)))
				n++;
	}
	if((g = pbatch(dst, src, op, 6*n)) == nil)
		return 0;
	for(y=0; y<Dy(r); y++){
		b = byteaddr(brush, Pt(0, y));
		x0 = -1;
		for(x=0; x<=Dx(r); x++){
			if(x < Dx(r) && (b[x>>3]>>(7-(x&7)) & 1)){
				if(x0 < 0)
					x0 = x;
			}else if(x0 >= 0){
				prect(g, Rect(r.min.x+x0, r.min.y+y, r.min.x+x, r.min.y+y+1));
				x0 = -1;
			}
		}
	}
	return 1;
}

int
hwdraw(Memdrawparam *par)
{
	Memimage *dst;
	Gimg *g;
	Rectangle r;
	u32int v;
	GLenum f = 0, t = 0;
	int alpha, m;

	dst = par->dst;
	if(!on)
		return 0;
	g = dst->data->hw;
	if(g == nil && par->src->data->hw != nil && !nowin && glcanbindwin() && glwinbuf(dst) != 0){
		/* a window's buffer, about to get a frame drawn on the GPU */
		acq();
		g = gimg(dst, -1);
		rel();
	}
	if(g == nil || g->kind != -1 || !samelayout(g, dst))
		return 0;
	if(hwcopy(par, g))
		return 1;
	m = Simplesrc|Fullsrc|Simplemask|Fullmask;
	if((par->state&m) != m || (par->op != S && par->op != SoverD))
		return hwgen(par, g);
	if((cleartex == nil && !es) || g->win != nil)
		return 0;	/* x11's xdraw fills a window's pixmap itself */
	r = par->r;
	if(Dx(r)*Dy(r) < hwgenmin && !rectinrect(g->cpudirty, r)){
		/* a span of a line or poly, or another small fill: batched */
		if(pbatch(dst, par->src, par->op, 6) != nil){
			prect(g, r);
			return 1;
		}
		return 0;
	}
	pixfmt(dst->chan, &f, &t, &alpha);
	acq();
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);	/* all of it painted over */
	else
		gpuready(g);
	v = par->sdval;
	if(es)
		esclear(g, r, v);
	else
		cleartex(g->tex, 0, r.min.x - g->r.min.x, r.min.y - g->r.min.y, 0, Dx(r), Dy(r), 1, f, t, &v);
	rel();
	gpuwrote(g, r);
	return 1;
}

/*
 * The texture to sample m from, for hwgen: colour (*mode 1, its alpha
 * as a mask) or a mask's grey (2). Within its texture: what drawclip
 * left of r, or, replicated, the rectangle it reaches within clipr.
 */
static Gimg*
sampled(Memimage *m, Rectangle q, int *mode)
{
	Gimg *g;
	GLenum f, t;
	int a;

	if(m->flags&Frepl){
		if(!rectinrect(q, m->clipr))
			return nil;
	}
	if(pixfmt(m->chan, &f, &t, &a)){
		*mode = 1;
		g = gimg(m, -1);
	}else{
		*mode = 2;
		g = gimg(m, Kgrey);
	}
	if(g == nil || !samelayout(g, m) || g->win != nil)
		return nil;
	return g;
}

/* a texture of at least w×h for a copy of dst's pixels; a = dst has alpha */
static GLuint
dcopytex(int a, int w, int h)
{
	if(dcopy[a] != 0 && dcw[a] >= w && dch[a] >= h)
		return dcopy[a];
	if(dcopy[a] != 0)
		glDeleteTextures(1, &dcopy[a]);
	if(w < dcw[a])
		w = dcw[a];
	if(h < dch[a])
		h = dch[a];
	w = roundup(w);
	h = roundup(h);
	if(es)	/* GLES 2 copies only to components the framebuffer has: without alpha, RGB */
		dcopy[a] = newtex(a ? GL_RGBA : GL_RGB, w, h, a ? GL_RGBA : GL_RGB, GL_UNSIGNED_BYTE);
	else
		dcopy[a] = newtex(GL_RGBA8, w, h, GL_RGBA, GL_UNSIGNED_BYTE);
	dcw[a] = w;
	dch[a] = h;
	return dcopy[a];
}

static void
nearest(GLuint tex, int alpha)
{
	glBindTexture(GL_TEXTURE_2D, tex);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	if(!es && alpha)
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ALPHA);
}

/*
 * Any 'd' to an image on the GPU (§8.2): src and mask as textures, or
 * values when 1×1 replicated; dst copied first where the op reads it.
 * Exactly memdraw's arithmetic (dfs). Not when src or mask is dst
 * itself, or of a format GL does not hold (masks: GREY1 to GREY8, or
 * a colour format's alpha).
 */
static int
hwgen1(Memdrawparam *par, Gimg *gd)
{
	Memimage *dst, *src, *mask;
	Gimg *gs, *gm;
	Rectangle r, rr;
	Dprog *g;
	GLuint dt;
	GLenum f = 0, t = 0;
	Gv q[4];
	u32int c;
	int dalpha, salpha, smode, mmode, dread, op, i, k, mv;

	dst = par->dst;
	src = par->src;
	mask = par->mask;
	r = par->r;
	op = par->op;
	if(nohwgen || dprog.p == 0 || !pixfmt(dst->chan, &f, &t, &dalpha))
		return 0;
	if(op == D)
		return 1;
	if(src->data == dst->data || mask->data == dst->data)
		return 0;	/* read while drawn */
	if(Dx(r)*Dy(r) < hwgenmin)
		return 0;
	if(Dx(r) > vmax || Dy(r) > vmax)
		return 0;

	gs = nil;
	salpha = 1;
	if(par->state&Simplesrc)
		smode = 0;
	else{
		if((gs = sampled(src, par->sr, &smode)) == nil || smode != 1)
			return 0;
		pixfmt(src->chan, &f, &t, &salpha);
	}
	gm = nil;
	mv = 255;
	if(par->state&Fullmask)
		mmode = 0;
	else if(par->state&Simplemask){
		/* memdraw's mask value: alpha, or grey where there is none */
		mmode = 0;
		if(mask->chan == GREY1 || mask->chan == GREY2 || mask->chan == GREY4 || mask->chan == GREY8)
			mv = par->mrgba >> 24;
		else if(pixfmt(mask->chan, &f, &t, &i) && i)
			mv = par->mrgba & 0xFF;
		else
			return 0;
	}else{
		if((gm = sampled(mask, par->mr, &mmode)) == nil)
			return 0;
		if(mmode == 1 && !(pixfmt(mask->chan, &f, &t, &i) && i))
			return 0;	/* a colour mask without alpha: memdraw makes grey of it */
	}
	pixfmt(dst->chan, &f, &t, &dalpha);
	dread = !(op == Clear || op == S || ((op == SinD || op == SoutD) && !dalpha));

	gpuready(gd);
	if(gs != nil)
		gpuready(gs);
	if(gm != nil)
		gpuready(gm);
	rr = rectsubpt(r, gd->r.min);
	glBindFramebuffer(GL_FRAMEBUFFER, gd->fbo);
	if(!es)
		glDrawBuffer(GL_COLOR_ATTACHMENT0);
	g = &dprog;
	glUseProgram(g->p);
	dt = 0;
	if(dread){
		glActiveTexture(GL_TEXTURE2);
		dt = dcopytex(dalpha, Dx(r), Dy(r));
		nearest(dt, 1);
		glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, rr.min.x, rr.min.y, Dx(r), Dy(r));
		glUniform1i(g->dtex, 2);
		glUniform2f(g->dorg, r.min.x, r.min.y);
		glUniform2f(g->dsize, dcw[dalpha], dch[dalpha]);
	}
	else{
		/* no texture bound that is drawn on: a feedback loop, even unread */
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, 0);
	}
	glUniform1f(g->dread, dread);
	glUniform1f(g->dalpha, dalpha);
	glUniform2f(g->dmin, gd->r.min.x, gd->r.min.y);
	glUniform1f(g->op, op);
	glUniform1f(g->smode, smode);
	if(gs == nil){
		c = par->srgba;
		glUniform4f(g->scol, c>>24, (c>>16)&0xFF, (c>>8)&0xFF, c&0xFF);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, 0);
	}else{
		glActiveTexture(GL_TEXTURE0);
		nearest(gs->tex, salpha);
		glUniform1i(g->stex, 0);
		glUniform1f(g->srepl, (src->flags&Frepl) != 0);
		glUniform1f(g->salpha, salpha);
		glUniform4f(g->sr, src->r.min.x, src->r.min.y, src->r.max.x, src->r.max.y);
		glUniform2f(g->sdelta, par->sr.min.x - r.min.x, par->sr.min.y - r.min.y);
		glUniform2f(g->sorg, gs->r.min.x, gs->r.min.y);
		glUniform2f(g->ssize, Dx(gs->r), Dy(gs->r));
	}
	glUniform1f(g->mmode, mmode);
	glUniform1f(g->mval, mv);
	if(gm != nil){
		glActiveTexture(GL_TEXTURE1);
		nearest(gm->tex, mmode == 1);
		glUniform1i(g->mtex, 1);
		glUniform1f(g->mrepl, (mask->flags&Frepl) != 0);
		glUniform4f(g->mr, mask->r.min.x, mask->r.min.y, mask->r.max.x, mask->r.max.y);
		glUniform2f(g->mdelta, par->mr.min.x - r.min.x, par->mr.min.y - r.min.y);
		glUniform2f(g->morg, gm->r.min.x, gm->r.min.y);
		glUniform2f(g->msize, Dx(gm->r), Dy(gm->r));
	}else{
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, 0);
	}
	glActiveTexture(GL_TEXTURE0);

	/* r's corners, through the vertex buffer of 'T' (its layout, pos alone read) */
	memset(q, 0, sizeof q);
	for(i=0; i<4; i++){
		q[i].pos[0] = 2.0*((i&1) ? rr.max.x : rr.min.x)/Dx(gd->r) - 1;
		q[i].pos[1] = 2.0*((i&2) ? rr.max.y : rr.min.y)/Dy(gd->r) - 1;
		q[i].pos[3] = 1;
	}
	glViewport(0, 0, Dx(gd->r), Dy(gd->r));
	glScissor(rr.min.x, rr.min.y, Dx(rr), Dy(rr));
	glDisable(GL_BLEND);
	glDisable(GL_DEPTH_TEST);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, dalpha ? GL_TRUE : GL_FALSE);
	if(!es)
		glBindVertexArray(vao);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, sizeof q, q, GL_STREAM_DRAW);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if((k = glGetError()) != GL_NO_ERROR){
		fprint(2, "devdraw: gl error %#x in 'd': memdraw draws them from now on\n", k);
		nohwgen = 1;
		return 0;
	}
	if(gd->win != nil){
		glFlush();
		glpending = 1;
	}
	gpuwrote(gd, r);
	return 1;
}

/* hwgen1 with GL's context held: gimg makes textures too */
static int
hwgen(Memdrawparam *par, Gimg *gd)
{
	int ok;

	/* refused before taking the context, which costs (spans of lines) */
	if(nohwgen || Dx(par->r)*Dy(par->r) < hwgenmin)
		return 0;
	acq();
	ok = hwgen1(par, gd);
	rel();
	return ok;
}

/* hwbufcopy: a depth buffer on the GPU cleared there, from a replicated 1×1 */
int
hwbufcopy(Memimage *dst, Rectangle r, Memimage *src, Point sp)
{
	Gimg *g;
	u32int v;
	ushort h;
	float fv, *fp;
	int x, y;

	USED(sp);
	if(!on || (cleartex == nil && !es) || (g = dst->data->hw) == nil || g->kind < 0 || !samelayout(g, dst))
		return 0;
	if(!(src->flags&Frepl) || Dx(src->r) != 1 || Dy(src->r) != 1 || src->data->hw != nil)
		return 0;
	v = pixelbits(src, src->r.min);
	acq();
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);
	else
		gpuready(g);
	x = r.min.x - g->r.min.x;
	y = r.min.y - g->r.min.y;
	switch(es ? -1 : g->kind){
	case -1:
		esclear(g, r, v);
		break;
	case 0:
		h = v;
		cleartex(g->tex, 0, x, y, 0, Dx(r), Dy(r), 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &h);
		break;
	case 1:
		cleartex(g->tex, 0, x, y, 0, Dx(r), Dy(r), 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &v);
		break;
	case 2:
		fv = v * (1.0/4294967296.0);
		cleartex(g->tex, 0, x, y, 0, Dx(r), Dy(r), 1, GL_DEPTH_COMPONENT, GL_FLOAT, &fv);
		/* agreed on nothing there: the read back writes every depth */
		for(; y<r.max.y - g->r.min.y; y++){
			fp = g->shadow + y*Dx(g->r) + x;
			for(x=0; x<Dx(r); x++)
				fp[x] = -1;
			x = r.min.x - g->r.min.x;
		}
		break;
	}
	rel();
	gpuwrote(g, r);
	return 1;
}

/*
 * The start-up test (§5.5): pairs of triangles sharing an edge, with
 * vertices on half pixels so that many centres lie on edges, must
 * cover each pixel once, as memdraw does; random triangles, one to a
 * tile, give each depth format its tier, from the worst difference
 * from memdraw's exact z (Q41).
 */
enum
{
	Tile	= 32,
	Ntile	= 8,	/* a side */
	Side	= Tile*Ntile,
	Nbq	= (Side/8)*(Side/8),
};

static uvlong	seed;

static u32int
rnd(void)
{
	seed ^= seed << 13;
	seed ^= seed >> 7;
	seed ^= seed << 17;
	return seed >> 16;
}

static Memimage*
mkimg(u32int chan, int byte)
{
	Memimage *m;
	int y;

	m = allocmemimage(Rect(0, 0, Side, Side), chan);
	if(m == nil)
		return nil;
	for(y=0; y<Side; y++)
		memset(byteaddr(m, Pt(0, y)), byte, Side*m->depth/8);
	return m;
}

static void
drawboth(int gl, Memimage *dst, Memimage *zb, Memimage *src, Vertex *v, int n, u32int mode)
{
	Memtriparam p;
	int exact;

	p.dst = dst;
	p.zbuf = zb;
	p.src = src;
	p.sp = ZP;
	p.v = v;
	p.n = n;
	p.mode = mode;
	p.op = S;
	if(memtriarea(dst, v, n, &p.r) == 0)
		return;
	if(gl){
		if(!gldraw(&p))
			on = 0;
		return;
	}
	exact = memtriexact;
	memtriexact = 1;
	_memtridraw(&p, p.r, subpt(zb != nil ? zb->r.min : dst->r.min, dst->r.min));
	memtriexact = exact;
}

static u32int
px(Memimage *m, int x, int y)
{
	uchar *p;
	u32int w;
	int k;

	memsync(m, m->r, Mread);
	p = byteaddr(m, Pt(x, y));
	w = 0;
	for(k=0; k<m->depth/8; k++)
		w |= (u32int)p[k] << 8*k;
	return w;
}

static vlong
area(Vertex *a, Vertex *b, Vertex *c)
{
	return ((vlong)b->xy.x - a->xy.x)*((vlong)c->xy.y - a->xy.y)
		- ((vlong)b->xy.y - a->xy.y)*((vlong)c->xy.x - a->xy.x);
}

static void
halfpix(Vertex *v, int t)
{
	memset(v, 0, sizeof *v);
	v->xy.x = 16*((t%Ntile)*Tile + 2) + 8*(rnd()%57);
	v->xy.y = 16*((t/Ntile)*Tile + 2) + 8*(rnd()%57);
	v->q = 1;
	v->c = ~0;
}

/* pixel x, y's centre lies on edge a-b (its ends included) */
static int
onseg(Vertex *a, Vertex *b, int x, int y)
{
	vlong px, py;

	px = 16*(vlong)x + 8;
	py = 16*(vlong)y + 8;
	if(((vlong)b->xy.x - a->xy.x)*(py - a->xy.y) != ((vlong)b->xy.y - a->xy.y)*(px - a->xy.x))
		return 0;
	return px >= (a->xy.x < b->xy.x ? a->xy.x : b->xy.x) && px <= (a->xy.x > b->xy.x ? a->xy.x : b->xy.x)
		&& py >= (a->xy.y < b->xy.y ? a->xy.y : b->xy.y) && py <= (a->xy.y > b->xy.y ? a->xy.y : b->xy.y);
}

/* ... on an edge of triangle v */
static int
onedge(Vertex *v, int x, int y)
{
	return onseg(&v[0], &v[1], x, y) || onseg(&v[1], &v[2], x, y) || onseg(&v[2], &v[0], x, y);
}

/* ... at a vertex of triangle v */
static int
atvertex(Vertex *v, int x, int y)
{
	int k;

	for(k=0; k<3; k++)
		if(v[k].xy.x == 16*x+8 && v[k].xy.y == 16*y+8)
			return 1;
	return 0;
}

static void
selftest(void)
{
	static int zchan[Nz] = { Z16, Z24X8, ZAUTO };
	static int zbits[Nz] = { 16, 24, 32 };
	static char *tiername[] = { "gold", "silver", "bronze", "iron" };
	Vertex t1[3*Ntile*Ntile], t2[3*Ntile*Ntile], *v;
	static Vertex bq[6*Nbq];	/* 8×8 quads */
	Memimage *src, *g1, *g2, *r1, *r2, *zr, *zg;
	double m[Ntile*Ntile], a, b, A, e, unit, bound, worst[Nz];
	int i, j, k, x, y, ncov, gap, tie, tier[Nz];
	u32int z, kz;

	seed = 88172645463325252ULL;
	src = allocmemimage(Rect(0, 0, 1, 1), RGBA32);
	g1 = mkimg(RGBA32, 0);
	g2 = mkimg(RGBA32, 0);
	r1 = mkimg(RGBA32, 0);
	r2 = mkimg(RGBA32, 0);
	zr = mkimg(ZAUTO, 0xFF);
	if(src == nil || g1 == nil || g2 == nil || r1 == nil || r2 == nil || zr == nil){
		on = 0;
		return;
	}
	src->flags |= Frepl;
	src->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
	memfillcolor(src, DWhite);

	/* coverage: t2 shares t1's edge 0-1, and lies on its other side */
	for(i=0; i<Ntile*Ntile; i++){
		v = &t1[3*i];
		do{
			for(k=0; k<3; k++)
				halfpix(&v[k], i);
		}while(area(&v[0], &v[1], &v[2]) == 0);
		t2[3*i] = v[1];
		t2[3*i+1] = v[0];
		do
			halfpix(&t2[3*i+2], i);
		while(area(&v[0], &v[1], &t2[3*i+2]) == 0
			|| (area(&v[0], &v[1], &t2[3*i+2]) > 0) == (area(&v[0], &v[1], &v[2]) > 0));
	}
	drawboth(1, g1, nil, src, t1, nelem(t1), 0);
	drawboth(1, g2, nil, src, t2, nelem(t2), 0);
	drawboth(0, r1, nil, src, t1, nelem(t1), 0);
	drawboth(0, r2, nil, src, t2, nelem(t2), 0);
	gap = tie = 0;
	for(y=0; y<Side; y++)
	for(x=0; x<Side; x++){
		int gn, rn;

		/*
		 * Another rule for centres on edges ("exactly one", §5.5,
		 * VC4's) may differ from memdraw's there, and where a vertex
		 * is on a centre even in how many of the two cover it; but
		 * never two, and on the shared edge between its ends, one.
		 */
		gn = (px(g1, x, y) != 0) + (px(g2, x, y) != 0);
		rn = (px(r1, x, y) != 0) + (px(r2, x, y) != 0);
		v = &t1[3*((y/Tile)*Ntile + x/Tile)];
		if(gn != rn){
			if(gn < 2 && (onedge(v, x, y) || onedge(&t2[v - t1], x, y))
			&& !(gn == 0 && onseg(&v[0], &v[1], x, y) && !atvertex(v, x, y)))
				tie++;
			else
				gap++;
		}else if((px(g1, x, y) != 0) != (px(r1, x, y) != 0))
			tie++;
	}
	gltest.coverage = gap ? 0 : tie ? 1 : 2;

	/* depth: any triangle in each tile, z anything or nearly flat */
	for(i=0; i<Ntile*Ntile; i++){
		v = &t1[3*i];
		do{
			z = rnd() << 16 ^ rnd();
			for(k=0; k<3; k++){
				memset(&v[k], 0, sizeof v[k]);
				v[k].xy.x = 16*(i%Ntile)*Tile + rnd()%(16*Tile);
				v[k].xy.y = 16*(i/Ntile)*Tile + rnd()%(16*Tile);
				v[k].z = i&1 ? rnd() << 16 ^ rnd() : z + rnd()%(1 << (8 + i%20));
				v[k].q = 1;
				v[k].c = ~0;
			}
			A = area(&v[0], &v[1], &v[2]);
		}while(A == 0);
		a = b = 0;
		for(k=0; k<3; k++){
			Vertex *p, *q;

			p = &v[(k+1)%3];
			q = &v[(k+2)%3];
			a += -((double)q->xy.y - p->xy.y)*16/A*v[k].z;
			b += ((double)q->xy.x - p->xy.x)*16/A*v[k].z;
		}
		m[i] = (fabs(a) > fabs(b) ? fabs(a) : fabs(b)) / 4294967296.0;
	}
	memfillcolor(r1, 0);
	drawboth(0, r1, zr, src, t1, nelem(t1), Zalways|Zwrite);
	ncov = 0;
	for(j=0; j<Nz && on; j++){
		zg = mkimg(zchan[j], j == 1 ? 0xFF : 0xFF);
		if(zg == nil){
			on = 0;
			break;
		}
		memfillcolor(g1, 0);
		drawboth(1, g1, zg, src, t1, nelem(t1), Zalways|Zwrite);
		worst[j] = 0;
		tier[j] = 0;
		gltest.npix[j] = 0;
		for(y=0; y<Side; y++)
		for(x=0; x<Side; x++){
			if(px(g1, x, y) == 0 || px(r1, x, y) == 0){
				if(j == 0 && (px(g1, x, y) != 0) != (px(r1, x, y) != 0))
					ncov++;
				continue;
			}
			gltest.npix[j]++;
			z = px(zr, x, y);
			kz = px(zg, x, y);
			if(j == 1 || es && j == 2)
				kz >>= 8;	/* GLES 2's ZAUTO: Z24X8's texture */
			if(j < 2 || es){
				k = j < 2 ? zbits[j] : 24;
				unit = 1 << (32 - k);
				e = fabs((double)kz - (z >> (32 - k)));
			}else{
				frexp(kz/4294967296.0, &k);
				unit = ldexp(1, k + 8);
				if(unit < 1)
					unit = 1;
				e = fabs((double)kz - z)/unit;
			}
			i = (y/Tile)*Ntile + x/Tile;
			bound = 1 + (ldexp(1, -21) + m[i]/64)*4294967296.0/unit;
			if(e/bound > worst[j])
				worst[j] = e/bound;
			if(e <= 1)
				k = 0;
			else if(e <= bound)
				k = 1;
			else if(e <= 1 + (ldexp(1, -13) + m[i]/64)*4294967296.0/unit)
				k = 2;
			else
				k = 3;
			if(k > tier[j])
				tier[j] = k;
		}
		if(vc4 && tier[j] < 2)
			tier[j] = 2;	/* VC4's fixed-function depth (§5.5, §7.1): steeper than this test reaches */
		gltest.tier[j] = tiername[tier[j]];
		gltest.worst[j] = worst[j];
		freememimage(zg);
	}
	if(ncov && gltest.coverage == 2)
		gltest.coverage = 1;

	/*
	 * Bilinear through the sampler against the shader's own, exact
	 * (§5.4), for its colour tier (§5.5, Q50): gold within 1, silver
	 * 2 (V3D), bronze 4. Only an iron sampler is passed over, for
	 * the shader.
	 */
	freememimage(src);
	src = allocmemimage(Rect(0, 0, 7, 5), RGBA32);
	if(src != nil){
		uchar b[7*5*4];

		for(i=0; i<sizeof b; i++)
			b[i] = rnd();
		loadmemimage(src, src->r, b, sizeof b);
		src->flags |= Frepl;
		src->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
		/* one sample point per quad, u, v the same on its six vertices (§4) */
		memset(bq, 0, sizeof bq);
		for(i=0; i<Nbq; i++){
			x = rnd()%(14<<16) - (7<<16);
			y = rnd()%(10<<16) - (5<<16);
			for(k=0; k<6; k++){
				bq[6*i+k].xy.x = 16*((i%32)*8 + ((k == 1 || k == 2 || k == 4) ? 8 : 0));
				bq[6*i+k].xy.y = 16*((i/32)*8 + ((k == 2 || k == 4 || k == 5) ? 8 : 0));
				bq[6*i+k].c = 0xFFFFFFFF;
				bq[6*i+k].q = 1;
				bq[6*i+k].uv = Pt(x, y);
			}
		}
		memfillcolor(g1, 0);
		memfillcolor(g2, 0);
		drawboth(1, g1, nil, src, bq, 6*Nbq, Tsmooth);
		if(es)	/* no shader of its own: memdraw's, as exact */
			drawboth(0, g2, nil, src, bq, 6*Nbq, Tsmooth);
		else{
			nosampler = 1;
			drawboth(1, g2, nil, src, bq, 6*Nbq, Tsmooth);
			nosampler = 0;
		}
		gltest.bilinear = 0;
		for(y=0; y<Side; y++)
		for(x=0; x<Side; x++){
			z = px(g1, x, y);
			kz = px(g2, x, y);
			for(k=0; k<32; k+=8){
				i = abs((int)(z>>k & 0xFF) - (int)(kz>>k & 0xFF));
				if(i > gltest.bilinear)
					gltest.bilinear = i;
			}
		}
		k = gltest.bilinear <= 1 ? 0 : gltest.bilinear <= 2 ? 1 : gltest.bilinear <= 4 ? 2 : 3;
		gltest.ctier = tiername[k];
		gltest.cbound = k == 0 ? 1 : k == 1 ? 2 : k == 2 ? 4 : 255;
		samplersmooth = k < 3;
		if(!samplersmooth)
			gltest.cbound = 1;	/* the shader's, gold */	}
	freememimage(src);
	freememimage(g1);
	freememimage(g2);
	freememimage(r1);
	freememimage(r2);
	freememimage(zr);
}

/*
 * Make the context and run the start-up test, once. $devdrawgl:
 * unset, GL draws where it is a GPU's (a renderer in software, such as
 * Mesa's llvmpipe, measured slower than memdraw) with GL, not GLES 2
 * (the Raspberry Pi 3's VC4 reads back at 65 MB/s: without a window
 * buffer to draw in, teapot3d under Xvfb took 69 ms a frame, memdraw
 * 54); on or 1, wherever there is GL or GLES 2; v,
 * the same, reporting the test on stderr; 0 or off, memdraw draws
 * every triangle.
 */
static int
software(char *r)
{
	return strstr(r, "llvmpipe") != nil || strstr(r, "softpipe") != nil
		|| strstr(r, "swrast") != nil || strstr(r, "Software") != nil;
}

/* the space-separated list s (GLES 2's extensions) has e */
static int
hasext(char *s, char *e)
{
	int n;

	n = strlen(e);
	for(; s != nil && (s = strstr(s, e)) != nil; s += n)
		if(s[n] == ' ' || s[n] == '\0')
			return 1;
	return 0;
}

/* GL version maj.min is at least M.m, or has extension ext */
static int
hasgl(int maj, int min, int M, int m, char *ext)
{
	GLint i, n;

	if(maj > M || (maj == M && min >= m))
		return 1;
	glGetIntegerv(GL_NUM_EXTENSIONS, &n);
	for(i=0; i<n; i++)
		if(strcmp((char*)glGetStringi(GL_EXTENSIONS, i), ext) == 0)
			return 1;
	return 0;
}

/*
 * Whether the window can be drawn where it is shown (on X, DRI3): a
 * pixmap made into a texture. Without it each frame shown is read
 * back, which costs more than memdraw saves (the Raspberry Pi 3
 * headless, WSLg).
 */
static int
caninplace(void)
{
	uintptr b;
	GLuint t;
	void *h;
	int ok;

	if(!glcanbindwin() || (b = glwintestbuf()) == 0)
		return 0;
	glGenTextures(1, &t);
	ok = glbindwin(b, t, &h);
	if(ok)
		glunbindwin(h);
	glDeleteTextures(1, &t);
	glwinfreebuf(b);
	return ok;
}

/*
 * $devdrawgl: unset, the best here: the GPU when it is a real one and
 * draws the window in place, else memdraw. 0 or off: memdraw. Any
 * other value (1, on, nowin): the GPU whenever there is a context.
 * A leading v prints the start-up test (v alone: the best here).
 */
int
glinit(void)
{
	GLint maj, min, vp[2], i;
	char err[128], *s, *mn;
	int verbose, cc, force;
	char *k;

	if(inited)
		return on;
	inited = 1;
	s = getenv("devdrawgl");
	verbose = s != nil && s[0] == 'v';
	k = s == nil ? "" : s + verbose;
	if(strcmp(k, "0") == 0 || strcmp(k, "off") == 0)
		return 0;
	force = k[0] != 0;
	if(!glctxinit(err, sizeof err)){
		if(verbose)
			fprint(2, "devdraw: gl: %s\n", err);
		return 0;
	}
	ctxdepth = 1;
	snprint(gltest.renderer, sizeof gltest.renderer, "%s, %s",
		(char*)glGetString(GL_RENDERER), (char*)glGetString(GL_VERSION));
	if(!force && (software(gltest.renderer) || !caninplace())){
		if(verbose)
			fprint(2, "devdraw: gl: %s: memdraw is faster here (%s)\n", gltest.renderer,
				software(gltest.renderer) ? "a software renderer" : "the window cannot be drawn in place");
		rel();
		return 0;
	}
	es = glctxes;
	if(es){
		static char *need[] = {
			"GL_OES_depth_texture", "GL_OES_packed_depth_stencil",
			"GL_EXT_texture_format_BGRA8888", "GL_EXT_read_format_bgra",
			"GL_EXT_unpack_subimage", "GL_NV_pack_subimage", "GL_OES_texture_npot",
			"GL_NV_read_depth", "GL_NV_read_depth_stencil",
		};
		char *ext;

		ext = (char*)glGetString(GL_EXTENSIONS);
		for(i=0; i<nelem(need) && hasext(ext, need[i]); i++)
			;
		if(i == nelem(need) && !hasext(ext, "GL_OES_texture_border_clamp") && !hasext(ext, "GL_EXT_texture_border_clamp"))
			need[--i] = "texture border clamp";
		if(i < nelem(need)){
			if(verbose)
				fprint(2, "devdraw: gl: %s: no %s\n", gltest.renderer, need[i]);
			rel();
			return 0;
		}
	}else{
		glGetIntegerv(GL_MAJOR_VERSION, &maj);
		glGetIntegerv(GL_MINOR_VERSION, &min);
		/* GL 3.1 will do with what later versions made core */
		cc = hasgl(maj, min, 4, 5, "GL_ARB_clip_control") && glclipcontrol != nil;
		if(!cc || !hasgl(maj, min, 3, 2, "GL_ARB_depth_clamp") || !hasgl(maj, min, 3, 3, "GL_ARB_texture_swizzle")){
			if(verbose)
				fprint(2, "devdraw: gl: %s: no %s\n", gltest.renderer,
					!cc ? "glClipControl" : "depth clamp or texture swizzle");
			rel();
			return 0;
		}
		if(hasgl(maj, min, 4, 4, "GL_ARB_clear_texture"))
			cleartex = glproc("glClearTexSubImage");
	}
	/* by name: V3D reports 4 subpixel bits too, and has neither quirk */
	vc4 = es && strstr(gltest.renderer, "VC4") != nil;
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxtex);
	glGetIntegerv(GL_MAX_VIEWPORT_DIMS, vp);
	for(vmax=Vmax; vmax > vp[0] || vmax > vp[1]; vmax /= 2)
		;

	for(i=es ? 4 : 0; i<5; i++)
		if(!(i < 4 ? mkprog(&progs[i>>1][i&1], i>>1, i&1, 0) : mkprog(&progsampler, 0, 0, 1))){
			fprint(2, "devdraw: gl: shaders do not link\n");
			rel();
			return 0;
		}

	if(!mkdprog()){
		fprint(2, "devdraw: gl: the shader for 'd' does not link: memdraw draws them\n");
		dprog.p = 0;
	}

	if(!es && !mkyprog()){
		fprint(2, "devdraw: gl: the shader for 'V' does not link: memdraw draws it\n");
		yprog.p = 0;
	}

	if(!es){
		glGenVertexArrays(1, &vao);
		glBindVertexArray(vao);
	}
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, pos));
	glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, c));
	glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, uv));
	if(es)
		glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, fbase));
	else
		glVertexAttribIPointer(3, 2, GL_INT, sizeof(Gv), (void*)offsetof(Gv, base));
	for(i=0; i<4; i++)
		glEnableVertexAttribArray(i);

	if(!es){
		/* GLES 2: z in -1..1 (emit), within the near and far planes */
		glclipcontrol(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
		glEnable(GL_DEPTH_CLAMP);
	}
	glEnable(GL_SCISSOR_TEST);
	glDisable(GL_DITHER);
	glDisable(GL_CULL_FACE);

	memsynchook = glsync;
	memfreehook = glfree;
	memfillpolyhook = glfillpoly;
	memdischook = gldisc;
	if((mn = getenv("devdrawglpoly")) != nil && atoi(mn) == 0)
		nobatch = 1;
	glwinfinish = winfinish;
	glwinheld = winheld;
	if(s != nil && strstr(s, "nowin") != nil)
		nowin = 1;
	if((mn = getenv("devdrawglmin")) != nil)
		hwgenmin = atoi(mn);
	on = 1;
	selftest();
	if(gltest.coverage == 0)
		on = 0;
	gltest.on = on;
	gltest.es = es;
	if(verbose){
		char buf[512], *p, *e;

		p = buf;
		e = buf + sizeof buf;
		p = seprint(p, e, "devdraw: gl: %s: %s; coverage %s",
			gltest.renderer, on ? "on" : "off",
			gltest.coverage == 2 ? "exact" : gltest.coverage == 1 ? "exactly one" : "has gaps or double hits");
		for(i=0; i<Nz && gltest.tier[i] != nil; i++)
			p = seprint(p, e, "; %s %s (worst %.2f of silver)", i == 0 ? "Z16" : i == 1 ? "Z24X8" : "ZAUTO",
				gltest.tier[i], gltest.worst[i]);
		if(gltest.ctier != nil)
			p = seprint(p, e, "; bilinear by %s, sampler %s (worst %d)",
				samplersmooth ? "the sampler" : "the shader", gltest.ctier, gltest.bilinear);
		fprint(2, "%s\n", buf);
	}
	rel();
	return on;
}

/* the columns' and rows' samples of r, as yfs takes them */
static int
loadtaps(Memyuvparam *p, Rectangle r)
{
	Memyuvtap *t;
	GLint *b, *q;
	int i, j, n, w;

	w = Dx(r) > Dy(r) ? Dx(r) : Dy(r);
	t = malloc(2*w*sizeof t[0]);
	b = mallocz(4*4*w*sizeof b[0], 1);
	if(t == nil || b == nil){
		free(t);
		free(b);
		return 0;
	}
	for(i=0; i<2; i++){
		n = i == 0 ? Dx(r) : Dy(r);
		_memyuvtaps(p, i, i == 0 ? r.min.x : r.min.y, n, t, t+w);
		for(j=0; j<2*w; j++){
			if(j%w >= n)
				continue;
			q = b + 4*(2*i*w + j);
			q[0] = t[j].i;
			q[1] = t[j].j;
			q[2] = t[j].f;
		}
	}
	if(w > tapw){
		if(taptex)
			glDeleteTextures(1, &taptex);
		tapw = roundup(w);
		if(tapw > maxtex)
			tapw = maxtex;
		taptex = newtex(GL_RGBA32I, tapw, 4, GL_RGBA_INTEGER, GL_INT);
	}
	glBindTexture(GL_TEXTURE_2D, taptex);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, 4, GL_RGBA_INTEGER, GL_INT, b);
	free(t);
	free(b);
	return 1;
}

static int
glyuv(Memyuvparam *p, Rectangle r)
{
	Gimg *gd, *g[3];
	GLenum f = 0, t = 0;
	Memyuvmatrix *m;
	GLint c[6];
	Rectangle q;
	Gv v[4];
	int alpha, i;

	if(yprog.p == 0 || !_memyuvdirect(p) || !pixfmt(p->dst->chan, &f, &t, &alpha))
		return 0;
	if(Dx(r)*Dy(r) < hwgenmin && p->dst->data->hw == nil)
		return 0;	/* memdraw is as fast */
	if((gd = gimg(p->dst, -1)) == nil
	|| (g[0] = gimg(p->y, Kgrey)) == nil
	|| (g[1] = gimg(p->u, Kgrey)) == nil
	|| (g[2] = gimg(p->v, Kgrey)) == nil)
		return 0;
	/* the taps count from the plane's own corner */
	if(!eqrect(g[0]->r, p->y->r) || !eqrect(g[1]->r, p->u->r) || !eqrect(g[2]->r, p->v->r))
		return 0;
	glActiveTexture(GL_TEXTURE0);
	if(!loadtaps(p, r))
		return 0;
	/* r is overwritten: what the CPU changed there need not be loaded */
	if(rectinrect(gd->cpudirty, r))
		gd->cpudirty = Rect(0, 0, 0, 0);
	gpuready(gd);
	for(i=0; i<3; i++)
		gpuready(g[i]);
	for(i=0; i<3; i++){
		glActiveTexture(GL_TEXTURE1+i);
		glBindTexture(GL_TEXTURE_2D, g[i]->tex);
	}
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, taptex);
	glBindFramebuffer(GL_FRAMEBUFFER, gd->fbo);
	glDrawBuffer(GL_COLOR_ATTACHMENT0);

	q = rectsubpt(r, gd->r.min);
	m = _memyuvmatrix(p->flags);
	c[0] = m->y0;
	c[1] = m->y;
	c[2] = m->rv;
	c[3] = m->gu;
	c[4] = m->gv;
	c[5] = m->bu;
	glUseProgram(yprog.p);
	glUniform2i(yprog.org, q.min.x, q.min.y);
	glUniform1i(yprog.smooth_, (p->flags&Ysmooth) != 0);
	glUniform1iv(yprog.m, 6, c);
	glUniform1i(yprog.taps, 0);
	glUniform1i(yprog.yt, 1);
	glUniform1i(yprog.ut, 2);
	glUniform1i(yprog.vt, 3);
	glDisable(GL_BLEND);
	glDisable(GL_DEPTH_TEST);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	glViewport(q.min.x, q.min.y, Dx(q), Dy(q));
	glScissor(q.min.x, q.min.y, Dx(q), Dy(q));
	/* two triangles over the viewport, as hwgen1 */
	memset(v, 0, sizeof v);
	for(i=0; i<4; i++){
		v[i].pos[0] = (i&1) ? 1 : -1;
		v[i].pos[1] = (i&2) ? 1 : -1;
		v[i].pos[3] = 1;
	}
	glBindVertexArray(vao);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STREAM_DRAW);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	for(i=3; i>=0; i--){
		glActiveTexture(GL_TEXTURE0+i);
		glBindTexture(GL_TEXTURE_2D, 0);
	}
	if((i = glGetError()) != GL_NO_ERROR){
		fprint(2, "devdraw: gl error %#x: video by memdraw from now on\n", i);
		yprog.p = 0;
		return 0;
	}
	gpuwrote(gd, r);
	return 1;
}

int
hwyuv(Memyuvparam *p, Rectangle r)
{
	int done, win;

	if(!glinit())
		return 0;
	acq();
	done = on && glyuv(p, r);
	win = done && winheld(p->dst);
	if(win){
		glFlush();
		glpending = 1;
	}
	rel();
	if(done && !win)
		tridone(p->dst, r);
	return done;
}

int
hwtriangles(Memtriparam *p)
{
	Gimg *g;
	int done, win;

	if(!glinit())
		return 0;
	acq();
	done = on && gldraw(p);
	win = done && (g = p->dst->data->hw) != nil && g->win != nil;
	if(win){
		glFlush();
		glpending = 1;
	}
	rel();
	if(done && !win)
		tridone(p->dst, p->r);	/* a window's buffer drawn in place has it already */
	return done;
}
