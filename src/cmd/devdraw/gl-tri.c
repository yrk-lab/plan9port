#include <u.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "gl-tri.h"

/*
 * Triangles ('T') through OpenGL, M4 step 1: render offscreen and
 * read back. Each call uploads the area being drawn of dst and of the
 * depth buffer, and the texels src can give, draws into a framebuffer
 * object of the area's size, and reads the result back into the
 * Memimages, so memdraw and the window system's flush (tridone) see
 * the pixels as if memdraw had drawn them.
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
 * (§2.2, Q38). The start-up test (glinit) measures the tier of each
 * (§5.5, Q41) and checks coverage on shared edges.
 *
 * Refused, so memdraw draws: dst not one of the 32-bit formats with
 * 8-bit channels, src sharing dst's pixels, an area larger than the
 * GPU's textures, or GL not working.
 */

extern int memtriexact;	/* libmemdraw/tri.c */

Gltest gltest;

enum
{
	Vmax	= 16384,	/* largest viewport used: x, y exact in float */
	Nz	= 3,	/* depth formats: Z16, Z24X8, ZAUTO */
};

typedef struct Gv Gv;
struct Gv
{
	float	pos[4];	/* clip space, w = max q/q */
	float	c[4];	/* 0..255 */
	float	uv[2];	/* texels, from base */
	int	base[2];	/* whole texels of the triangle's first vertex */
};

static int	inited, on;
static GLuint	prog, vao, vbo;
static GLuint	ctex, ztex[Nz], fbo[Nz+1], stex;
static int	cw, ch, sw, sh;	/* allocated sizes */
static int	maxtex, vmax;
static GLint	usp, uclip, usr, utr, urepl, usmooth, uzdisc, utex;
static Gv	*gv;
static int	ngv;
static float	*zf;
static int	nzf;

static char vs[] =
	"#version 330 core\n"
	"layout(location=0) in vec4 pos;\n"
	"layout(location=1) in vec4 col;\n"
	"layout(location=2) in vec2 uv;\n"
	"layout(location=3) in ivec2 base;\n"
	"noperspective out vec4 vc;\n"
	"smooth out vec2 vuv;\n"
	"flat out ivec2 vbase;\n"
	"void main(){ gl_Position = pos; vc = col; vuv = uv; vbase = base; }\n";

static char fs[] =
	"#version 330 core\n"
	"noperspective in vec4 vc;\n"
	"smooth in vec2 vuv;\n"
	"flat in ivec2 vbase;\n"
	"uniform sampler2D tex;\n"
	"uniform ivec2 sp;\n"
	"uniform ivec4 clip;\n"	/* src->clipr */
	"uniform ivec4 sr;\n"	/* src->r */
	"uniform ivec4 tr;\n"	/* the texels in tex */
	"uniform int repl, smoothing, zdiscard;\n"
	"out vec4 o;\n"
	"int wrap(int a, int n){ return a >= 0 ? a % n : n-1 - (-a-1) % n; }\n"
	"vec4 texel(ivec2 p){\n"
	"	p += sp;\n"
	"	if(p.x < clip.x || p.y < clip.y || p.x >= clip.z || p.y >= clip.w) return vec4(0.0);\n"
	"	if(repl != 0) p = sr.xy + ivec2(wrap(p.x - sr.x, sr.z - sr.x), wrap(p.y - sr.y, sr.w - sr.y));\n"
	"	if(p.x < tr.x || p.y < tr.y || p.x >= tr.z || p.y >= tr.w) return vec4(0.0);\n"
	"	return round(texelFetch(tex, p - tr.xy, 0) * 255.0);\n"
	"}\n"
	"void main(){\n"
	"	vec4 s;\n"
	"	if(smoothing == 0)\n"
	"		s = texel(vbase + ivec2(floor(vuv)));\n"
	"	else{\n"
	"		vec2 a = vuv - 0.5, f = floor(a), g = a - f;\n"
	"		ivec2 p = vbase + ivec2(f);\n"
	"		vec4 s0 = texel(p), s1 = texel(p + ivec2(1, 0));\n"
	"		vec4 s2 = texel(p + ivec2(0, 1)), s3 = texel(p + ivec2(1, 1));\n"
	"		s = floor(mix(mix(s0, s1, g.x), mix(s2, s3, g.x), g.y) + 0.5);\n"
	"	}\n"
	"	uvec4 c = uvec4(clamp(floor(vc + 0.5), 0.0, 255.0));\n"
	"	uvec4 t = uvec4(s)*c + 128u;\n"	/* CALC11 */
	"	t = (t + (t >> 8u)) >> 8u;\n"
	"	if(zdiscard != 0 && t == uvec4(0u)) discard;\n"
	"	o = vec4(t) / 255.0;\n"
	"}\n";

/* how a Memimage's pixels go to and from GL: 32 bits, 8-bit channels */
static int
pixfmt(u32int chan, GLenum *f, GLenum *t, int *alpha)
{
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

static int
zindex(u32int chan)
{
	switch(chan){
	case Z16:
		return 0;
	case Z24X8:
		return 1;
	case ZAUTO:
		return 2;
	}
	return -1;
}

static GLuint
shader(GLenum type, char *s)
{
	GLuint sh;
	GLint ok;
	char log[1024];

	sh = glCreateShader(type);
	glShaderSource(sh, 1, (const char**)&s, nil);
	glCompileShader(sh);
	glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if(!ok){
		glGetShaderInfoLog(sh, sizeof log, nil, log);
		fprint(2, "devdraw: gl shader: %s\n", log);
		return 0;
	}
	return sh;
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
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
	return x;
}

static int
roundup(int n)
{
	return (n + 255) & ~255;
}

/* colour and depth targets of at least w×h */
static int
targets(int w, int h)
{
	int i;

	if(w <= cw && h <= ch)
		return 1;
	if(w < cw)
		w = cw;
	if(h < ch)
		h = ch;
	w = roundup(w);
	h = roundup(h);
	if(w > maxtex)
		w = maxtex;
	if(h > maxtex)
		h = maxtex;
	if(ctex){
		glDeleteTextures(1, &ctex);
		glDeleteTextures(Nz, ztex);
		glDeleteFramebuffers(Nz+1, fbo);
	}
	ctex = newtex(GL_RGBA8, w, h, GL_RGBA, GL_UNSIGNED_BYTE);
	ztex[0] = newtex(GL_DEPTH_COMPONENT16, w, h, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT);
	ztex[1] = newtex(GL_DEPTH24_STENCIL8, w, h, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8);
	ztex[2] = newtex(GL_DEPTH_COMPONENT32F, w, h, GL_DEPTH_COMPONENT, GL_FLOAT);
	glGenFramebuffers(Nz+1, fbo);
	for(i=0; i<=Nz; i++){
		glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctex, 0);
		if(i > 0)
			glFramebufferTexture2D(GL_FRAMEBUFFER, i == 2 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT,
				GL_TEXTURE_2D, ztex[i-1], 0);
		if(glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE){
			fprint(2, "devdraw: gl: framebuffer %d incomplete\n", i);
			return 0;
		}
	}
	cw = w;
	ch = h;
	return 1;
}

/*
 * Vertices for the GPU. The area's top left pixel is the framebuffer's
 * (0, 0); its rows go down in memory, and GL's window y follows memory
 * order, so there is no flip.
 */
typedef struct Map Map;
struct Map
{
	vlong	ox, oy;	/* the area's origin, 28.4 */
	int	w, h;
	int	vx, vy, v;	/* viewport */
};

static void
emit(Map *m, Gv *g, long double x, long double y, long double z, long double c[4],
	long double q, long double u, long double v, int bu, int bv)
{
	double w, nx, ny;
	int i;

	/* x, y: 28.4 from the area's origin; q in (0, 1], the triangle's largest is 1 */
	w = 1/(double)q;
	nx = ((double)x/16 - m->vx)*2/m->v - 1;
	ny = ((double)y/16 - m->vy)*2/m->v - 1;
	g->pos[0] = nx*w;
	g->pos[1] = ny*w;
	g->pos[2] = (double)z/4294967296.0*w;
	g->pos[3] = w;
	for(i=0; i<4; i++)
		g->c[i] = c[i];
	g->uv[0] = u;
	g->uv[1] = v;
	g->base[0] = bu;
	g->base[1] = bv;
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
	long double c[3][4], q[3], u[3], vv[3], lam[3], A, lc[4], lq, lu, lv, lz;
	Pt2 a[16], b[16];
	u32int qmax;
	int i, j, k, n, bu, bv, front, cull, inside;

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
		q[i] = (long double)v[i].q / qmax;
		u[i] = ((vlong)v[i].uv.x - ((vlong)bu<<16)) / 65536.0L;
		vv[i] = ((vlong)v[i].uv.y - ((vlong)bv<<16)) / 65536.0L;
	}
	if(inside){
		for(i=0; i<3; i++)
			emit(m, &g[i], x[i], y[i], v[i].z, c[i], q[i], u[i], vv[i], bu, bv);
		return 3;
	}

	/* clip to the area and a pixel round it (§7.3) */
	for(i=0; i<3; i++){
		a[i].x = x[i];
		a[i].y = y[i];
	}
	n = cliphalf(a, 3, b, 0, -16, 0);
	n = cliphalf(b, n, a, 0, 16*(m->w+1), 1);
	n = cliphalf(a, n, b, 1, -16, 0);
	n = cliphalf(b, n, a, 1, 16*(m->h+1), 1);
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
		emit(m, &g[3*n+j], a[j].x, a[j].y, lz, lc, lq, lu/lq, lv/lq, bu, bv);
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

/*
 * The texels of src that the call can read, uploaded to stex: all of
 * src->r if replicated, else src->r ∩ clipr near the u, v of the
 * vertices (u, v inside a triangle lie between its vertices', and
 * bilinear reaches a texel further). Formats GL cannot take are
 * converted by memdraw.
 */
static int
srcupload(Memtriparam *p, Rectangle *tr, int *alpha)
{
	Memimage *s, *tmp;
	Rectangle r, sc;
	vlong u0, u1, v0, v1;
	GLenum f, t;
	int i;

	f = t = 0;
	s = p->src;
	if(s->flags&Frepl)
		r = s->r;
	else{
		u0 = v0 = 1LL<<40;
		u1 = v1 = -(1LL<<40);
		for(i=0; i<p->n; i++){
			if(p->v[i].uv.x < u0) u0 = p->v[i].uv.x;
			if(p->v[i].uv.x > u1) u1 = p->v[i].uv.x;
			if(p->v[i].uv.y < v0) v0 = p->v[i].uv.y;
			if(p->v[i].uv.y > v1) v1 = p->v[i].uv.y;
		}
		r = Rect(p->sp.x + (u0>>16) - 2, p->sp.y + (v0>>16) - 2,
			p->sp.x + (u1>>16) + 3, p->sp.y + (v1>>16) + 3);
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
	if(Dx(r) == 0 || Dy(r) == 0){
		*alpha = 1;
		return 1;
	}
	tmp = nil;
	if(!pixfmt(s->chan, &f, &t, alpha)){
		tmp = allocmemimage(r, ARGB32);
		if(tmp == nil)
			return 0;
		/* all of r, even outside clipr: a replicated src wraps into r */
		sc = s->clipr;
		s->clipr = s->r;
		memimagedraw(tmp, r, s, r.min, memopaque, ZP, S);
		s->clipr = sc;
		s = tmp;
		pixfmt(s->chan, &f, &t, alpha);
	}
	glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, s->width);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, Dx(r), Dy(r), f, t, byteaddr(s, r.min));
	if(tmp != nil)
		freememimage(tmp);
	return 1;
}

static int
gldraw(Memtriparam *p)
{
	Memimage *dst, *zb, *src;
	Rectangle r, rz, tr;
	Map m;
	GLenum f, t;
	int i, k, n, w, h, alpha, salpha, zi, x, y;
	u32int *zp;
	float *fp;
	double d;

	dst = p->dst;
	zb = p->zbuf;
	src = p->src;
	r = p->r;
	w = Dx(r);
	h = Dy(r);
	if(!pixfmt(dst->chan, &f, &t, &alpha))
		return 0;
	if(src->data == dst->data)
		return 0;	/* read while drawn: memdraw's order */
	if(w > maxtex || h > maxtex)
		return 0;
	zi = -1;
	if(zb != nil && (zi = zindex(zb->chan)) < 0)
		return 0;

	/* vertices, culled and clipped */
	m.ox = 16*(vlong)r.min.x;
	m.oy = 16*(vlong)r.min.y;
	m.w = w;
	m.h = h;
	m.v = vmax;
	m.vx = w/2 - m.v/2;
	m.vy = h/2 - m.v/2;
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

	if(!targets(w, h))
		return 0;
	glBindFramebuffer(GL_FRAMEBUFFER, fbo[zi+1]);

	/* the area of dst and of the depth buffer */
	glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
	glPixelStorei(GL_UNPACK_ROW_LENGTH, dst->width);
	glBindTexture(GL_TEXTURE_2D, ctex);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, f, t, byteaddr(dst, r.min));
	rz = r;
	if(zb != nil){
		rz = rectaddpt(r, subpt(zb->r.min, dst->r.min));
		glBindTexture(GL_TEXTURE_2D, ztex[zi]);
		switch(zi){
		case 0:
			glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
			glPixelStorei(GL_UNPACK_ROW_LENGTH, zb->width*2);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, byteaddr(zb, rz.min));
			break;
		case 1:
			glPixelStorei(GL_UNPACK_ROW_LENGTH, zb->width);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, byteaddr(zb, rz.min));
			break;
		case 2:
			if(nzf < 2*w*h){
				nzf = 2*w*h;
				free(zf);
				zf = malloc(nzf*sizeof zf[0]);
				if(zf == nil){
					nzf = 0;
					return 0;
				}
			}
			fp = zf;
			for(y=rz.min.y; y<rz.max.y; y++){
				zp = (u32int*)byteaddr(zb, Pt(rz.min.x, y));
				for(x=0; x<w; x++)
					*fp++ = zp[x] * (1.0/4294967296.0);
			}
			glPixelStorei(GL_UNPACK_ROW_LENGTH, w);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT, zf);
			break;
		}
	}

	glActiveTexture(GL_TEXTURE0);
	salpha = 1;
	if(!srcupload(p, &tr, &salpha))
		return 0;
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, salpha ? GL_ALPHA : GL_ONE);

	glUseProgram(prog);
	glUniform1i(utex, 0);
	glUniform2i(usp, p->sp.x, p->sp.y);
	glUniform4i(uclip, src->clipr.min.x, src->clipr.min.y, src->clipr.max.x, src->clipr.max.y);
	glUniform4i(usr, src->r.min.x, src->r.min.y, src->r.max.x, src->r.max.y);
	glUniform4i(utr, tr.min.x, tr.min.y, tr.max.x, tr.max.y);
	glUniform1i(urepl, (src->flags&Frepl) != 0);
	glUniform1i(usmooth, (p->mode&Tsmooth) != 0);
	glUniform1i(uzdisc, p->op == SoverD);

	glViewport(m.vx, m.vy, m.v, m.v);
	glScissor(0, 0, w, h);
	setblend(p->op, alpha);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, alpha ? GL_TRUE : GL_FALSE);
	if(zb != nil){
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(zfunc[p->mode&Zfuncmask]);
		glDepthMask((p->mode&Zwrite) ? GL_TRUE : GL_FALSE);
	}else
		glDisable(GL_DEPTH_TEST);

	glBindVertexArray(vao);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, n*sizeof gv[0], gv, GL_STREAM_DRAW);
	glDrawArrays(GL_TRIANGLES, 0, n);
	if((k = glGetError()) != GL_NO_ERROR){
		fprint(2, "devdraw: gl error %#x: triangles by memdraw from now on\n", k);
		on = 0;
		return 0;
	}

	/* read back */
	glPixelStorei(GL_PACK_ALIGNMENT, 4);
	glPixelStorei(GL_PACK_ROW_LENGTH, dst->width);
	glReadPixels(0, 0, w, h, f, t, byteaddr(dst, r.min));
	if(zb != nil && (p->mode&Zwrite)){
		switch(zi){
		case 0:
			glPixelStorei(GL_PACK_ALIGNMENT, 2);
			glPixelStorei(GL_PACK_ROW_LENGTH, zb->width*2);
			glReadPixels(0, 0, w, h, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, byteaddr(zb, rz.min));
			break;
		case 1:
			glPixelStorei(GL_PACK_ROW_LENGTH, zb->width);
			glReadPixels(0, 0, w, h, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, byteaddr(zb, rz.min));
			break;
		case 2:
			/* only depths that changed: float keeps 24 of the 32 bits */
			glPixelStorei(GL_PACK_ROW_LENGTH, w);
			glReadPixels(0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT, zf + w*h);
			fp = zf;
			for(y=rz.min.y; y<rz.max.y; y++){
				zp = (u32int*)byteaddr(zb, Pt(rz.min.x, y));
				for(x=0; x<w; x++, fp++){
					if(fp[w*h] == fp[0])
						continue;
					d = fp[w*h] * 4294967296.0;
					zp[x] = d >= 4294967295.0 ? 0xFFFFFFFF : d <= 0 ? 0 : (u32int)d;
				}
			}
			break;
		}
	}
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

static void
selftest(void)
{
	static int zchan[Nz] = { Z16, Z24X8, ZAUTO };
	static int zbits[Nz] = { 16, 24, 32 };
	static char *tiername[] = { "gold", "silver", "bronze", "iron" };
	Vertex t1[3*Ntile*Ntile], t2[3*Ntile*Ntile], *v;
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
		if((px(g1, x, y) != 0) + (px(g2, x, y) != 0) != (px(r1, x, y) != 0) + (px(r2, x, y) != 0))
			gap++;
		else if((px(g1, x, y) != 0) != (px(r1, x, y) != 0))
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
			if(j == 1)
				kz >>= 8;
			if(j < 2){
				unit = 1 << (32 - zbits[j]);
				e = fabs((double)kz - (z >> (32 - zbits[j])));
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
		gltest.tier[j] = tiername[tier[j]];
		gltest.worst[j] = worst[j];
		freememimage(zg);
	}
	if(ncov && gltest.coverage == 2)
		gltest.coverage = 1;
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
 * Mesa's llvmpipe, measured slower than memdraw); on or 1, wherever
 * there is GL; v, the same, reporting the test on stderr; 0 or off,
 * memdraw draws every triangle.
 */
static int
software(char *r)
{
	return strstr(r, "llvmpipe") != nil || strstr(r, "softpipe") != nil
		|| strstr(r, "swrast") != nil || strstr(r, "Software") != nil;
}

int
glinit(void)
{
	GLint maj, min, vp[2], i, n;
	char err[128], *s;
	int verbose, cc;

	if(inited)
		return on;
	inited = 1;
	s = getenv("devdrawgl");
	verbose = s != nil && s[0] == 'v';
	if(s != nil && (strcmp(s, "0") == 0 || strcmp(s, "off") == 0))
		return 0;
	if(!glctxinit(err, sizeof err)){
		if(verbose)
			fprint(2, "devdraw: gl: %s\n", err);
		return 0;
	}
	snprint(gltest.renderer, sizeof gltest.renderer, "%s, %s",
		(char*)glGetString(GL_RENDERER), (char*)glGetString(GL_VERSION));
	if(s == nil && software(gltest.renderer)){
		glctxrelease();
		return 0;
	}
	glGetIntegerv(GL_MAJOR_VERSION, &maj);
	glGetIntegerv(GL_MINOR_VERSION, &min);
	cc = maj > 4 || (maj == 4 && min >= 5);
	glGetIntegerv(GL_NUM_EXTENSIONS, &n);
	for(i=0; i<n && !cc; i++)
		if(strcmp((char*)glGetStringi(GL_EXTENSIONS, i), "GL_ARB_clip_control") == 0)
			cc = 1;
	if(!cc || glclipcontrol == nil){
		if(verbose)
			fprint(2, "devdraw: gl: %s: no glClipControl\n", gltest.renderer);
		glctxrelease();
		return 0;
	}
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxtex);
	glGetIntegerv(GL_MAX_VIEWPORT_DIMS, vp);
	for(vmax=Vmax; vmax > vp[0] || vmax > vp[1]; vmax /= 2)
		;

	prog = glCreateProgram();
	glAttachShader(prog, shader(GL_VERTEX_SHADER, vs));
	glAttachShader(prog, shader(GL_FRAGMENT_SHADER, fs));
	glLinkProgram(prog);
	glGetProgramiv(prog, GL_LINK_STATUS, &i);
	if(!i){
		fprint(2, "devdraw: gl: shaders do not link\n");
		glctxrelease();
		return 0;
	}
	usp = glGetUniformLocation(prog, "sp");
	uclip = glGetUniformLocation(prog, "clip");
	usr = glGetUniformLocation(prog, "sr");
	utr = glGetUniformLocation(prog, "tr");
	urepl = glGetUniformLocation(prog, "repl");
	usmooth = glGetUniformLocation(prog, "smoothing");
	uzdisc = glGetUniformLocation(prog, "zdiscard");
	utex = glGetUniformLocation(prog, "tex");

	glGenVertexArrays(1, &vao);
	glBindVertexArray(vao);
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, pos));
	glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, c));
	glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Gv), (void*)offsetof(Gv, uv));
	glVertexAttribIPointer(3, 2, GL_INT, sizeof(Gv), (void*)offsetof(Gv, base));
	for(i=0; i<4; i++)
		glEnableVertexAttribArray(i);

	glclipcontrol(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
	glEnable(GL_DEPTH_CLAMP);
	glEnable(GL_SCISSOR_TEST);
	glDisable(GL_DITHER);
	glDisable(GL_CULL_FACE);

	on = 1;
	selftest();
	if(gltest.coverage == 0)
		on = 0;
	gltest.on = on;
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
		fprint(2, "%s\n", buf);
	}
	glctxrelease();
	return on;
}

int
hwtriangles(Memtriparam *p)
{
	int done;

	if(!glinit())
		return 0;
	glctxacquire();
	done = on && gldraw(p);
	glctxrelease();
	if(done)
		tridone(p->dst, p->r);
	return done;
}
