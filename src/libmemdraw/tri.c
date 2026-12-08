#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "tri.h"

/*
 * Triangles ('T', draw3d doc/protocol.md §4, §5) in software.
 * Each interpolated value is a ratio P/den, P linear in the pixel.
 * It is stepped from pixel to pixel as an exact floor quotient and
 * remainder (draw3d doc/m2.md), so coverage, z, c and affine u, v
 * are those of the exact definition, bit for bit. So are the ends of
 * each span, stepped from row to row the same way.
 */

typedef struct Val Val;
typedef struct Ratio Ratio;
typedef struct Bound Bound;
typedef struct Tri Tri;
typedef struct Spanbuf Spanbuf;

struct Val
{
	uvlong	q;	/* floor, modulo 2^64 */
	uvlong	r;	/* remainder, 0 ≤ r < den */
};

struct Ratio
{
	Val	v;	/* at (t->x, y) */
	uvlong	qx, kx;	/* one pixel right adds qx + (den-kx)/den */
	uvlong	qy, ky;	/* one row down */
	uvlong	den;
};

/* where one edge lets a span start or end, from row to row */
struct Bound
{
	int	kind;
	Val	k;	/* in pixels from x0 */
	uvlong	qy, ky;
	uvlong	den;
	vlong	e;	/* Bnone, Ball: the edge function */
	vlong	ey;
};

enum
{
	Rz,
	Rr, Rg, Rb, Ra,
	Ru,
	Rv,
	Rd,	/* perspective: ⌊2^31·Σλq⌋; Ru, Rv are then ⌊Σλqu⌋ */
	Nratio,

	Bstart	= 0,	/* the span starts at x0+k */
	Bend,	/* the span ends after x0+k */
	Bflat,	/* a horizontal edge: all or nothing */

	Frac	= 1<<16,
	Chunk	= 64,	/* pixels a span loop does at a time */
	Edge	= 8,	/* perspective u within this of a texel edge is checked */
	Short	= 8,	/* a shorter span divides at every pixel, not in pieces */

	Fgen	= 0,	/* pixel formats with fast paths */
	Frgba,
	Fxrgb,
	Fargb,
};

struct Tri
{
	Memimage	*dst;
	Memimage	*zb;
	Memimage	*src;
	Point	sp;
	Point	zoff;	/* the depth of dst pixel p is at p+zoff */
	u32int	mode;
	int	op;
	int	dfmt;
	int	sfmt;
	int	sall;	/* src->clipr cuts no reachable texel */
	int	smask;	/* src->r is replicated, a power of 2 wide and high */
	int	sfast;	/* 32-bit texels in a rectangle k, addressed directly */
	uchar	*sbase;	/* k.min's texel */
	uvlong	sstride;	/* bytes per row */
	uvlong	sw, sh;	/* Dx, Dy of k */
	int	sx, sy;	/* sp - k.min */

	Vertex	*t[3];	/* clockwise on screen (y down) */
	vlong	e[3];	/* edge functions at (x0, y0), e[i] opposite t[i] */
	vlong	ex[3];	/* their steps */
	vlong	ey[3];
	uvlong	area;	/* twice the area, 28.4² */
	int	ebits;	/* every |e|, |ex|, |ey| < 2^ebits */
	vlong	x0, y0;
	vlong	x;	/* where the ratios are, on the row */

	int	persp;
	int	one;	/* u, v constant: one sample */
	int	flat;	/* c constant */
	int	gray;	/* r = g = b at each vertex, a constant: only Rr is stepped */
	u32int	c;
	u32int	s;	/* the sample, when one */

	Bound	b[3];
	Ratio	r[Nratio];
	int	act[Nratio];	/* the ratios in use */
	int	nact;
	Spanbuf	*buf;
};

/* span's arrays, off the stack: a kernel stack is 4K on 386 */
struct Spanbuf
{
	u32int	zf[Chunk];
	u32int	frag[Chunk];
	u32int	ch[4][Chunk];
	uvlong	nu[Chunk];
	uvlong	nv[Chunk];
	uvlong	dd[Chunk];
	uchar	ok[Chunk];
};

static vlong
fdiv(vlong a, vlong b)	/* ⌊a/b⌋, b > 0 */
{
	vlong q;

	q = a/b;
	if(a%b != 0 && a < 0)
		q--;
	return q;
}

static int
wrap(vlong a, int n)	/* a mod n in [0, n) */
{
	a %= n;
	return a < 0 ? a+n : a;
}

/* memdraw's CALC11 and CALC12: a·v/255 rounded to nearest */
static u32int
calc11(u32int a, u32int v)
{
	u32int t;

	t = a*v + 128;
	return (t + (t>>8)) >> 8;
}

static u32int
calc12(u32int a1, u32int v1, u32int a2, u32int v2)
{
	u32int t;

	t = a1*v1 + a2*v2 + 128;
	return (t + (t>>8)) >> 8;
}

/* channel by channel product, premultiplied 0xRRGGBBAA */
static u32int
mulrgba(u32int s, u32int c)
{
	if(c == 0xFFFFFFFF)
		return s;
	return calc11(s>>24, c>>24)<<24 | calc11(s>>16&0xFF, c>>16&0xFF)<<16
		| calc11(s>>8&0xFF, c>>8&0xFF)<<8 | calc11(s&0xFF, c&0xFF);
}

/* s over d, saturating (Q30) */
static u32int
over(u32int s, u32int d)
{
	u32int fd, r, x;
	int k;

	fd = 255 - (s&0xFF);
	r = 0;
	for(k=24; k>=0; k-=8){
		x = calc12(255, s>>k & 0xFF, fd, d>>k & 0xFF);
		if(x > 255)
			x = 255;
		r |= x<<k;
	}
	return r;
}

/* compositing as memdraw does it with an opaque mask, saturating (Q18, Q30) */
static u32int
composite(int op, u32int s, u32int d)
{
	u32int sa, da, fs, fd, r, x;
	int k;

	sa = s & 0xFF;
	da = d & 0xFF;
	switch(op){
	default:
	case Clear:	fs = 0; fd = 0; break;
	case DoutS:	fs = 0; fd = 255-sa; break;
	case SoutD:	fs = 255-da; fd = 0; break;
	case SxorD:	fs = 255-da; fd = 255-sa; break;
	case DinS:	fs = 0; fd = sa; break;
	case D:	return d;
	case DatopS:	fs = 255-da; fd = sa; break;
	case DoverS:	fs = 255-da; fd = 255; break;
	case SinD:	fs = da; fd = 0; break;
	case SatopD:	fs = da; fd = 255-sa; break;
	case S:	return s;
	case SoverD:
		if(sa == 255)
			return s;
		fs = 255; fd = 255-sa;
		break;
	}
	r = 0;
	for(k=24; k>=0; k-=8){
		x = calc12(fs, s>>k & 0xFF, fd, d>>k & 0xFF);
		if(x > 255)
			x = 255;
		r |= x<<k;
	}
	return r;
}

static u32int
getle(uchar *p)
{
	return p[0] | p[1]<<8 | p[2]<<16 | (u32int)p[3]<<24;
}

static void
putle(uchar *p, u32int v)
{
	p[0] = v;
	p[1] = v>>8;
	p[2] = v>>16;
	p[3] = v>>24;
}

static int
pixfmt(Memimage *i)
{
	switch(i->chan){
	case RGBA32:
		return Frgba;
	case XRGB32:
		return Fxrgb;
	case ARGB32:
		return Fargb;
	}
	return Fgen;
}

/*
 * A pixel of a fast format as premultiplied 0xRRGGBBAA, and back:
 * a rotation, and alpha 255 or x 0 without an alpha channel.
 */
static int frot[] = { [Frgba] 0, [Fxrgb] 8, [Fargb] 8 };
static u32int fone[] = { [Frgba] 0, [Fxrgb] 0xFF, [Fargb] 0 };
static u32int fmask[] = { [Frgba] ~0, [Fxrgb] 0x00FFFFFF, [Fargb] ~0 };

static u32int
fromfmt(int f, u32int v)
{
	return ((uvlong)v<<32 | v) >> (32-frot[f]) | fone[f];
}

static u32int
tofmt(int f, u32int v)
{
	return ((uvlong)v<<32 | v) >> frot[f] & fmask[f];
}

/* the pixel at p as premultiplied 0xRRGGBBAA; alpha 255 without an alpha channel */
static u32int
getrgba(Memimage *i, int f, Point p)
{
	if(f != Fgen)
		return fromfmt(f, getle(byteaddr(i, p)));
	return _imgtorgba(i, _pixelbits(i, p));
}

static void
putrgba(Memimage *i, Point p, u32int v)
{
	uchar *a;
	int d, sh, n;
	u32int m;

	a = byteaddr(i, p);
	v = _rgbatoimg(i, v);
	switch(d = i->depth){
	case 1:
	case 2:
	case 4:
		n = 8/d;
		sh = d*(n-1-p.x%n);
		m = ((1<<d)-1) << sh;
		*a = (*a & ~m) | (v<<sh & m);
		break;
	case 8:
		a[0] = v;
		break;
	case 16:
		a[0] = v;
		a[1] = v>>8;
		break;
	case 24:
		a[0] = v;
		a[1] = v>>8;
		a[2] = v>>16;
		break;
	case 32:
		putle(a, v);
		break;
	}
}

/*
 * The texel at sp + (x, y), as draw does it (§5.3): the point must
 * lie in clipr; a replicated src repeats src->r over the plane, any
 * other src is 0 outside src->r.
 */
static u32int
texel(Tri *t, vlong x, vlong y)
{
	Memimage *s;
	Rectangle *r;

	if(t->sfast){
		/*
		 * k is src->r, replicated and a power of 2 in size, or
		 * src->r ∩ clipr of a src not replicated, 0 outside it
		 */
		x += t->sx;
		y += t->sy;
		if(t->smask){
			x &= t->sw-1;
			y &= t->sh-1;
		}else if((uvlong)x >= t->sw || (uvlong)y >= t->sh)
			return 0;
		return fromfmt(t->sfmt, getle(t->sbase + y*t->sstride + 4*x));
	}
	s = t->src;
	x += t->sp.x;
	y += t->sp.y;
	r = &s->r;
	if(t->smask){
		x = r->min.x + ((x - r->min.x) & (Dx(*r)-1));
		y = r->min.y + ((y - r->min.y) & (Dy(*r)-1));
		return fromfmt(t->sfmt, getle(byteaddr(s, Pt(x, y))));
	}
	if(!t->sall){
		r = &s->clipr;
		if(x < r->min.x || x >= r->max.x || y < r->min.y || y >= r->max.y)
			return 0;
		r = &s->r;
	}
	if(s->flags&Frepl){
		x = r->min.x + wrap(x - r->min.x, Dx(*r));
		y = r->min.y + wrap(y - r->min.y, Dy(*r));
	}else if(x < r->min.x || x >= r->max.x || y < r->min.y || y >= r->max.y)
		return 0;
	return getrgba(s, t->sfmt, Pt(x, y));
}

/* bytes 0 and 2 of s, 32 bits apart */
static uvlong
lanes(u32int s)
{
	return (s & 0xFF) | (uvlong)(s & 0xFF0000) << 16;
}

static u32int
blend(uvlong gy, uvlong fy, uvlong a, uvlong b)
{
	return (gy*a + fy*b + (1ULL<<31)) >> 32;
}

/* sample at (u, v), 16.16 texels from sp (§5.3, §5.4) */
static u32int
sample(Tri *t, vlong u, vlong v)
{
	u32int s0, s1, s2, s3;
	uvlong fx, fy, gx, gy, a0, a1, b0, b1, x0, x1;
	uchar *y0, *y1;
	vlong i, j;

	if(!(t->mode&Tsmooth))
		return texel(t, u>>16, v>>16);
	u -= Frac/2;
	v -= Frac/2;
	i = u>>16;
	j = v>>16;
	fx = u & (Frac-1);
	fy = v & (Frac-1);
	gx = Frac - fx;
	gy = Frac - fy;
	if(t->smask){
		/* the four texels of a replicated power-of-2 src, addressed once */
		x0 = (i + t->sx) & (t->sw-1);
		x1 = (x0 + 1) & (t->sw-1);
		y0 = t->sbase + ((j + t->sy) & (t->sh-1))*t->sstride;
		y1 = t->sbase + ((j + t->sy + 1) & (t->sh-1))*t->sstride;
		s0 = fromfmt(t->sfmt, getle(y0 + 4*x0));
		s1 = fromfmt(t->sfmt, getle(y0 + 4*x1));
		s2 = fromfmt(t->sfmt, getle(y1 + 4*x0));
		s3 = fromfmt(t->sfmt, getle(y1 + 4*x1));
	}else{
		s0 = texel(t, i, j);
		s1 = texel(t, i+1, j);
		s2 = texel(t, i, j+1);
		s3 = texel(t, i+1, j+1);
	}
	/*
	 * Each channel is ⌊(2^31 + Σ w·s)/2^32⌋, w = gx·gy, fx·gy, gx·fy,
	 * fx·fy: done as gy·(gx·s0 + fx·s1) + fy·(gx·s2 + fx·s3), the
	 * inner sums two channels at a time, 32 bits apart; each is below
	 * 2^24, so they cannot carry into one another.
	 */
	a0 = gx*lanes(s0) + fx*lanes(s1);
	b0 = gx*lanes(s2) + fx*lanes(s3);
	a1 = gx*lanes(s0>>8) + fx*lanes(s1>>8);
	b1 = gx*lanes(s2>>8) + fx*lanes(s3>>8);
	return blend(gy, fy, a0>>32, b0>>32) << 16
		| blend(gy, fy, a1>>32, b1>>32) << 24
		| blend(gy, fy, a0 & 0xFFFFFFFF, b0 & 0xFFFFFFFF)
		| blend(gy, fy, a1 & 0xFFFFFFFF, b1 & 0xFFFFFFFF) << 8;
}

static int
nbits(uvlong x)
{
	int n;

	n = 0;
	if(x >= 1ULL<<32){ n += 32; x >>= 32; }
	if(x >= 1<<16){ n += 16; x >>= 16; }
	if(x >= 1<<8){ n += 8; x >>= 8; }
	if(x >= 1<<4){ n += 4; x >>= 4; }
	if(x >= 1<<2){ n += 2; x >>= 2; }
	if(x >= 1<<1){ n += 1; x >>= 1; }
	return n + x;
}

/*
 * u in 16.16 from n = ⌊Σλqu⌋ and d = ⌊2^31·Σλq⌋ ≥ 2^31 (m2.md §3):
 * d cut to its top 32 bits, d>>t, then one 64 by 32-bit division.
 */
static vlong
persp1(vlong n, uvlong d, int t)
{
	vlong num;

	if(t <= 31)
		num = (vlong)((uvlong)n << (31-t));
	else
		num = n >> (t-31);
	return fdiv(num, d);
}

/* u and v from nu, nv and their d */
static void
persp2(vlong nu, vlong nv, uvlong d, vlong *u, vlong *v)
{
	int t;

	t = nbits(d) - 32;
	d >>= t;
	*u = persp1(nu, d, t);
	*v = persp1(nv, d, t);
}

/*
 * Near a texel edge, the exact ⌊u⌋ of Σe·q·u / (2^16·Σe·q) at pixel
 * (x, y), for exact nearest sampling. u is within Edge of the exact value.
 */
static vlong
exactu(Tri *t, vlong x, vlong y, vlong u, int k)
{
	Wide w;
	vlong e, f, fl;
	int i;

	fl = u>>16 << 16;
	if((u & (Frac-1)) >= Frac/2)
		fl += Frac;	/* the edge it is near */
	wzero(&w);
	for(i=0; i<3; i++){
		/* in steps: 8c runs out of registers on the whole */
		e = (x - t->x0)*t->ex[i];
		e += (y - t->y0)*t->ey[i];
		e += t->e[i];
		f = k ? t->t[i]->uv.y : t->t[i]->uv.x;
		wmuladd(&w, e, (vlong)t->t[i]->q * f);
		wmuladd(&w, e, -(vlong)t->t[i]->q * fl);
	}
	/* the sign of Σe·q·(u - fl) is that of u - fl, since Σe·q > 0 */
	if(w.l[Nwide-1]>>31)
		return fl - Frac;
	return fl;
}

static void
step(Val *v, uvlong q, uvlong k, uvlong den)
{
	uvlong b;

	/* without a branch: carries look random to a predictor (m2.md §2) */
	b = v->r < k;
	v->r = v->r - k + (den & -b);
	v->q += q + 1 - b;
}

static void
unstep(Val *v, uvlong q, uvlong k, uvlong den)
{
	if(v->r >= den-k){
		v->r -= den-k;
		v->q -= q;
	}else{
		v->r += k;
		v->q -= q+1;
	}
}

static void
split(Val *v, Wide *w, uvlong den)
{
	wdiv(w, den, &v->q, &v->r);
}

static uvlong
mag(vlong a)
{
	return a < 0 ? -(uvlong)a : a;
}

/* ⌊a/den⌋ and the remainder, in 64 bits */
static void
vsplit(Val *v, vlong a, uvlong den)
{
	vlong q;
	int a32, d32, q32, r32;

	if(a == (int)a && den < 1U<<31){
		/* 32-bit division is the cheaper on most machines */
		a32 = a;
		d32 = den;
		q32 = a32/d32;
		r32 = a32%d32;
		if(r32 < 0){
			q32--;
			r32 += d32;
		}
		v->q = (vlong)q32;
		v->r = r32;
		return;
	}
	q = fdiv(a, den);
	v->q = q;
	v->r = a - q*(vlong)den;
}

/* Σ e·f + add, when no product or sum can pass 2^63 */
static vlong
vsum(vlong *e, vlong *f, vlong add)
{
	return e[0]*f[0] + e[1]*f[1] + e[2]*f[2] + add;
}

/*
 * (Σ e·f + add)/den at (x0, y0), and its steps. Small triangles
 * have small e, so the sums usually fit in 64 bits.
 */
static void
setratio(Tri *t, int n, vlong *f, vlong add, uvlong den)
{
	Ratio *p;
	Wide w;
	Val s;
	uvlong m;
	int i;

	p = &t->r[n];
	p->den = den;
	m = mag(f[0]) | mag(f[1]) | mag(f[2]);
	if(t->ebits + nbits(m) + 2 < 63 && mag(add) < 1ULL<<61 && den < 1ULL<<62){
		vsplit(&p->v, vsum(t->e, f, add), den);
		vsplit(&s, vsum(t->ex, f, 0), den);
		p->qx = s.q;
		p->kx = den - s.r;
		vsplit(&s, vsum(t->ey, f, 0), den);
		p->qy = s.q;
		p->ky = den - s.r;
		t->act[t->nact++] = n;
		return;
	}
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->e[i], f[i]);
	waddv(&w, add);
	split(&p->v, &w, den);
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->ex[i], f[i]);
	split(&s, &w, den);
	p->qx = s.q;
	p->kx = den - s.r;
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->ey[i], f[i]);
	split(&s, &w, den);
	p->qy = s.q;
	p->ky = den - s.r;
	t->act[t->nact++] = n;
}

/* rounded to nearest, halves up: (2·Σe·f + A)/2A */
static void
setround(Tri *t, int n, u32int f0, u32int f1, u32int f2)
{
	vlong f[3];

	f[0] = 2*(vlong)f0;
	f[1] = 2*(vlong)f1;
	f[2] = 2*(vlong)f2;
	setratio(t, n, f, t->area, 2*t->area);
}

/*
 * Where edge i lets spans start or end. The centre at x0+k is inside
 * when e + k·ex - bias ≥ 0, bias 0 on a top or left edge (§5.1), else 1.
 */
static void
setbound(Tri *t, int i, int tl)
{
	Bound *b;
	Wide w;
	Val s;
	vlong bias, e, ex, ey;

	b = &t->b[i];
	bias = !tl;
	e = t->e[i];
	ex = t->ex[i];
	ey = t->ey[i];
	if(ex == 0){
		b->kind = Bflat;
		b->e = e - bias;
		b->ey = ey;
		return;
	}
	wzero(&w);
	if(ex > 0){
		/* k ≥ ⌈(bias - e)/ex⌉ = ⌊(bias - e + ex - 1)/ex⌋ */
		b->kind = Bstart;
		b->den = ex;
		if(t->ebits < 61)
			vsplit(&b->k, bias + ex - 1 - e, b->den);
		else{
			waddv(&w, bias + ex - 1);
			wmuladd(&w, e, -1);
			split(&b->k, &w, b->den);
		}
		ey = -ey;
	}else{
		/* k ≤ ⌊(e - bias)/-ex⌋ */
		b->kind = Bend;
		b->den = -ex;
		if(t->ebits < 61)
			vsplit(&b->k, e - bias, b->den);
		else{
			waddv(&w, -bias);
			wmuladd(&w, e, 1);
			split(&b->k, &w, b->den);
		}
	}
	vsplit(&s, ey, b->den);
	b->qy = s.q;
	b->ky = b->den - s.r;
}

/*
 * Move the ratios along the row to x. A step adds qx + f/den,
 * f = den-kx, so n steps right add n·qx + ⌊(r + n·f)/den⌋ to q:
 * one division when n·f cannot overflow, else n steps.
 */
static void
moveto(Tri *t, vlong x)
{
	Ratio *r;
	uvlong f, a, n;
	vlong i;
	int k;

	for(k=0; k<t->nact; k++){
		r = &t->r[t->act[k]];
		if(x > t->x && r->den < 1ULL<<32 && x - t->x < 1LL<<31){
			n = x - t->x;
			f = r->den - r->kx;
			a = r->v.r + n*f;
			r->v.q += n*r->qx + a/r->den;
			r->v.r = a%r->den;
			continue;
		}
		for(i=t->x; i<x; i++)
			step(&r->v, r->qx, r->kx, r->den);
		for(i=t->x; i>x; i--)
			unstep(&r->v, r->qx, r->kx, r->den);
	}
	t->x = x;
}

/*
 * 1: perspective u, v computed at every pixel, exact for nearest
 * sampling, as draw3d's tests want; 0: in pieces (m2.md §5)
 */
int memtriexact;

/*
 * Perspective in pieces (m2.md §5): u at the ends of a piece of at
 * most 16 pixels, linear in between. A piece is halved while
 * |Δu|·|ΔD| > 4·min(D)·¼ texel, which keeps it within ¼ texel of
 * the projective u, inside §5.5's ½.
 */
static int
bent(vlong ua, vlong ub, uvlong da, uvlong db)
{
	uvlong du, dd, m;
	int t;

	du = ua < ub ? ub-ua : ua-ub;
	if(du >= 1ULL<<32)
		return 1;
	t = nbits(da > db ? da : db) - 32;
	if(t > 0){
		da >>= t;
		db >>= t;
	}
	dd = da < db ? db-da : da-db;
	m = da < db ? da : db;
	return du*dd > m*Frac;
}

/* samples at pixels [a, a+l) of a chunk, l a power of 2, from u, v at a and a+l */
static void
piece(Tri *t, u32int *frag, uchar *ok, uvlong *nu, uvlong *nv, uvlong *dd, int a, int l, vlong ua, vlong va, vlong ub, vlong vb)
{
	vlong um, vm, du, dv;
	int i, m, sh;

	if(l > 1 && (bent(ua, ub, dd[a], dd[a+l]) || bent(va, vb, dd[a], dd[a+l]))){
		m = a + l/2;
		persp2(nu[m], nv[m], dd[m], &um, &vm);
		piece(t, frag, ok, nu, nv, dd, a, l/2, ua, va, um, vm);
		piece(t, frag, ok, nu, nv, dd, m, l/2, um, vm, ub, vb);
		return;
	}
	for(sh=0; 1<<sh < l; sh++)
		;
	du = ub - ua;
	dv = vb - va;
	for(i=0; i<l; i++)
		if(ok[a+i])
			frag[a+i] = sample(t, ua + (du*i >> sh), va + (dv*i >> sh));
}

/* the samples of a chunk of n pixels, in pieces */
static void
pieces(Tri *t, u32int *frag, uchar *ok, uvlong *nu, uvlong *nv, uvlong *dd, int n)
{
	vlong ua, va, ub, vb;
	int a, l;

	persp2(nu[0], nv[0], dd[0], &ua, &va);
	for(a=0; a<n-1; a+=l){
		for(l=16; a+l > n-1; l >>= 1)
			;
		persp2(nu[a+l], nv[a+l], dd[a+l], &ub, &vb);
		piece(t, frag, ok, nu, nv, dd, a, l, ua, va, ub, vb);
		ua = ub;
		va = vb;
	}
	if(ok[n-1])
		frag[n-1] = sample(t, ua, va);
}

/* a ratio being stepped along a span, in local variables */
typedef struct Lin Lin;
struct Lin
{
	uvlong	q, r;
	uvlong	qx, kx, den;
};

static void
lin(Lin *l, Ratio *r)
{
	l->q = r->v.q;
	l->r = r->v.r;
	l->qx = r->qx;
	l->kx = r->kx;
	l->den = r->den;
}

static void
lstep(Lin *l)
{
	uvlong b;

	b = l->r < l->kx;
	l->r = l->r - l->kx + (l->den & -b);
	l->q += l->qx + 1 - b;
}

/*
 * A ratio whose values fit in 32 bits at covered pixels: z, c and
 * affine u, v (m2.md §5). With den < 2^32 it is stepped in 32 bits,
 * q modulo 2^32, so 32-bit targets need no runtime calls per pixel.
 */
typedef struct Run Run;
struct Run
{
	int	big;	/* den ≥ 2^32: stepped in l */
	Lin	l;
	u32int	q, r, qx, kx, den;
};

static void
run(Run *a, Ratio *r)
{
	a->big = r->den >= 1ULL<<32;
	lin(&a->l, r);
	a->q = r->v.q;
	a->r = r->v.r;
	a->qx = r->qx;
	a->kx = r->kx;
	a->den = r->den;
}

static void
rstep(Run *a)
{
	u32int b;

	b = a->r < a->kx;
	a->r = a->r - a->kx + (a->den & -b);
	a->q += a->qx + 1 - b;
}

/* the values at the next n pixels, into o */
static void
runs(Run *a, u32int *o, int n)
{
	u32int q, r, qx, kx, den, b;
	int i;

	if(a->big){
		for(i=0; i<n; i++){
			o[i] = a->l.q;
			lstep(&a->l);
		}
		return;
	}
	q = a->q;
	r = a->r;
	qx = a->qx;
	kx = a->kx;
	den = a->den;
	for(i=0; i<n; i++){
		o[i] = q;
		b = r < kx;
		r = r - kx + (den & -b);
		q += qx + 1 - b;
	}
	a->q = q;
	a->r = r;
}

/*
 * The pixels [x, xe) of row y, all covered, in chunks: the depth
 * test, the colours, the samples and the writes each in a loop of
 * their own, so each loop is short and its state stays in registers.
 */
static void
span(Tri *t, vlong y, vlong x, vlong xe)
{
	static Lin zero;
	Run z, cr, cg, cb, ca, u, v;
	Lin pu, pv, d;
	u32int *zf, *frag, (*ch)[Chunk];
	uvlong *nu, *nv, *dd;
	uchar *ok, *dp, *zp;
	u32int zv, zmask, s, c, f, fc, fill;
	vlong uu, vv;
	int i, n, op, zfunc, zwrite, zw, z16, gouraud, tex, frags, isp, exact, dfmt, npass;

	pu = pv = d = zero;
	zf = t->buf->zf;
	frag = t->buf->frag;
	ch = t->buf->ch;
	nu = t->buf->nu;
	nv = t->buf->nv;
	dd = t->buf->dd;
	ok = t->buf->ok;
	op = t->op;
	dfmt = t->dfmt;
	dp = nil;
	if(dfmt != Fgen)
		dp = byteaddr(t->dst, Pt(x, y));
	zp = nil;
	zmask = 0;
	z16 = 0;
	if(t->zb != nil){
		zp = byteaddr(t->zb, Pt(x+t->zoff.x, y+t->zoff.y));
		z16 = t->zb->depth == 16;
		zmask = t->zb->chan == Z24X8 ? ~0xFF : ~0;
		run(&z, &t->r[Rz]);
	}
	zfunc = t->mode&Zfuncmask;
	zwrite = t->mode&Zwrite;
	gouraud = !t->flat;
	if(gouraud){
		run(&cr, &t->r[Rr]);
		if(!t->gray){
			run(&cg, &t->r[Rg]);
			run(&cb, &t->r[Rb]);
			run(&ca, &t->r[Ra]);
		}
	}
	tex = !t->one;
	isp = tex && t->persp;
	exact = isp && memtriexact;
	if(isp){
		lin(&pu, &t->r[Ru]);
		lin(&pv, &t->r[Rv]);
		lin(&d, &t->r[Rd]);
	}else if(tex){
		run(&u, &t->r[Ru]);
		run(&v, &t->r[Rv]);
	}
	c = t->c;
	s = t->s;
	/* the fragment without a texture: the colour is multiplied in later */
	fc = gouraud ? s : mulrgba(s, c);
	frags = tex || gouraud;
	zw = zp != nil && zwrite;

	/* a fill: the same fragment everywhere, no depth */
	if(zp == nil && !tex && !gouraud && dp != nil){
		f = fc;
		if(op == SoverD && f == 0)
			return;
		if(op == S || (op == SoverD && (f&0xFF) == 0xFF)){
			fill = tofmt(dfmt, f);
			for(; x<xe; x++, dp+=4)
				putle(dp, fill);
			return;
		}
	}

	for(; x<xe; x+=n){
		n = xe-x < Chunk ? xe-x : Chunk;

		/* the depth test */
		npass = n;
		if(zp == nil)
			memset(ok, 1, n);
		else if(z16){
			runs(&z, zf, n);
			npass = 0;
			for(i=0; i<n; i++){
				zf[i] >>= 16;
				zv = zp[2*i] | zp[2*i+1]<<8;
				/* zfunc is a set of relations: 1 <, 2 =, 4 > */
				ok[i] = zfunc >> (zf[i] < zv ? 0 : zf[i] == zv ? 1 : 2) & 1;
				npass += ok[i];
			}
		}else{
			runs(&z, zf, n);
			npass = 0;
			for(i=0; i<n; i++){
				zf[i] &= zmask;
				zv = getle(zp+4*i) & zmask;
				ok[i] = zfunc >> (zf[i] < zv ? 0 : zf[i] == zv ? 1 : 2) & 1;
				npass += ok[i];
			}
		}

		/* the fragments: the samples where the test passed, times the colour */
		if(isp && !exact && n >= Short){
			for(i=0; i<n; i++){
				frag[i] = 0;
				nu[i] = pu.q;
				nv[i] = pv.q;
				dd[i] = d.q;
				lstep(&pu);
				lstep(&pv);
				lstep(&d);
			}
			pieces(t, frag, ok, nu, nv, dd, n);
		}else if(isp)
			for(i=0; i<n; i++){
				frag[i] = 0;
				if(ok[i]){
					persp2(pu.q, pv.q, d.q, &uu, &vv);
					if(exact && !(t->mode&Tsmooth)){
						if(((uu+Edge) & (Frac-1)) < 2*Edge)
							uu = exactu(t, x+i, y, uu, 0);
						if(((vv+Edge) & (Frac-1)) < 2*Edge)
							vv = exactu(t, x+i, y, vv, 1);
					}
					frag[i] = sample(t, uu, vv);
				}
				lstep(&pu);
				lstep(&pv);
				lstep(&d);
			}
		else if(tex){
			/* u, v lie between the vertices' 16.16 ints */
			runs(&u, ch[0], n);
			runs(&v, ch[1], n);
			for(i=0; i<n; i++){
				frag[i] = 0;
				if(ok[i])
					frag[i] = sample(t, (int)ch[0][i], (int)ch[1][i]);
			}
		}
		if(gouraud && t->gray){
			runs(&cr, ch[0], n);
			for(i=0; i<n; i++){
				f = ch[0][i] * 0x01010100 | (c & 0xFF);
				frag[i] = mulrgba(f, tex ? frag[i] : fc);
			}
		}else if(gouraud && !cr.big){
			/* den is the same, 2A, for all four */
			for(i=0; i<n; i++){
				f = cr.q<<24 | cg.q<<16 | cb.q<<8 | ca.q;
				frag[i] = mulrgba(f, tex ? frag[i] : fc);
				rstep(&cr);
				rstep(&cg);
				rstep(&cb);
				rstep(&ca);
			}
		}else if(gouraud){
			runs(&cr, ch[0], n);
			runs(&cg, ch[1], n);
			runs(&cb, ch[2], n);
			runs(&ca, ch[3], n);
			for(i=0; i<n; i++){
				f = ch[0][i]<<24 | ch[1][i]<<16 | ch[2][i]<<8 | ch[3][i];
				frag[i] = mulrgba(f, tex ? frag[i] : fc);
			}
		}else if(tex && c != 0xFFFFFFFF)
			for(i=0; i<n; i++)
				frag[i] = mulrgba(frag[i], c);

		/* the writes, colour and depth, in one loop: spans are often short */
		if(npass > 0)
		for(i=0; i<n; i++){
			if(!ok[i])
				continue;
			f = frags ? frag[i] : fc;
			/* discard (Q18): 0 under SoverD changes neither colour nor depth */
			if(f == 0 && op == SoverD)
				continue;
			if(dp != nil){
				if(op == SoverD){
					if((f&0xFF) != 0xFF)
						f = over(f, fromfmt(dfmt, getle(dp+4*i)));
				}else if(op != S)
					f = composite(op, f, fromfmt(dfmt, getle(dp+4*i)));
				putle(dp+4*i, tofmt(dfmt, f));
			}else{
				if(op != S)
					f = composite(op, f, getrgba(t->dst, Fgen, Pt(x+i, y)));
				putrgba(t->dst, Pt(x+i, y), f);
			}
			if(zw){
				if(z16){
					zp[2*i] = zf[i];
					zp[2*i+1] = zf[i]>>8;
				}else
					putle(zp+4*i, zf[i]);
			}
		}
		if(dp != nil)
			dp += 4*n;
		if(zp != nil)
			zp += (z16 ? 2 : 4)*n;
	}
}

/* top or left edge of a clockwise (y down) triangle */
static int
topleft(Vertex *a, Vertex *b)
{
	return b->xy.y < a->xy.y || (b->xy.y == a->xy.y && b->xy.x > a->xy.x);
}

/* the edge function of a→b at (px, py), 28.4; > 0 inside */
static vlong
edge(Vertex *a, Vertex *b, vlong px, vlong py)
{
	vlong e;

	/* in steps: 8c runs out of registers on the whole */
	e = ((vlong)b->xy.x - a->xy.x)*(py - a->xy.y);
	e -= ((vlong)b->xy.y - a->xy.y)*(px - a->xy.x);
	return e;
}

static vlong
min3(vlong a, vlong b, vlong c)
{
	if(b < a)
		a = b;
	return c < a ? c : a;
}

static vlong
max3(vlong a, vlong b, vlong c)
{
	if(b > a)
		a = b;
	return c > a ? c : a;
}

/*
 * r = g = b: with a the same at all three vertices, the colour is
 * stepped as one channel; a ratio of equal values is that value.
 */
static int
gray(u32int c)
{
	return (c>>24) == (c>>16 & 0xFF) && (c>>24) == (c>>8 & 0xFF);
}

/*
 * Whether the affine u, v of a triangle are within ¼ texel of the
 * perspective ones, as m2.md §5.5 allows. At λ inside, they differ
 * by Σλ·(u_i - c)·(q_i/Σλq - 1) for any c: at most Δu/2 · Δq/min q.
 * Small triangles, the most of a mesh, usually are.
 */
static uvlong
spread(vlong a, vlong b, vlong c)
{
	return max3(a, b, c) - min3(a, b, c);
}

static int
nearaffine(Vertex *v)
{
	uvlong lim;

	/* Δu·Δq ≤ min q·Frac/2, divided so that it cannot overflow; Δq > 0 */
	lim = (uvlong)min3(v[0].q, v[1].q, v[2].q) * (Frac/2) / spread(v[0].q, v[1].q, v[2].q);
	return spread(v[0].uv.x, v[1].uv.x, v[2].uv.x) <= lim
		&& spread(v[0].uv.y, v[1].uv.y, v[2].uv.y) <= lim;
}

/* one triangle, clipped to clipr (§5) */
static void
tri1(Tri *t, Vertex *v, Rectangle clipr)
{
	Vertex *a, *b;
	Bound *bd;
	Ratio *r;
	vlong o, x0, x1, y0, y1, y, lo, hi, k, f[3];
	uvlong m;
	int i, front, cull;

	o = edge(&v[0], &v[1], v[2].xy.x, v[2].xy.y);
	if(o == 0)
		return;
	front = (t->mode&Tcw) ? o > 0 : o < 0;
	cull = t->mode&Cullmask;
	if((cull == Noback && !front) || (cull == Nofront && front))
		return;

	/* pixels whose centres lie in the bounding box, clipped */
	x0 = -fdiv(-(min3(v[0].xy.x, v[1].xy.x, v[2].xy.x) - 8), 16);
	x1 = fdiv(max3(v[0].xy.x, v[1].xy.x, v[2].xy.x) - 8, 16) + 1;
	y0 = -fdiv(-(min3(v[0].xy.y, v[1].xy.y, v[2].xy.y) - 8), 16);
	y1 = fdiv(max3(v[0].xy.y, v[1].xy.y, v[2].xy.y) - 8, 16) + 1;
	if(x0 < clipr.min.x) x0 = clipr.min.x;
	if(y0 < clipr.min.y) y0 = clipr.min.y;
	if(x1 > clipr.max.x) x1 = clipr.max.x;
	if(y1 > clipr.max.y) y1 = clipr.max.y;
	if(x0 >= x1 || y0 >= y1)
		return;

	t->t[0] = &v[0];
	t->t[1] = o > 0 ? &v[1] : &v[2];
	t->t[2] = o > 0 ? &v[2] : &v[1];
	t->area = o > 0 ? o : -o;
	t->x0 = x0;
	t->y0 = y0;
	t->x = x0;
	for(i=0; i<3; i++){
		a = t->t[(i+1)%3];
		b = t->t[(i+2)%3];
		t->e[i] = edge(a, b, 16*x0+8, 16*y0+8);
		t->ex[i] = -16*((vlong)b->xy.y - a->xy.y);
		t->ey[i] = 16*((vlong)b->xy.x - a->xy.x);
	}
	m = 0;
	for(i=0; i<3; i++)
		m |= mag(t->e[i]) | mag(t->ex[i]) | mag(t->ey[i]);
	t->ebits = nbits(m);
	for(i=0; i<3; i++)
		setbound(t, i, topleft(t->t[(i+1)%3], t->t[(i+2)%3]));

	t->nact = 0;
	if(t->zb != nil)
		setround(t, Rz, t->t[0]->z, t->t[1]->z, t->t[2]->z);
	t->flat = v[0].c == v[1].c && v[1].c == v[2].c;
	t->c = v[0].c;
	t->gray = !t->flat && gray(v[0].c) && gray(v[1].c) && gray(v[2].c)
		&& (v[0].c & 0xFF) == (v[1].c & 0xFF) && (v[1].c & 0xFF) == (v[2].c & 0xFF);
	if(t->gray)
		setround(t, Rr, t->t[0]->c>>24, t->t[1]->c>>24, t->t[2]->c>>24);
	else if(!t->flat)
		for(i=0; i<4; i++)
			setround(t, Rr+i, t->t[0]->c>>(24-8*i) & 0xFF,
				t->t[1]->c>>(24-8*i) & 0xFF, t->t[2]->c>>(24-8*i) & 0xFF);
	t->one = v[0].uv.x == v[1].uv.x && v[1].uv.x == v[2].uv.x
		&& v[0].uv.y == v[1].uv.y && v[1].uv.y == v[2].uv.y;
	t->persp = !(v[0].q == v[1].q && v[1].q == v[2].q);
	if(t->persp && !memtriexact && nearaffine(v))
		t->persp = 0;
	if(t->one)
		t->s = sample(t, v[0].uv.x, v[0].uv.y);
	else if(!t->persp){
		/* u = Σe·u/A, exactly */
		for(i=0; i<3; i++)
			f[i] = t->t[i]->uv.x;
		setratio(t, Ru, f, 0, t->area);
		for(i=0; i<3; i++)
			f[i] = t->t[i]->uv.y;
		setratio(t, Rv, f, 0, t->area);
	}else{
		for(i=0; i<3; i++)
			f[i] = (vlong)t->t[i]->q * t->t[i]->uv.x;
		setratio(t, Ru, f, 0, t->area);
		for(i=0; i<3; i++)
			f[i] = (vlong)t->t[i]->q * t->t[i]->uv.y;
		setratio(t, Rv, f, 0, t->area);
		for(i=0; i<3; i++)
			f[i] = (vlong)t->t[i]->q << 31;
		setratio(t, Rd, f, 0, t->area);
	}

	for(y=y0; y<y1; y++){
		lo = x0;
		hi = x1;
		for(i=0; i<3; i++){
			bd = &t->b[i];
			k = bd->k.q;
			switch(bd->kind){
			case Bstart:
				if(k >= x1-x0)
					lo = x1;
				else if(k > 0 && x0+k > lo)
					lo = x0+k;
				break;
			case Bend:
				if(k < 0)
					hi = x0;
				else if(k < hi-x0-1)
					hi = x0+k+1;
				break;
			case Bflat:
				if(bd->e < 0)
					hi = x0;
				break;
			}
		}
		if(lo < hi){
			moveto(t, lo);
			span(t, y, lo, hi);
		}
		for(i=0; i<3; i++){
			bd = &t->b[i];
			if(bd->kind == Bflat)
				bd->e += bd->ey;
			else
				step(&bd->k, bd->qy, bd->ky, bd->den);
		}
		for(i=0; i<t->nact; i++){
			r = &t->r[t->act[i]];
			step(&r->v, r->qy, r->ky, r->den);
		}
	}
}

/*
 * The area being drawn (§4.2): the pixels whose centres lie in the
 * bounding box of all n vertices, clipped to dst->r and dst->clipr.
 */
int
memtriarea(Memimage *dst, Vertex *v, int n, Rectangle *rp)
{
	vlong x0, y0, x1, y1;
	Rectangle r;
	int i;

	if(n <= 0)
		return 0;
	x0 = x1 = v[0].xy.x;
	y0 = y1 = v[0].xy.y;
	for(i=1; i<n; i++){
		if(v[i].xy.x < x0) x0 = v[i].xy.x;
		if(v[i].xy.x > x1) x1 = v[i].xy.x;
		if(v[i].xy.y < y0) y0 = v[i].xy.y;
		if(v[i].xy.y > y1) y1 = v[i].xy.y;
	}
	r = Rect(-fdiv(-(x0-8), 16), -fdiv(-(y0-8), 16), fdiv(x1-8, 16)+1, fdiv(y1-8, 16)+1);
	if(Dx(r) <= 0 || Dy(r) <= 0)
		return 0;
	if(!rectclip(&r, dst->r) || !rectclip(&r, dst->clipr))
		return 0;
	*rp = r;
	return 1;
}

static int
pow2(int n)
{
	return n > 0 && (n & (n-1)) == 0;
}

/*
 * Draw par's triangles into par->dst, clipped to clipr; the depth
 * of dst pixel p is at p+zoff in par->zbuf. memltriangles calls
 * this, through memtridraw, with the screen or a layer's backing
 * store as dst.
 */
void
_memtridraw(Memtriparam *par, Rectangle clipr, Point zoff)
{
	Tri t;
	Memimage *s;
	Rectangle reach, k;
	int i;

	if(par->src->flags&Fbuf || par->dst->flags&Fbuf)
		return;
	if(par->zbuf != nil && !(par->zbuf->flags&Fbuf))
		return;
	memset(&t, 0, sizeof t);
	t.buf = malloc(sizeof *t.buf);
	if(t.buf == nil)
		return;
	t.dst = par->dst;
	t.zb = par->zbuf;
	t.src = s = par->src;
	t.sp = par->sp;
	t.zoff = zoff;
	t.mode = par->mode;
	t.op = par->op;
	t.dfmt = pixfmt(t.dst);
	t.sfmt = pixfmt(s);
	/* every texel a 16.16 u, v can reach from sp */
	reach = Rect(t.sp.x-(1<<15)-1, t.sp.y-(1<<15)-1, t.sp.x+(1<<15)+1, t.sp.y+(1<<15)+1);
	t.sall = rectinrect(reach, s->clipr);
	t.smask = t.sall && (s->flags&Frepl) && t.sfmt != Fgen && pow2(Dx(s->r)) && pow2(Dy(s->r));
	t.sfast = t.sfmt != Fgen && (t.smask || !(s->flags&Frepl));
	if(t.sfast){
		k = s->r;
		if(!t.smask && !rectclip(&k, s->clipr))
			k = Rect(s->r.min.x, s->r.min.y, s->r.min.x, s->r.min.y);
		t.sbase = byteaddr(s, k.min);
		t.sstride = s->width*sizeof(u32int);
		t.sw = Dx(k);
		t.sh = Dy(k);
		t.sx = t.sp.x - k.min.x;
		t.sy = t.sp.y - k.min.y;
	}
	for(i=0; i+3<=par->n; i+=3)
		tri1(&t, &par->v[i], clipr);
	free(t.buf);
}

/*
 * Triangles ('T') into dst, an image, not a layer (memltriangles).
 * The depth of dst pixel p is at p - dst->r.min + zbuf->r.min (§2.2).
 */
void
memtriangles(Memimage *dst, Memimage *zbuf, Memimage *src, Point sp, Vertex *v, int n, u32int mode, int op)
{
	Memtriparam par;
	Point zoff;

	par.dst = dst;
	par.zbuf = zbuf;
	par.src = src;
	par.sp = sp;
	par.v = v;
	par.n = n;
	par.mode = mode;
	par.op = op;
	if(memtriarea(dst, v, n, &par.r) == 0)
		return;
	if(hwtriangles(&par))
		return;
	memsync(dst, par.r, Mwrite);
	if(zbuf != nil)
		memsync(zbuf, rectaddpt(par.r, subpt(zbuf->r.min, dst->r.min)), Mwrite);
	memsync(src, src->r, Mread);
	zoff = ZP;
	if(zbuf != nil)
		zoff = subpt(zbuf->r.min, dst->r.min);
	memtridraw(&par, par.r, zoff);
}
