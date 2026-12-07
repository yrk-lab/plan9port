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
 * are those of the exact definition, bit for bit.
 */

typedef struct Val Val;
typedef struct Ratio Ratio;
typedef struct Tri Tri;

struct Val
{
	uvlong	q;	/* floor, modulo 2^64 */
	uvlong	r;	/* remainder, 0 ≤ r < den */
};

struct Ratio
{
	Val	v;	/* at the pixel */
	Val	row;	/* at the start of the row */
	uvlong	qx, kx;	/* one pixel right adds qx + (den-kx)/den */
	uvlong	qy, ky;	/* one row down */
	uvlong	den;
};

enum
{
	Rz,
	Rr, Rg, Rb, Ra,
	Ru,
	Rv,
	Rd,	/* perspective: ⌊2^31·Σλq⌋; Ru, Rv are then ⌊Σλqu⌋ */
	Nratio,

	Frac	= 1<<16,
	Edge	= 8,	/* perspective u within this of a texel edge is checked */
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

	Vertex	*t[3];	/* clockwise on screen (y down) */
	vlong	e[3];	/* edge functions, e[i] opposite t[i] */
	vlong	ex[3];	/* their steps */
	vlong	ey[3];
	int	tl[3];	/* top or left edge */
	uvlong	area;	/* twice the area, 28.4² */

	int	persp;
	int	one;	/* u, v constant: one sample */
	int	flat;	/* c constant */
	u32int	c;
	u32int	s;	/* the sample, when one */

	Ratio	r[Nratio];
	int	act[Nratio];	/* the ratios in use */
	int	nact;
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
	case D:	fs = 0; fd = 255; break;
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

/* the pixel at p as premultiplied 0xRRGGBBAA; alpha 255 without an alpha channel */
static u32int
getrgba(Memimage *i, Point p)
{
	u32int v;

	switch(i->chan){
	case RGBA32:
		return getle(byteaddr(i, p));
	case ARGB32:
		v = getle(byteaddr(i, p));
		return v<<8 | v>>24;
	case XRGB32:
		return getle(byteaddr(i, p))<<8 | 0xFF;
	default:
		return _imgtorgba(i, _pixelbits(i, p));
	}
}

static void
putrgba(Memimage *i, Point p, u32int v)
{
	uchar *a;
	int d, sh, n;
	u32int m;

	a = byteaddr(i, p);
	switch(i->chan){
	case RGBA32:
		putle(a, v);
		return;
	case ARGB32:
		putle(a, v>>8 | v<<24);
		return;
	case XRGB32:
		putle(a, v>>8);
		return;
	}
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

	s = t->src;
	x += t->sp.x;
	y += t->sp.y;
	r = &s->clipr;
	if(x < r->min.x || x >= r->max.x || y < r->min.y || y >= r->max.y)
		return 0;
	r = &s->r;
	if(s->flags&Frepl){
		x = r->min.x + wrap(x - r->min.x, Dx(*r));
		y = r->min.y + wrap(y - r->min.y, Dy(*r));
	}else if(x < r->min.x || x >= r->max.x || y < r->min.y || y >= r->max.y)
		return 0;
	return getrgba(s, Pt(x, y));
}

/* sample at (u, v), 16.16 texels from sp (§5.3, §5.4) */
static u32int
sample(Tri *t, vlong u, vlong v)
{
	u32int s[4], r;
	uvlong fx, fy, gx, gy, w[4], a;
	vlong i, j;
	int k, n;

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
	s[0] = texel(t, i, j);
	s[1] = texel(t, i+1, j);
	s[2] = texel(t, i, j+1);
	s[3] = texel(t, i+1, j+1);
	w[0] = gx*gy;
	w[1] = fx*gy;
	w[2] = gx*fy;
	w[3] = fx*fy;
	r = 0;
	for(k=24; k>=0; k-=8){
		a = 1ULL<<31;
		for(n=0; n<4; n++)
			a += w[n] * (s[n]>>k & 0xFF);
		r |= (u32int)(a>>32) << k;
	}
	return r;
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
 * d cut to its top 32 bits, one 64 by 32-bit division.
 */
static vlong
persp(vlong n, uvlong d)
{
	int t;
	vlong num;

	t = nbits(d) - 32;
	d >>= t;
	if(t <= 31)
		num = (vlong)((uvlong)n << (31-t));
	else
		num = n >> (t-31);
	return fdiv(num, d);
}

/*
 * Near a texel edge, the exact ⌊u⌋ of Σe·q·u / (2^16·Σe·q), from
 * the edge functions e at the pixel, for exact nearest sampling.
 * u is within Edge of the exact value.
 */
static vlong
exactu(Tri *t, vlong *e, vlong u, int k)
{
	Wide w;
	vlong f, fl;
	int i;

	fl = u>>16 << 16;
	if((u & (Frac-1)) >= Frac/2)
		fl += Frac;	/* the edge it is near */
	wzero(&w);
	for(i=0; i<3; i++){
		f = k ? t->t[i]->uv.y : t->t[i]->uv.x;
		wmuladd(&w, e[i], (vlong)t->t[i]->q * f);
		wmuladd(&w, e[i], -(vlong)t->t[i]->q * fl);
	}
	/* the sign of Σe·q·(u - fl) is that of u - fl, since Σe·q > 0 */
	if(w.l[Nwide-1]>>31)
		return fl - Frac;
	return fl;
}

static void
step(Val *v, uvlong q, uvlong k, uvlong den)
{
	if(v->r >= k){
		v->r -= k;
		v->q += q+1;
	}else{
		v->r += den-k;
		v->q += q;
	}
}

/* (Σ e·f + add)/den at the first pixel, and its steps */
static void
setratio(Tri *t, int n, vlong *f, vlong add, uvlong den)
{
	Ratio *p;
	Wide w;
	uvlong r;
	int i;

	p = &t->r[n];
	p->den = den;
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->e[i], f[i]);
	waddv(&w, add);
	wdiv(&w, den, &p->v.q, &p->v.r);
	p->row = p->v;
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->ex[i], f[i]);
	wdiv(&w, den, &p->qx, &r);
	p->kx = den - r;
	wzero(&w);
	for(i=0; i<3; i++)
		wmuladd(&w, t->ey[i], f[i]);
	wdiv(&w, den, &p->qy, &r);
	p->ky = den - r;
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
	return ((vlong)b->xy.x - a->xy.x)*(py - a->xy.y) - ((vlong)b->xy.y - a->xy.y)*(px - a->xy.x);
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

static int
ztest(int f, u32int a, u32int b)	/* a: fragment, b: buffer */
{
	if(a < b)
		return f & Zless;
	if(a == b)
		return f & Zequal;
	return f & Zgreater;
}

/* one fragment at p, with z, colour c and the edge functions e */
static void
frag(Tri *t, Point p, u32int z, u32int c, vlong *e)
{
	uchar *zp;
	u32int zf, s, f, d;
	vlong u, v;
	Ratio *r;

	zp = nil;
	zf = 0;
	if(t->zb != nil){
		zp = byteaddr(t->zb, addpt(p, t->zoff));
		if(t->zb->depth == 16){
			zf = z>>16;
			d = zp[0] | zp[1]<<8;
		}else{
			zf = z;
			d = getle(zp);
			if(t->zb->chan == Z24X8){
				zf &= ~0xFF;
				d &= ~0xFF;
			}
		}
		if(!ztest(t->mode&Zfuncmask, zf, d))
			return;
	}
	if(t->one)
		s = t->s;
	else{
		r = t->r;
		if(t->persp){
			u = persp(r[Ru].v.q, r[Rd].v.q);
			v = persp(r[Rv].v.q, r[Rd].v.q);
			if(!(t->mode&Tsmooth)){
				if(((u+Edge) & (Frac-1)) < 2*Edge)
					u = exactu(t, e, u, 0);
				if(((v+Edge) & (Frac-1)) < 2*Edge)
					v = exactu(t, e, v, 1);
			}
		}else{
			u = (vlong)r[Ru].v.q;
			v = (vlong)r[Rv].v.q;
		}
		s = sample(t, u, v);
	}
	f = mulrgba(s, c);
	/* discard (Q18) */
	if(t->op == SoverD && f == 0)
		return;
	if(t->op != S)
		f = composite(t->op, f, getrgba(t->dst, p));
	putrgba(t->dst, p, f);
	if(zp != nil && (t->mode&Zwrite)){
		if(t->zb->depth == 16){
			zp[0] = zf;
			zp[1] = zf>>8;
		}else
			putle(zp, zf);
	}
}

/* one triangle, clipped to clipr (§5) */
static void
tri1(Tri *t, Vertex *v, Rectangle clipr)
{
	Ratio *r;
	Vertex *a, *b;
	vlong o, x0, x1, y0, y1, E[3], Erow[3], f[3];
	vlong px, py;
	u32int z, c;
	int i, k, front, cull, in;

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
	for(i=0; i<3; i++){
		a = t->t[(i+1)%3];
		b = t->t[(i+2)%3];
		t->e[i] = edge(a, b, 16*x0+8, 16*y0+8);
		t->ex[i] = -16*((vlong)b->xy.y - a->xy.y);
		t->ey[i] = 16*((vlong)b->xy.x - a->xy.x);
		t->tl[i] = topleft(a, b);
	}

	t->nact = 0;
	if(t->zb != nil)
		setround(t, Rz, t->t[0]->z, t->t[1]->z, t->t[2]->z);
	t->flat = v[0].c == v[1].c && v[1].c == v[2].c;
	t->c = v[0].c;
	if(!t->flat)
		for(k=0; k<4; k++)
			setround(t, Rr+k, t->t[0]->c>>(24-8*k) & 0xFF,
				t->t[1]->c>>(24-8*k) & 0xFF, t->t[2]->c>>(24-8*k) & 0xFF);
	t->one = v[0].uv.x == v[1].uv.x && v[1].uv.x == v[2].uv.x
		&& v[0].uv.y == v[1].uv.y && v[1].uv.y == v[2].uv.y;
	t->persp = !(v[0].q == v[1].q && v[1].q == v[2].q);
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

	for(i=0; i<3; i++)
		Erow[i] = t->e[i];
	for(py=y0; py<y1; py++){
		for(i=0; i<3; i++)
			E[i] = Erow[i];
		for(k=0; k<t->nact; k++){
			r = &t->r[t->act[k]];
			r->v = r->row;
		}
		for(px=x0; px<x1; px++){
			in = 1;
			for(i=0; i<3; i++)
				if(E[i] < 0 || (E[i] == 0 && !t->tl[i]))
					in = 0;
			if(in){
				z = t->r[Rz].v.q;
				c = t->c;
				if(!t->flat)
					c = (u32int)t->r[Rr].v.q<<24 | (u32int)t->r[Rg].v.q<<16
						| (u32int)t->r[Rb].v.q<<8 | (u32int)t->r[Ra].v.q;
				frag(t, Pt(px, py), z, c, E);
			}
			for(i=0; i<3; i++)
				E[i] += t->ex[i];
			for(k=0; k<t->nact; k++){
				r = &t->r[t->act[k]];
				step(&r->v, r->qx, r->kx, r->den);
			}
		}
		for(i=0; i<3; i++)
			Erow[i] += t->ey[i];
		for(k=0; k<t->nact; k++){
			r = &t->r[t->act[k]];
			step(&r->row, r->qy, r->ky, r->den);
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

/*
 * Draw par's triangles into par->dst, clipped to clipr; the depth
 * of dst pixel p is at p+zoff in par->zbuf. libmemlayer calls this
 * with the screen or the backing store as dst.
 */
void
_memtri(Memtriparam *par, Rectangle clipr, Point zoff)
{
	Tri t;
	int i;

	if(par->src->flags&Fbuf || par->dst->flags&Fbuf)
		return;
	if(par->zbuf != nil && !(par->zbuf->flags&Fbuf))
		return;
	memset(&t, 0, sizeof t);
	t.dst = par->dst;
	t.zb = par->zbuf;
	t.src = par->src;
	t.sp = par->sp;
	t.zoff = zoff;
	t.mode = par->mode;
	t.op = par->op;
	for(i=0; i+3<=par->n; i+=3)
		tri1(&t, &par->v[i], clipr);
}

void
_memtriangles(Memtriparam *par)
{
	Point zoff;

	zoff = ZP;
	if(par->zbuf != nil)
		zoff = subpt(par->zbuf->r.min, par->dst->r.min);
	_memtri(par, par->r, zoff);
}
