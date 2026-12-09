#define Point OSXPoint
#define Rect OSXRect
#import <Metal/Metal.h>
#undef Point
#undef Rect

#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "mtl-tri.h"

AUTOFRAMEWORK(Foundation)
AUTOFRAMEWORK(Metal)

/*
 * mtltest [-d] [-n n] [-s seed]: mtl-tri.m against memdraw, without a
 * window. The start-up test's tiers, then 'T' into images on the GPU
 * against memdraw's, and with -d every other draw too: 'd' (hwdraw,
 * hwgen, hwcopy), depth clears (hwbufcopy), which must be exact, and
 * lines and polys, which may differ by a pixel on edges (§8.2).
 */

/* the platform, without a window: the first device */
static id<MTLDevice>	dev;
static id<MTLCommandQueue>	q;

void*
mtldevice(void)
{
	NSArray *all;

	if(dev == nil){
		dev = MTLCreateSystemDefaultDevice();
		all = MTLCopyAllDevices();
		if(dev == nil && [all count] > 0)
			dev = all[0];	/* outside the GUI session there is no default */
	}
	return (__bridge void*)dev;
}

void*
mtlqueue(void)
{
	if(q == nil && mtldevice() != nil)
		q = [dev newCommandQueue];
	return (__bridge void*)q;
}

int
mtlwinimg(Memimage *m)
{
	USED(m);
	return 0;
}

extern int memtriexact;

enum
{
	W	= 300,
	H	= 200,
};

static uvlong	seed = 1;

static u32int
rnd(void)
{
	seed ^= seed << 13;
	seed ^= seed >> 7;
	seed ^= seed << 17;
	return seed >> 16;
}

static int
nrnd(int n)
{
	return rnd() % n;
}

static Memimage*
img(Rectangle r, u32int chan)
{
	Memimage *m;
	uchar *b;
	int i, n;

	m = allocmemimage(r, chan);
	if(m == nil)
		sysfatal("allocmemimage: %r");
	n = bytesperline(r, m->depth)*Dy(r);
	b = malloc(n);
	for(i=0; i<n; i++)
		b[i] = rnd();
	if(chan == ARGB32 || chan == ABGR32){
		/* premultiplied, as draw's images are: colour at most alpha */
		for(i=0; i+3<n; i+=4){
			b[i] = b[i] % (b[i+3] + 1);
			b[i+1] = b[i+1] % (b[i+3] + 1);
			b[i+2] = b[i+2] % (b[i+3] + 1);
		}
	}
	if(chan == RGBA32)
		for(i=0; i+3<n; i+=4){
			b[i+1] = b[i+1] % (b[i] + 1);
			b[i+2] = b[i+2] % (b[i] + 1);
			b[i+3] = b[i+3] % (b[i] + 1);
		}
	loadmemimage(m, r, b, n);
	free(b);
	return m;
}

static Memimage*
colour(u32int chan, u32int rgba)
{
	Memimage *m;

	m = allocmemimage(Rect(0, 0, 1, 1), chan);
	if(m == nil)
		sysfatal("allocmemimage: %r");
	m->flags |= Frepl;
	m->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
	memfillcolor(m, rgba);
	return m;
}

/* a copy of m in memory, never on the GPU */
static Memimage*
memcopy(Memimage *m)
{
	Memimage *c;
	int y, n;

	c = allocmemimage(m->r, m->chan);
	if(c == nil)
		sysfatal("allocmemimage: %r");
	memsync(m, m->r, Mread);
	n = bytesperline(m->r, m->depth);
	for(y=m->r.min.y; y<m->r.max.y; y++)
		memmove(byteaddr(c, Pt(m->r.min.x, y)), byteaddr(m, Pt(m->r.min.x, y)), n);
	c->clipr = m->clipr;
	c->flags = m->flags;
	return c;
}

/* m put on the GPU: a 'T' into a pixel of it, the same in a; then both filled alike */
static void
ongpu(Memimage *m, Memimage *a)
{
	Memimage *w;
	Vertex v[3];
	int i;

	w = colour(ARGB32, DWhite);
	memset(v, 0, sizeof v);
	for(i=0; i<3; i++){
		v[i].q = 1;
		v[i].c = ~0;
	}
	v[1].xy.x = 16;
	v[2].xy.y = 16;
	memtriangles(m, nil, w, ZP, v, 3, 0, S);
	freememimage(w);
	if(m->data->hw == nil)
		sysfatal("image not put on the GPU");
	USED(a);
}

/* pixels of a and b that differ in r: in any byte (*nb), and how many in colour or alpha alone */
static long
differ(Memimage *a, Memimage *b, Rectangle r, long *nx, int *worst)
{
	uchar *p, *q;
	int x, y, k, d, n;
	long nd;

	memsync(a, r, Mread);
	memsync(b, r, Mread);
	nd = 0;
	*nx = 0;
	n = a->depth/8;
	for(y=r.min.y; y<r.max.y; y++)
	for(x=r.min.x; x<r.max.x; x++){
		p = byteaddr(a, Pt(x, y));
		q = byteaddr(b, Pt(x, y));
		if(memcmp(p, q, n) == 0)
			continue;
		nd++;
		for(k=0; k<n; k++){
			d = abs(p[k] - q[k]);
			if(d > *worst)
				*worst = d;
		}
		if((a->chan == XRGB32 || a->chan == XBGR32) && memcmp(p, q, 3) == 0)
			(*nx)++;
	}
	return nd;
}

/*
 * Of the pixels where a and b differ in r, those whose pixel in d
 * (the dst before the draw) was premultiplied: memdraw's sums
 * overflow on a colour above its alpha, so the others may differ.
 */
static long
premuldiffer(Memimage *a, Memimage *b, Memimage *d, Rectangle r)
{
	uchar *p, *q, *o;
	int x, y;
	long n;

	if(a->chan != ARGB32 && a->chan != ABGR32)
		return 1;
	if(!rectclip(&r, a->r))
		return 0;
	n = 0;
	for(y=r.min.y; y<r.max.y; y++)
	for(x=r.min.x; x<r.max.x; x++){
		p = byteaddr(a, Pt(x, y));
		q = byteaddr(b, Pt(x, y));
		o = byteaddr(d, Pt(x, y));
		if(memcmp(p, q, 4) != 0 && o[0] <= o[3] && o[1] <= o[3] && o[2] <= o[3])
			n++;
	}
	return n;
}

/* ZAUTO is kept as float (Q38): depths that differ beyond its 24 bits */
static long
zdiffer(Memimage *a, Memimage *b)
{
	u32int p, q;
	int x, y, e;
	long n;

	memsync(a, a->r, Mread);
	n = 0;
	for(y=a->r.min.y; y<a->r.max.y; y++)
	for(x=a->r.min.x; x<a->r.max.x; x++){
		p = *(u32int*)byteaddr(a, Pt(x, y));
		q = *(u32int*)byteaddr(b, Pt(x, y));
		frexp(q/4294967296.0, &e);
		if(fabs((double)p - q) > ldexp(1, e + 32 - 24))
			n++;
	}
	return n;
}

static u32int dchans[] = { ARGB32, XRGB32, ABGR32, XBGR32 };
static u32int schans[] = { XRGB32, RGBA32, RGB24, RGB16, CMAP8 };
static char *opname[] = { "Clear", "DoutS", "SoutD", "SxorD", "DinS", "D", "DatopS", "DoverS",
	"SinD", "SatopD", "S", "SoverD" };

static Rectangle
rrect(void)
{
	Rectangle r;
	int w, h;

	if(nrnd(3) == 0){
		w = 1 + nrnd(20);
		h = 1 + nrnd(20);
	}else{
		w = 1 + nrnd(W);
		h = 1 + nrnd(H);
	}
	r.min.x = nrnd(W) - 20;
	r.min.y = nrnd(H) - 20;
	r.max.x = r.min.x + w;
	r.max.y = r.min.y + h;
	return r;
}

static void
show(Memimage *g, Memimage *m, Rectangle r, Memimage *s, Point sp, Memimage *k, Point mp, Memimage *b)
{
	int x, y, n, j;
	Point q;

	n = 0;
	for(y=r.min.y; y<r.max.y && n<4; y++)
	for(x=r.min.x; x<r.max.x && n<4; x++){
		if(!ptinrect(Pt(x, y), g->r) || memcmp(byteaddr(g, Pt(x, y)), byteaddr(m, Pt(x, y)), g->depth/8) == 0)
			continue;
		n++;
		q = addpt(sp, subpt(Pt(x, y), r.min));
		fprint(2, "  at %P: dst was %08ux, gpu %08ux, memdraw %08ux;", Pt(x, y),
			*(u32int*)byteaddr(b, Pt(x, y)), *(u32int*)byteaddr(g, Pt(x, y)), *(u32int*)byteaddr(m, Pt(x, y)));
		if(ptinrect(q, s->r) || (s->flags&Frepl)){
			if(s->flags&Frepl)
				q = Pt(s->r.min.x + (q.x - s->r.min.x) % Dx(s->r), s->r.min.y + (q.y - s->r.min.y) % Dy(s->r));
			if(ptinrect(q, s->r))
				fprint(2, " src %08ux", *(u32int*)byteaddr(s, q));
		}
		q = addpt(mp, subpt(Pt(x, y), r.min));
		if(k->depth == 8 && ptinrect(q, k->r))
			fprint(2, " mask %02ux", *byteaddr(k, q));
		else if(k->depth == 1 && ptinrect(q, k->r)){
			j = (q.x - k->r.min.x) + (k->r.min.x & 7);
			fprint(2, " mask bit %d", (byteaddr(k, Pt(k->r.min.x, q.y))[j>>3] >> (7 - (j&7))) & 1);
		}else if(k->depth == 32 && ptinrect(q, k->r))
			fprint(2, " mask %08ux", *(u32int*)byteaddr(k, q));
		fprint(2, "\n");
	}
}

/* a has p's colour within a pixel of p */
static int
near(Memimage *a, Point p, uchar *v)
{
	int dx, dy;
	Point q;

	for(dy=-1; dy<=1; dy++)
	for(dx=-1; dx<=1; dx++){
		q = Pt(p.x+dx, p.y+dy);
		if(ptinrect(q, a->r) && memcmp(byteaddr(a, q), v, 3) == 0)
			return 1;
	}
	return 0;
}

/* pixels of a and b that differ with no pixel of the same colour next to them in the other (§8.2's tier) */
static long
farther(Memimage *a, Memimage *b)
{
	int x, y;
	long n;
	Point p;

	n = 0;
	for(y=a->r.min.y; y<a->r.max.y; y++)
	for(x=a->r.min.x; x<a->r.max.x; x++){
		p = Pt(x, y);
		if(memcmp(byteaddr(a, p), byteaddr(b, p), 3) == 0)
			continue;
		if(!near(b, p, byteaddr(a, p)) && !near(a, p, byteaddr(b, p)))
			n++;
	}
	return n;
}

static void
dumpfar(Memimage *a, Memimage *b)
{
	int x, y, n;
	Point p;

	n = 0;
	for(y=a->r.min.y; y<a->r.max.y && n < 5; y++)
	for(x=a->r.min.x; x<a->r.max.x && n < 5; x++){
		p = Pt(x, y);
		if(memcmp(byteaddr(a, p), byteaddr(b, p), 3) == 0)
			continue;
		if(!near(b, p, byteaddr(a, p)) && !near(a, p, byteaddr(b, p))){
			fprint(2, "  %P gpu %08ux memdraw %08ux\n", p, *(u32int*)byteaddr(a, p), *(u32int*)byteaddr(b, p));
			n++;
		}
	}
}

/* -d: every 'd' and depth clear exact; lines and polys within a pixel on edges */
static int
dtest(int n)
{
	Memimage *g, *m, *src[6], *mask[6], *s, *k, *z, *zm, *zs, *before;
	Rectangle r;
	Point p[8];
	char *what;
	long nd, nx, bad, nlp, lpdiff, ntot, xonly, lpfar, npm;
	int i, j, t, worst, op, ci, kind, fail;
	static u32int zchans[] = { Z16, Z24X8, ZAUTO };

	before = nil;
	fail = 0;
	bad = nlp = lpdiff = ntot = xonly = lpfar = npm = 0;
	for(ci=0; ci<nelem(dchans); ci++){
		g = img(Rect(0, 0, W, H), dchans[ci]);
		m = memcopy(g);
		ongpu(g, m);
		memimagedraw(m, Rect(0, 0, 1, 1), memwhite, ZP, memopaque, ZP, S);	/* as ongpu's 'T' */
		memsync(g, g->r, Mread);
		if(differ(g, m, g->r, &nx, &worst) != 0){
			/* ongpu's pixel: make them the same before the draws */
			memimagedraw(m, m->r, g, ZP, memopaque, ZP, S);
		}
		src[0] = colour(ARGB32, rnd()<<16 ^ rnd());
		src[1] = colour(GREY8, rnd()<<16 ^ rnd());
		src[2] = img(Rect(0, 0, W, H), ARGB32);
		src[3] = img(Rect(0, 0, W, H), schans[nrnd(nelem(schans))]);	/* converted for the GPU (Kconv) but XRGB32 */
		src[4] = img(Rect(3, 5, 16, 12), ARGB32);
		src[4]->flags |= Frepl;
		src[4]->clipr = Rect(-1000, -1000, 1000, 1000);
		src[5] = img(Rect(0, 0, W, H), dchans[ci]);
		ongpu(src[5], nil);
		mask[0] = memopaque;
		mask[1] = colour(GREY8, nrnd(256) * 0x01010101);
		mask[2] = img(Rect(0, 0, W, H), GREY1);
		mask[3] = img(Rect(0, 0, W, H), GREY8);
		mask[4] = img(Rect(0, 0, W, H), ARGB32);
		mask[5] = img(Rect(2, 2, 9, 6), GREY4);
		mask[5]->flags |= Frepl;
		mask[5]->clipr = Rect(-1000, -1000, 1000, 1000);
		for(i=0; i<n; i++){
			kind = nrnd(10);
			worst = 0;
			if(kind < 7){
				/* 'd' */
				r = rrect();
				op = nrnd(12);
				if(nrnd(4) == 0)
					op = nrnd(2) ? S : SoverD;
				s = src[nrnd(6)];
				k = mask[nrnd(6)];
				if(nrnd(3) == 0)
					k = memopaque;
				p[0] = Pt(nrnd(W) - 30, nrnd(H) - 30);
				p[1] = Pt(nrnd(W) - 30, nrnd(H) - 30);
				if(nrnd(4) == 0){
					/* a copy: S, same format, whole mask */
					s = src[5];
					k = memopaque;
					op = S;
				}
				if(before == nil || before->chan != m->chan){
					freememimage(before);
					before = memcopy(m);
				}else
					memimagedraw(before, before->r, m, ZP, memopaque, ZP, S);
				memimagedraw(g, r, s, p[0], k, p[1], op);
				memimagedraw(m, r, s, p[0], k, p[1], op);
				what = "d";
				nd = differ(g, m, g->r, &nx, &worst);
				ntot++;
				if(nd != nx && premuldiffer(g, m, before, r) == 0){
					/* only where the dst was not premultiplied */
					npm++;
					memimagedraw(m, m->r, g, ZP, memopaque, ZP, S);
				}else if(nd != nx){
					fail++;
					if(bad++ < 10)
						fprint(2, "d %s to %s: %R from %s at %P, mask %s at %P, %s: %ld pixels differ (worst %d)\n",
							chantostr(malloc(32), dchans[ci]), opname[op], r,
							chantostr(malloc(32), s->chan), p[0], chantostr(malloc(32), k->chan), p[1],
							(s->flags&Frepl) ? "repl" : "", nd - nx, worst);
					if(getenv("mtltestshow") != nil)
						show(g, m, r, s, p[0], k, p[1], before);
					memimagedraw(m, m->r, g, ZP, memopaque, ZP, S);	/* go on from the same pixels */
				}else if(nx)
					xonly += nx;
			}else{
				/* a line or a poly, of one colour */
				s = colour(ARGB32, (rnd()<<16 ^ rnd()) | 0xFF);
				op = nrnd(2) ? S : SoverD;
				if(kind == 7){
					for(j=0; j<2; j++)
						p[j] = Pt(nrnd(W+40) - 20, nrnd(H+40) - 20);
					j = nrnd(2) ? Enddisc : Endsquare;
					t = nrnd(4);
					memimageline(g, p[0], p[1], Enddisc, j, t, s, ZP, op);
					memimageline(m, p[0], p[1], Enddisc, j, t, s, ZP, op);
				}else{
					j = 3 + nrnd(5);
					for(t=0; t<j; t++)
						p[t] = Pt(nrnd(W+40) - 20, nrnd(H+40) - 20);
					memfillpoly(g, p, j, ~0, s, ZP, op);
					memfillpoly(m, p, j, ~0, s, ZP, op);
				}
				freememimage(s);
				nd = differ(g, m, g->r, &nx, &worst);
				nlp++;
				lpdiff += nd;
				if(nd){
					long f;

					f = farther(g, m);
					lpfar += f;
					if(f && getenv("mtltestshow") != nil){
						fprint(2, "%s %s %s: %ld far\n", kind == 7 ? "line" : "poly", chantostr(malloc(32), dchans[ci]), op == S ? "S" : "SoverD", f);
						for(t=0; t<(kind == 7 ? 2 : j); t++)
							fprint(2, " %P", p[t]);
						fprint(2, "\n");
						dumpfar(g, m);
					}
				}
				if(nd)
					memimagedraw(m, m->r, g, ZP, memopaque, ZP, S);
			}
		}
		for(i=0; i<6; i++){
			freememimage(src[i]);
			if(i > 0)
				freememimage(mask[i]);
		}
		freememimage(g);
		freememimage(m);
	}

	/* depth clears: a depth image on the GPU, cleared there */
	for(ci=0; ci<nelem(zchans); ci++){
		Vertex v[3];

		z = img(Rect(0, 0, W, H), zchans[ci]);
		z->flags |= Fbuf;
		zm = memcopy(z);
		zm->flags |= Fbuf;
		g = img(Rect(0, 0, W, H), ARGB32);
		s = colour(ARGB32, DWhite);
		memset(v, 0, sizeof v);
		for(i=0; i<3; i++){
			v[i].q = 1;
			v[i].c = ~0;
		}
		v[1].xy.x = 16;
		v[2].xy.y = 16;
		memtriangles(g, z, s, ZP, v, 3, Zalways, S);	/* puts z on the GPU, unchanged */
		for(i=0; i<20; i++){
			zs = allocmemimage(Rect(0, 0, 1, 1), zchans[ci]);
			zs->flags |= Frepl|Fbuf;
			zs->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
			memfillcolor(zs, rnd()<<16 ^ rnd());
			r = rrect();
			membufcopy(z, r, zs, ZP);
			membufcopy(zm, r, zs, ZP);
			freememimage(zs);
			worst = 0;
			nd = zchans[ci] == ZAUTO ? zdiffer(z, zm) : differ(z, zm, z->r, &nx, &worst);
			ntot++;
			if(nd){
				fail++;
				fprint(2, "depth clear %s %R: %ld differ (worst %d)\n",
					chantostr(malloc(32), zchans[ci]), r, nd, worst);
			}
		}
		freememimage(z);
		freememimage(zm);
		freememimage(g);
		freememimage(s);
	}
	print("d: %ld draws and depth clears, %d not exact", ntot, fail);
	if(xonly)
		print(" (x bytes alone differ on %ld pixels)", xonly);
	if(npm)
		print(", %ld off only where the dst was not premultiplied", npm);
	print("; lines and polys: %ld, %ld pixels differ in all, %ld not within a pixel\n", nlp, lpdiff, lpfar);
	return fail;
}

/* 'T' against memdraw: coverage and colour, as §5.5's tiers allow */
static int	tfeat = ~0;
static int	exactref;	/* -e: the reference is memdraw's exact path */
	/* -t: 1 depth, 2 perspective, 4 texture, 8 bilinear, 16 SoverD, 32 colour */

static void
ttest(int n)
{
	Memimage *g, *m, *s, *z, *zm, *tex;
	Vertex v[3*16];
	Rectangle r;
	long nd, nx, ncov, ncol, npix;
	int i, j, k, worst, zi, mode, x, y, d, c;
	uchar *p, *q;
	static u32int zchans[] = { Z16, Z24X8, ZAUTO };

	ncov = ncol = npix = 0;
	worst = 0;
	tex = img(Rect(0, 0, 64, 64), ARGB32);
	for(i=0; i<n; i++){
		g = img(Rect(0, 0, W, H), dchans[nrnd(2)]);
		m = memcopy(g);
		zi = (tfeat&1) ? nrnd(4) - 1 : -1;
		z = zm = nil;
		if(zi >= 0){
			z = img(Rect(0, 0, W, H), zchans[zi]);
			zm = memcopy(z);
		}
		s = tex;
		if(!(tfeat&4) || nrnd(3) == 0){
			s = colour(ARGB32, rnd()<<16 ^ rnd());
		}else{
			tex->flags &= ~Frepl;
			tex->clipr = tex->r;
			if(nrnd(2)){
				tex->flags |= Frepl;
				tex->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
			}
		}
		mode = ((tfeat&8) && nrnd(2) ? Tsmooth : 0) | (zi >= 0 ? (nrnd(8) | Zwrite) : 0);
		for(j=0; j<nelem(v); j++){
			memset(&v[j], 0, sizeof v[j]);
			v[j].xy.x = nrnd(16*(W+100)) - 16*50;
			v[j].xy.y = nrnd(16*(H+100)) - 16*50;
			v[j].z = rnd()<<16 ^ rnd();
			v[j].q = (tfeat&2) ? 1 + nrnd(1<<20) : 1;
			v[j].c = (tfeat&32) ? rnd()<<16 ^ rnd() : ~0;
			v[j].uv = Pt(nrnd(64<<16) - (16<<16), nrnd(64<<16) - (16<<16));
		}
		k = (tfeat&16) && nrnd(2) ? SoverD : S;
		memtriangles(g, z, s, ZP, v, nelem(v), mode, k);
		/* memdraw's: the reference never on the GPU */
		{
			Memtriparam par;

			par.dst = m;
			par.zbuf = zm;
			par.src = s;
			par.sp = ZP;
			par.v = v;
			par.n = nelem(v);
			par.mode = mode;
			par.op = k;
			if(memtriarea(m, v, nelem(v), &par.r)){
				memsync(s, s->r, Mread);
				memtriexact = exactref;
				memtridraw(&par, par.r, ZP);
				memtriexact = 0;
			}
		}
		r = g->r;
		nd = differ(g, m, r, &nx, &d);
		npix += Dx(r)*Dy(r);
		for(y=r.min.y; y<r.max.y && nd; y++)
		for(x=r.min.x; x<r.max.x; x++){
			p = byteaddr(g, Pt(x, y));
			q = byteaddr(m, Pt(x, y));
			c = 0;
			for(j=0; j<3; j++)
				if(abs(p[j] - q[j]) > c)
					c = abs(p[j] - q[j]);
			if(c > 8)
				ncov++;	/* not colour rounding: coverage, depth or u, v */
			else if(c > mtltest.cbound)
				ncol++;
			if(c <= 8 && c > worst)
				worst = c;
		}
		if(s != tex)
			freememimage(s);
		freememimage(g);
		freememimage(m);
		if(z != nil){
			freememimage(z);
			freememimage(zm);
		}
	}
	freememimage(tex);
	print("T: %d calls; of %ld pixels, %ld differ by more than 8 (coverage, depth, texel), %ld by more than %d (colour), worst small difference %d\n",
		n, npix, ncov, ncol, mtltest.cbound, worst);
}

/* -b: time what a frame does on a W×H image, each step waited for (a 1-pixel read back) */
static void
bench(int w, int h)
{
	Memimage *g, *z, *zf, *bg, *tex, *g2;
	Vertex *v;
	vlong t;
	int i, j, n, k;
	double ms[6], gs[6], g0;
	char *what[] = { "fill", "depth clear", "'T' 2304 tris, textured, depth", "copy", "'T' no depth", "'T' flat colour" };

	g = img(Rect(0, 0, w, h), XRGB32);
	g2 = img(Rect(0, 0, w, h), XRGB32);
	z = img(Rect(0, 0, w, h), ZAUTO);
	z->flags |= Fbuf;
	zf = allocmemimage(Rect(0, 0, 1, 1), ZAUTO);
	zf->flags |= Frepl|Fbuf;
	zf->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
	memfillcolor(zf, 0xFFFFFFFF);
	bg = colour(XRGB32, 0x203040FF);
	tex = img(Rect(0, 0, 64, 64), ARGB32);
	n = 6912;
	v = malloc(n*sizeof v[0]);
	for(i=0; i<n; i+=3){
		int cx = nrnd(w), cy = nrnd(h);
		for(j=0; j<3; j++){
			memset(&v[i+j], 0, sizeof v[0]);
			v[i+j].xy = Pt(16*(cx + nrnd(80) - 40), 16*(cy + nrnd(80) - 40));
			v[i+j].z = rnd()<<16;
			v[i+j].q = 0x80000000 + nrnd(1<<30);
			v[i+j].uv = Pt(nrnd(64<<16), nrnd(64<<16));
			v[i+j].c = ~0;
		}
	}
	ongpu(g, nil);
	ongpu(g2, nil);
	memset(ms, 0, sizeof ms);
	memset(gs, 0, sizeof gs);
	for(k=0; k<20; k++){
		for(i=0; i<6; i++){
			memsync(g, Rect(0, 0, 1, 1), Mread);
			g0 = mtltest.gpu;
			t = nsec();
			switch(i){
			case 0: memimagedraw(g, g->r, bg, ZP, memopaque, ZP, SoverD); break;
			case 1: membufcopy(z, z->r, zf, ZP); break;
			case 2: memtriangles(g, z, tex, ZP, v, n, Zless|Zwrite|Tsmooth, SoverD); break;
			case 3: memimagedraw(g2, g2->r, g, ZP, memopaque, ZP, S); break;
			case 4: memtriangles(g, nil, tex, ZP, v, n, Tsmooth, SoverD); break;
			case 5: memtriangles(g, nil, bg, ZP, v, n, 0, S); break;
			}
			memsync(i == 1 ? z : i == 3 ? g2 : g, Rect(0, 0, 1, 1), Mread);
			if(k > 0){
				ms[i] += (nsec() - t)/1e6;
				gs[i] += (mtltest.gpu - g0)*1e3;
			}
		}
	}
	for(i=0; i<6; i++)
		print("%s: %.2f ms, GPU %.2f ms\n", what[i], ms[i]/19, gs[i]/19);

	/* steps alone, 50 at a time, one read back at the end */
	for(i=0; i<4; i++){
		g0 = mtltest.gpu;
		t = nsec();
		for(k=0; k<50; k++)
			switch(i){
			case 0: memimagedraw(g, g->r, bg, ZP, memopaque, ZP, SoverD); break;
			case 1: membufcopy(z, z->r, zf, ZP); break;
			case 2: memimagedraw(g2, g2->r, g, ZP, memopaque, ZP, S); break;
			case 3: memtriangles(g, nil, bg, ZP, v, n, 0, S); break;
			}
		memsync(i == 1 ? z : i == 2 ? g2 : g, Rect(0, 0, 1, 1), Mread);
		print("50 × %s: %.2f ms each, GPU %.2f ms\n", i == 0 ? "fill" : i == 1 ? "depth clear" : i == 2 ? "copy" : "'T' flat",
			(nsec() - t)/1e6/50, (mtltest.gpu - g0)*1e3/50);
	}

	/* frames as tri3d draws them, one read back at the end */
	for(j=0; j<4; j++){
		g0 = mtltest.gpu;
		t = nsec();
		for(k=0; k<20; k++){
			if(j&1)
				memimagedraw(g, g->r, bg, ZP, memopaque, ZP, SoverD);
			if(j&2)
				membufcopy(z, z->r, zf, ZP);
			memtriangles(g, (j&2) ? z : nil, tex, ZP, v, n, Zless|Zwrite|Tsmooth, SoverD);
			memimagedraw(g2, g2->r, g, ZP, memopaque, ZP, S);
		}
		memsync(g2, Rect(0, 0, 1, 1), Mread);
		print("frame (%s%s'T', copy): %.2f ms, GPU %.2f ms\n", (j&1) ? "fill, " : "", (j&2) ? "depth clear, " : "",
			(nsec() - t)/1e6/20, (mtltest.gpu - g0)*1e3/20);
	}
}

void
main(int argc, char **argv)
{
	int dflag, bflag, n, i;
	char *names[] = { "Z16", "Z24X8", "ZAUTO" };

	dflag = bflag = 0;
	n = 200;
	ARGBEGIN{
	case 'd':
		dflag = 1;
		break;
	case 'b':
		bflag = 1;
		break;
	case 'n':
		n = atoi(EARGF(sysfatal("usage")));
		break;
	case 'e':
		exactref = 1;
		break;
	case 't':
		tfeat = strtol(EARGF(sysfatal("usage")), nil, 0);
		break;
	case 's':
		seed = strtoull(EARGF(sysfatal("usage")), nil, 0);
		break;
	default:
		fprint(2, "usage: mtltest [-d] [-n n] [-s seed]\n");
		exits("usage");
	}ARGEND
	USED(argv);

	memimageinit();
	if(!mtlinit())
		sysfatal("metal: off (%s)", mtltest.renderer);
	print("%s: coverage %s\n", mtltest.renderer,
		mtltest.coverage == 2 ? "exact" : mtltest.coverage == 1 ? "exactly one" : "gaps");
	for(i=0; i<3; i++)
		print("%s %s, worst %.2f of silver, %ld pixels\n", names[i], mtltest.tier[i], mtltest.worst[i], mtltest.npix[i]);
	print("bilinear: sampler %s (worst %d)\n", mtltest.ctier, mtltest.bilinear);
	if(bflag){
		bench(1920, 1144);
		exits(nil);
	}
	ttest(n);
	if(dflag && dtest(n))
		exits("not exact");
	exits(nil);
}
