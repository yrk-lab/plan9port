#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include <memlayer.h>

/*
 * Video ('V') into a layer: its visible pieces go to the screen,
 * which may be a layer itself, and the obscured ones to the backing
 * store. The planes are never layers.
 */

typedef struct Lyuv Lyuv;
struct Lyuv
{
	Memyuvparam	par;	/* in the layer's coordinates */
	Memlayer	*dl;
};

static void	lyuv(Memimage*, Rectangle, Memyuvparam*);

static void
lyuvop(Memimage *img, Rectangle screenr, Rectangle clipr, void *etc, int insave)
{
	Lyuv *d;
	Memyuvparam par;
	Rectangle r;

	d = etc;
	if(insave && d->dl->save == nil)
		return;
	r = screenr;
	if(!rectclip(&r, clipr))
		return;
	par = d->par;
	par.dst = img;
	if(insave){
		/* the backing store is in the layer's coordinates */
		memyuvdraw(&par, rectsubpt(r, d->dl->delta));
		return;
	}
	par.r = rectaddpt(par.r, d->dl->delta);
	lyuv(img, r, &par);
}

/* the part clipr of the picture into dst, a layer or not */
static void
lyuv(Memimage *dst, Rectangle clipr, Memyuvparam *par)
{
	Lyuv d;

	if(!rectclip(&clipr, dst->r) || !rectclip(&clipr, dst->clipr))
		return;
	par->dst = dst;
	if(dst->layer == nil){
		memyuvdraw(par, clipr);
		return;
	}
	d.par = *par;
	d.dl = dst->layer;
	clipr = rectaddpt(clipr, d.dl->delta);
	_memlayerop(lyuvop, dst, clipr, clipr, &d);
}

void
memlyuv(Memimage *dst, Rectangle r, Memimage *y, Memimage *u, Memimage *v, Rectangle sr, int flags, int op)
{
	Memyuvparam par;

	if(dst->layer == nil){
		memyuv(dst, r, y, u, v, sr, flags, op);
		return;
	}
	if(!memyuvok(y, u, v))
		return;
	if(sr.min.x >= sr.max.x || sr.min.y >= sr.max.y)
		return;
	par.dst = dst;
	par.y = y;
	par.u = u;
	par.v = v;
	par.r = r;
	par.sr = sr;
	par.flags = flags;
	par.op = op;
	lyuv(dst, r, &par);
}
