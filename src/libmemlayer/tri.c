#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include <memlayer.h>

/*
 * Triangles ('T') into a layer, as memdraw draws into one: the
 * visible pieces on the screen, the obscured ones in the backing
 * store. The depth buffer is not a layer: the depth of dst pixel p
 * stays at p - dst->r.min + zbuf->r.min, in dst's own coordinates.
 */

typedef struct Ltri Ltri;
struct Ltri
{
	Memtriparam	par;	/* in dst's coordinates */
	Vertex	*sv;	/* the vertices in screen coordinates */
	Point	zoff;	/* dst pixel + zoff is its depth */
	Memlayer	*dl;
};

static void
ltriop(Memimage *img, Rectangle screenr, Rectangle clipr, void *etc, int insave)
{
	Ltri *d;
	Memtriparam par;
	Rectangle r, area;
	Point delta;

	d = etc;
	delta = d->dl->delta;
	if(insave && d->dl->save == nil)
		return;
	par = d->par;
	par.dst = img;
	r = screenr;
	if(!rectclip(&r, clipr))
		return;
	area = rectaddpt(par.r, delta);
	if(!rectclip(&r, area))
		return;
	if(insave){
		/* the backing store is in dst's coordinates */
		memtridraw(&par, rectsubpt(r, delta), d->zoff);
		return;
	}
	par.v = d->sv;
	par.r = area;
	memtridraw(&par, r, subpt(d->zoff, delta));
}

void
memltriangles(Memimage *dst, Memimage *zbuf, Memimage *src, Point sp, Vertex *v, int n, u32int mode, int op)
{
	Ltri d;
	Memlayer *sl;
	Rectangle area;
	Point delta;
	int i;

	/* a layer as src is read from the screen or its backing store */
	sl = src->layer;
	if(sl != nil){
		if(sl->clear){
			sp = addpt(sp, sl->delta);
			src = sl->screen->image;
		}else{
			if(sl->save == nil)
				return;	/* refresh function makes this unworkable */
			memlhide(src, sl->screenr);
			src = sl->save;
		}
	}
	if(dst->layer == nil){
		memtriangles(dst, zbuf, src, sp, v, n, mode, op);
		return;
	}
	if(memtriarea(dst, v, n, &area) == 0)
		return;
	memsync(dst->layer->screen->image, dst->layer->screen->image->r, Mwrite);
	if(dst->layer->save != nil)
		memsync(dst->layer->save, dst->layer->save->r, Mwrite);
	if(zbuf != nil)
		memsync(zbuf, zbuf->r, Mwrite);
	memsync(src, src->r, Mread);
	d.dl = dst->layer;
	d.par.dst = dst;
	d.par.zbuf = zbuf;
	d.par.src = src;
	d.par.sp = sp;
	d.par.v = v;
	d.par.n = n;
	d.par.mode = mode;
	d.par.op = op;
	d.par.r = area;
	d.zoff = ZP;
	if(zbuf != nil)
		d.zoff = subpt(zbuf->r.min, dst->r.min);
	d.sv = malloc(n*sizeof(Vertex));
	if(d.sv == nil)
		return;
	delta = d.dl->delta;
	for(i=0; i<n; i++){
		d.sv[i] = v[i];
		d.sv[i].xy.x += 16*delta.x;
		d.sv[i].xy.y += 16*delta.y;
	}
	area = rectaddpt(area, delta);
	_memlayerop(ltriop, dst, area, area, &d);
	free(d.sv);
}
