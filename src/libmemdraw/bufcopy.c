#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/*
 * The raw copy of a buffer (depth) image, the one draw a buffer
 * allows: same descriptor, op S, opaque mask. A replicated 1×1
 * source clears.
 */

static int
wrap(int a, int n)
{
	a %= n;
	return a < 0 ? a+n : a;
}

/* fill n pixels of b bytes at dp with the pixel at sp */
static void
fill(uchar *dp, uchar *sp, int b, int n)
{
	u32int l, *lp;
	ushort s, *ss;

	switch(b){
	case 4:
		memmove(&l, sp, 4);
		for(lp=(u32int*)dp; n>0; n--)
			*lp++ = l;
		break;
	case 2:
		memmove(&s, sp, 2);
		for(ss=(ushort*)dp; n>0; n--)
			*ss++ = s;
		break;
	default:
		for(; n>0; n--, dp+=b)
			memmove(dp, sp, b);
		break;
	}
}

int
membufcopy(Memimage *dst, Rectangle r, Memimage *src, Point sp)
{
	Point d;
	int y, x, b, sx, sy;
	uchar *dp;

	if(dst->chan != src->chan || !(dst->flags&Fbuf) || !(src->flags&Fbuf))
		return -1;
	d = subpt(sp, r.min);
	if(!rectclip(&r, dst->r) || !rectclip(&r, dst->clipr))
		return 0;
	r = rectaddpt(r, d);
	if(!(src->flags&Frepl) && !rectclip(&r, src->r))
		return 0;
	if(!rectclip(&r, src->clipr))
		return 0;
	r = rectsubpt(r, d);
	if(hwbufcopy(dst, r, src, sp))
		return 0;
	memsync(dst, r, Mover);
	memsync(src, src->r, Mread);
	b = dst->depth/8;
	for(y=r.min.y; y<r.max.y; y++){
		dp = byteaddr(dst, Pt(r.min.x, y));
		if(!(src->flags&Frepl)){
			memmove(dp, byteaddr(src, Pt(r.min.x+d.x, y+d.y)), b*Dx(r));
			continue;
		}
		sy = src->r.min.y + wrap(y+d.y-src->r.min.y, Dy(src->r));
		if(Dx(src->r) == 1){
			fill(dp, byteaddr(src, Pt(src->r.min.x, sy)), b, Dx(r));
			continue;
		}
		for(x=r.min.x; x<r.max.x; x++, dp+=b){
			sx = src->r.min.x + wrap(x+d.x-src->r.min.x, Dx(src->r));
			memmove(dp, byteaddr(src, Pt(sx, sy)), b);
		}
	}
	return 0;
}
