#include <u.h>
#include <libc.h>
#include <draw.h>

static uchar*
putrect(uchar *a, Rectangle r)
{
	BPLONG(a, r.min.x);
	BPLONG(a+4, r.min.y);
	BPLONG(a+8, r.max.x);
	BPLONG(a+12, r.max.y);
	return a+4*4;
}

void
yuvdrawop(Image *dst, Rectangle r, Image *y, Image *u, Image *v, Rectangle sr, int flags, Drawop op)
{
	uchar *a;

	_setdrawop(dst->display, op);
	a = bufimage(dst->display, 1+4+4*4+3*4+4*4+4);
	if(a == nil)
		return;
	*a++ = 'V';
	BPLONG(a, dst->id);
	a = putrect(a+4, r);
	BPLONG(a, y->id);
	BPLONG(a+4, u->id);
	BPLONG(a+8, v->id);
	a = putrect(a+12, sr);
	BPLONG(a, flags);
}

void
yuvdraw(Image *dst, Rectangle r, Image *y, Image *u, Image *v, Rectangle sr, int flags)
{
	yuvdrawop(dst, r, y, u, v, sr, flags, SoverD);
}
