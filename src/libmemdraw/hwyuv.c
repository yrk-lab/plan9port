#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/* apart from hwtri.c, for a draw server with one of the two (mtl-tri.m) */
int
hwyuv(Memyuvparam *p, Rectangle r)
{
	USED(p);
	USED(r);
	return 0;	/* could not satisfy request */
}
