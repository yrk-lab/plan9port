#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/* a file of its own, so that a draw server can define it (hwtri.c) */
int
hwbufcopy(Memimage *dst, Rectangle r, Memimage *src, Point sp)
{
	USED(dst);
	USED(r);
	USED(src);
	USED(sp);
	return 0;
}
