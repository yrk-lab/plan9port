#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/* apart from yuv.c: devdraw has its own, as for memtridraw */
void
memyuvdraw(Memyuvparam *par, Rectangle clipr)
{
	memyuvsync(par, clipr);
	_memyuvdraw(par, clipr);
}
