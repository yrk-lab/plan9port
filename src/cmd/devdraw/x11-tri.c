#include <u.h>
#include "x11-inc.h"
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "x11-memdraw.h"

/*
 * Triangles into an image with an X pixmap: draw into the
 * in-memory bits, then put the area drawn back on the X server,
 * as memimagedraw does.
 */
void
memtridraw(Memtriparam *par, Rectangle clipr, Point zoff)
{
	_memtridraw(par, clipr, zoff);
	if(rectclip(&clipr, par->dst->r))
		_xputxdata(par->dst, clipr);
}
