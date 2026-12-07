#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

void
memtridraw(Memtriparam *par, Rectangle clipr, Point zoff)
{
	_memtridraw(par, clipr, zoff);
}
