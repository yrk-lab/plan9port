#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/*
 * Apart from hwdraw.c, so that a draw server can define its own
 * hwtriangles (devdraw's gl-tri.c) and still take hwdraw from here.
 */
int
hwtriangles(Memtriparam *p)
{
	USED(p);
	return 0;	/* could not satisfy request */
}
