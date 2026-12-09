#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

/*
 * The CPU's copy of pixels a back end may keep elsewhere (memdraw(3)):
 * set by the back end, called by memdraw before it touches r of i.
 */
void	(*memsynchook)(Memimage*, Rectangle, int);
void	(*memfreehook)(Memdata*);

/*
 * Whether pixels the CPU writes must be put elsewhere too (X's
 * pixmaps): memdraw then writes them only through memimagedraw.
 */
int	(*memputshook)(Memimage*);

/*
 * A back end that draws a poly or a line's disc end itself (a GPU):
 * 1 when it took it. vert are in 1/2^fixshift of a pixel.
 */
int	(*memfillpolyhook)(Memimage*, Point*, int, int, Memimage*, int, int);
int	(*memdischook)(Memimage*, Rectangle, Memimage*, Memimage*, int);

int
memputs(Memimage *i)
{
	if(memputshook != nil)
		return memputshook(i);
	return i->X != nil;
}

void
memsync(Memimage *i, Rectangle r, int mode)
{
	if(i != nil && i->data->hw != nil && memsynchook != nil)
		memsynchook(i, r, mode);
}
