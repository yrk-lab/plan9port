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

void
memsync(Memimage *i, Rectangle r, int mode)
{
	if(i != nil && i->data->hw != nil && memsynchook != nil)
		memsynchook(i, r, mode);
}
