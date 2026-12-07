#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>

void
memtriangles(Memimage *dst, Memimage *zbuf, Memimage *src, Point sp, Vertex *v, int n, u32int mode, int op)
{
	Memtriparam par;

	par.dst = dst;
	par.zbuf = zbuf;
	par.src = src;
	par.sp = sp;
	par.v = v;
	par.n = n;
	par.mode = mode;
	par.op = op;
	if(memtriarea(dst, v, n, &par.r) == 0)
		return;
	if(hwtriangles(&par))
		return;
	_memtriangles(&par);
}
