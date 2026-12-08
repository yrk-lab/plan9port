#include <u.h>
#include "x11-inc.h"
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include <thread.h>
#include "x11-memdraw.h"

/*
 * Triangles into an image with an X pixmap: draw into the
 * in-memory bits, in bands of rows shared out among procs.
 * Bands touch disjoint pixels of dst and the depth buffer, so the
 * result is that of one _memtridraw.
 */

enum
{
	Minband	= 16,	/* rows */
	Minarea	= 64*64,	/* pixels: smaller areas are not split */
	Maxproc	= 16,
};

typedef struct Job Job;
struct Job
{
	Memtriparam	*par;
	Rectangle	r;
	Point	zoff;
	int	nband;
	int	h;	/* rows per band */
	int	next;
	Lock	lk;
};

static Channel	*jobc, *donec;
static int	nhelp;

static void
bands(Job *j)
{
	Rectangle r;
	int b;

	for(;;){
		lock(&j->lk);
		b = j->next++;
		unlock(&j->lk);
		if(b >= j->nband)
			return;
		r = j->r;
		r.min.y += b*j->h;
		if(r.min.y + j->h < r.max.y)
			r.max.y = r.min.y + j->h;
		_memtridraw(j->par, r, j->zoff);
	}
}

static void
helper(void *v)
{
	USED(v);
	for(;;){
		bands(recvp(jobc));
		sendul(donec, 1);
	}
}

/* one helper for each processor but this one; $NPROC overrides */
static void
helpers(void)
{
	char *s;
	int i, n;

	s = getenv("NPROC");
	n = s != nil ? atoi(s) : sysconf(_SC_NPROCESSORS_ONLN);
	free(s);
	if(n > Maxproc)
		n = Maxproc;
	nhelp = n > 1 ? n-1 : 0;
	jobc = chancreate(sizeof(void*), 0);
	donec = chancreate(sizeof(ulong), 0);
	for(i=0; i<nhelp; i++)
		proccreate(helper, nil, 256*1024);
}

/*
 * Whether the X server reads dst's pixmap: a window's screen image,
 * copied to the window, or a GREY1 image, a stipple for xdraw. Other
 * pixmaps are only ever written (the bits in memory are never behind
 * the server's, see _xgetxdata), so the area drawn need not be put.
 */
static int
onx(Memimage *dst)
{
	Xwin *w;

	if(dst->chan == GREY1)
		return 1;
	for(w=_x.windows; w!=nil; w=w->next)
		if(w->screenimage == dst)
			return 1;
	return 0;
}

void
memtridraw(Memtriparam *par, Rectangle clipr, Point zoff)
{
	static int started;
	Job j;
	int i, k, n;

	if(!started){
		started = 1;
		helpers();
	}
	n = Dy(clipr)/Minband;
	if(nhelp == 0 || n < 2 || Dx(clipr)*Dy(clipr) < Minarea)
		_memtridraw(par, clipr, zoff);
	else{
		if(n > 4*(nhelp+1))
			n = 4*(nhelp+1);
		memset(&j, 0, sizeof j);
		j.par = par;
		j.r = clipr;
		j.zoff = zoff;
		j.h = (Dy(clipr)+n-1)/n;
		j.nband = (Dy(clipr)+j.h-1)/j.h;
		k = nhelp < j.nband-1 ? nhelp : j.nband-1;
		for(i=0; i<k; i++)
			sendp(jobc, &j);
		bands(&j);
		for(i=0; i<k; i++)
			recvul(donec);
	}
	tridone(par->dst, clipr);
}

/* r of dst was drawn in memory, by memtridraw or hwtriangles */
void
tridone(Memimage *dst, Rectangle r)
{
	if(onx(dst) && rectclip(&r, dst->r)){
		memsync(dst, r, Mread);	/* drawn on the GPU */
		_xputxdata(dst, r);
	}
}
