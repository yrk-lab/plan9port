#include <u.h>
#include <libc.h>
#include <draw.h>

/*
 * Triangles ('T'). A list too long for one message is sent in
 * pieces of whole triangles; the deltas start again in each.
 */

enum
{
	Hdr	= 1+4+4+4+2*4+4+2,
	Maxv	= 7*5,	/* bytes of a vertex, at most */
};

/* field as a delta from *prev, in 1 to 5 bytes */
static uchar*
addfield(uchar *p, u32int *prev, u32int val)
{
	int d;

	d = val - *prev;
	*prev = val;
	if(d >= -(1<<6) && d < 1<<6)
		*p++ = d&0x7F;
	else if(d >= -(1<<13) && d < 1<<13){
		*p++ = 0x80 | (d>>8 & 0x3F);
		*p++ = d;
	}else if(d >= -(1<<20) && d < 1<<20){
		*p++ = 0xC0 | (d>>16 & 0x1F);
		*p++ = d>>8;
		*p++ = d;
	}else if(d >= -(1<<27) && d < 1<<27){
		*p++ = 0xE0 | (d>>24 & 0x0F);
		*p++ = d>>16;
		*p++ = d>>8;
		*p++ = d;
	}else{
		*p++ = 0xF0;
		*p++ = val>>24;
		*p++ = val>>16;
		*p++ = val>>8;
		*p++ = val;
	}
	return p;
}

int
trianglesop(Image *dst, Image *zbuf, Image *src, Point sp, Vertex *v, int n, ulong mode, Drawop op)
{
	Display *d;
	uchar *a, *t, *u;
	u32int f[7];
	int i, j, i0, max;

	if(n < 0 || n%3 != 0){
		werrstr("bad vertex count");
		return -1;
	}
	d = dst->display;
	max = d->bufsize - Hdr;
	t = malloc(max);
	if(t == nil)
		return -1;
	i = 0;
	do{
		u = t;
		memset(f, 0, sizeof f);
		/* whole triangles, while one more fits */
		for(i0=i; i<n && i+3-i0<=0xFFFF && u+3*Maxv<=t+max; )
			for(j=0; j<3; j++, i++){
				u = addfield(u, &f[0], v[i].xy.x);
				u = addfield(u, &f[1], v[i].xy.y);
				u = addfield(u, &f[2], v[i].z);
				u = addfield(u, &f[3], v[i].q);
				u = addfield(u, &f[4], v[i].uv.x);
				u = addfield(u, &f[5], v[i].uv.y);
				u = addfield(u, &f[6], v[i].c);
			}
		_setdrawop(d, op);
		a = bufimage(d, Hdr+(u-t));
		if(a == nil){
			free(t);
			return -1;
		}
		a[0] = 'T';
		BPLONG(a+1, dst->id);
		BPLONG(a+5, zbuf ? zbuf->id : 0);
		BPLONG(a+9, src->id);
		BPLONG(a+13, sp.x);
		BPLONG(a+17, sp.y);
		BPLONG(a+21, mode);
		BPSHORT(a+25, i-i0);
		memmove(a+Hdr, t, u-t);
	}while(i < n);
	free(t);
	return 0;
}

int
triangles(Image *dst, Image *zbuf, Image *src, Point sp, Vertex *v, int n, ulong mode)
{
	return trianglesop(dst, zbuf, src, sp, v, n, mode, SoverD);
}
