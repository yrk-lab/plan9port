#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "tri.h"

/*
 * 192-bit two's complement integers for triangle setup (draw3d
 * doc/m2.md §4): sums of 64×64-bit products, and floor division
 * by a 64-bit divisor. Nothing wider is needed per pixel.
 */

void
wzero(Wide *w)
{
	memset(w, 0, sizeof *w);
}

/* w ± the 128-bit magnitude p[0..3] */
static void
wacc(Wide *w, u32int *p, int neg)
{
	uvlong t;
	int i;

	t = neg;	/* -p is ~p + 1 */
	for(i=0; i<Nwide; i++){
		if(neg)
			t += (uvlong)w->l[i] + (u32int)~(i < 4 ? p[i] : 0);
		else
			t += (uvlong)w->l[i] + (i < 4 ? p[i] : 0);
		w->l[i] = t;
		t >>= 32;
	}
}

/* w += a·b */
void
wmuladd(Wide *w, vlong a, vlong b)
{
	uvlong ua, ub, p00, p01, p10, p11, t;
	u32int p[4];
	int neg;

	neg = 0;
	ua = a;
	ub = b;
	if(a < 0){
		ua = -ua;
		neg ^= 1;
	}
	if(b < 0){
		ub = -ub;
		neg ^= 1;
	}
	p00 = (ua&0xFFFFFFFF)*(ub&0xFFFFFFFF);
	p01 = (ua&0xFFFFFFFF)*(ub>>32);
	p10 = (ua>>32)*(ub&0xFFFFFFFF);
	p11 = (ua>>32)*(ub>>32);
	p[0] = p00;
	t = (p00>>32) + (u32int)p01 + (u32int)p10;
	p[1] = t;
	t = (t>>32) + (p01>>32) + (p10>>32) + (u32int)p11;
	p[2] = t;
	p[3] = (t>>32) + (p11>>32);
	wacc(w, p, neg);
}

/* w += a */
void
waddv(Wide *w, vlong a)
{
	wmuladd(w, a, 1);
}

static int
nlz(u32int x)
{
	int n;

	if(x == 0)
		return 32;
	n = 0;
	if(x <= 0x0000FFFF){ n += 16; x <<= 16; }
	if(x <= 0x00FFFFFF){ n += 8; x <<= 8; }
	if(x <= 0x0FFFFFFF){ n += 4; x <<= 4; }
	if(x <= 0x3FFFFFFF){ n += 2; x <<= 2; }
	if(x <= 0x7FFFFFFF)
		n++;
	return n;
}

/*
 * u/v, u of m limbs, v of two with v[1] != 0: Knuth's algorithm D,
 * as Hacker's Delight writes it. Quotient in q[0..m-2], remainder in r.
 */
static void
divknuth(u32int *q, u32int *r, u32int *u, int m, u32int *v)
{
	u32int un[Nwide+1], vn[2];
	uvlong qhat, rhat, p, n;
	vlong t, k;
	int s, i, j;

	s = nlz(v[1]);
	vn[1] = s ? v[1]<<s | v[0]>>(32-s) : v[1];
	vn[0] = v[0]<<s;
	un[m] = s ? u[m-1]>>(32-s) : 0;
	for(i=m-1; i>0; i--)
		un[i] = s ? u[i]<<s | u[i-1]>>(32-s) : u[i];
	un[0] = u[0]<<s;
	for(j=m-2; j>=0; j--){
		n = (uvlong)un[j+2]<<32 | un[j+1];
		qhat = n/vn[1];
		rhat = n - qhat*vn[1];
		while(qhat >= 1ULL<<32 || qhat*vn[0] > (rhat<<32 | un[j])){
			qhat--;
			rhat += vn[1];
			if(rhat >= 1ULL<<32)
				break;
		}
		k = 0;
		for(i=0; i<2; i++){
			p = qhat*vn[i];
			t = (vlong)un[i+j] - k - (vlong)(p&0xFFFFFFFF);
			un[i+j] = t;
			k = (vlong)(p>>32) - (t>>32);
		}
		t = (vlong)un[j+2] - k;
		un[j+2] = t;
		q[j] = qhat;
		if(t < 0){
			q[j]--;
			p = 0;
			for(i=0; i<2; i++){
				p += (uvlong)un[i+j] + vn[i];
				un[i+j] = p;
				p >>= 32;
			}
			un[j+2] += p;
		}
	}
	r[0] = s ? un[0]>>s | un[1]<<(32-s) : un[0];
	r[1] = s ? un[1]>>s | un[2]<<(32-s) : un[1];
}

/*
 * Floor division by d > 0: w = q·d + r, 0 ≤ r < d.
 * q is returned modulo 2^64, which is all the stepping needs.
 */
void
wdiv(Wide *w, uvlong d, uvlong *qp, uvlong *rp)
{
	u32int u[Nwide], q[Nwide], v[2], r[2];
	uvlong t, qq, rr;
	int i, m, neg;

	neg = (w->l[Nwide-1]>>31) != 0;
	t = neg;
	for(i=0; i<Nwide; i++){
		t += neg ? (u32int)~w->l[i] : w->l[i];
		u[i] = t;
		t >>= 32;
	}
	for(m=Nwide; m>0 && u[m-1]==0; m--)
		;
	memset(q, 0, sizeof q);
	if((d>>32) == 0){
		rr = 0;
		for(i=m-1; i>=0; i--){
			t = rr<<32 | u[i];
			q[i] = t/d;
			rr = t%d;
		}
	}else if(m < 2){
		rr = u[0];
	}else{
		v[0] = d;
		v[1] = d>>32;
		divknuth(q, r, u, m, v);
		rr = (uvlong)r[1]<<32 | r[0];
	}
	qq = (uvlong)q[1]<<32 | q[0];
	if(neg){
		qq = -qq;
		if(rr != 0){
			qq--;
			rr = d - rr;
		}
	}
	*qp = qq;
	*rp = rr;
}
