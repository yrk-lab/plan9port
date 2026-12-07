#include <u.h>
#include <libc.h>
#include <draw.h>

static char channames[] = "rgbkamxz";

/* the types a descriptor uses, as a bit mask; 0 if it is malformed */
static int
chantypes(u32int c)
{
	int t;

	for(t=0; c; c>>=8){
		if(TYPE(c) >= NChan || NBITS(c) > 8 || NBITS(c) <= 0)
			return 0;
		t |= 1<<TYPE(c);
	}
	return t;
}

/* colour and buffer types do not mix; x may pad either */
static int
chanmixed(int t)
{
	t &= ~(1<<CIgnore);
	return (t & ((1<<CDepth)-1)) && (t >> CDepth);
}

static int
chandepth(u32int c)
{
	int n, t;

	t = chantypes(c);
	if(t == 0 || chanmixed(t))
		return 0;
	for(n=0; c; c>>=8)
		n += NBITS(c);
	if(n==0 || (n>8 && n%8) || (n<8 && 8%n))
		return 0;
	return n;
}

int
isbufchan(u32int c)
{
	return (chantypes(c) >> CDepth) != 0;
}
char*
chantostr(char *buf, u32int cc)
{
	u32int c, rc;
	char *p;

	if(chandepth(cc) == 0)
		return nil;

	/* reverse the channel descriptor so we can easily generate the string in the right order */
	rc = 0;
	for(c=cc; c; c>>=8){
		rc <<= 8;
		rc |= c&0xFF;
	}

	p = buf;
	for(c=rc; c; c>>=8) {
		*p++ = channames[TYPE(c)];
		*p++ = '0'+NBITS(c);
	}
	*p = 0;

	return buf;
}

u32int
strtochan(char *s)
{
	char *p, *q;
	u32int c;
	int t, n;

	c = 0;
	p=s;
	while(*p && isspace((uchar)*p))
		p++;

	while(*p && !isspace((uchar)*p)){
		if((q = strchr(channames, p[0])) == nil)
			return 0;
		t = q-channames;
		if(p[1] < '0' || p[1] > '9')
			return 0;
		n = p[1]-'0';
		c = (c<<8) | __DC(t, n);
		p += 2;
	}
	if(chanmixed(chantypes(c)))
		return 0;
	return c;
}

int
chantodepth(u32int c)
{
	return isbufchan(c) ? 0 : chandepth(c);
}

int
buftodepth(u32int c)
{
	return isbufchan(c) ? chandepth(c) : 0;
}
