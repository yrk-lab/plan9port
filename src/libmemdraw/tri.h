/*
 * Private to libmemdraw's triangle rasterizer ('T', draw3d).
 */

typedef struct Wide Wide;

enum
{
	Nwide	= 6,	/* 32-bit limbs: 192 bits */
};

struct Wide
{
	u32int	l[Nwide];
};

void	wzero(Wide*);
void	wmuladd(Wide*, vlong, vlong);
void	waddv(Wide*, vlong);
void	wdiv(Wide*, uvlong, uvlong*, uvlong*);

extern int	memtriexact;	/* tri.c: perspective exact at every pixel */
