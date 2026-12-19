/* Miners Haven Miner: Havenite's Yespower (yespower 1.0, N=2048, r=32, personalization
 * "Havenite/Yespower/v1") over the 80-byte block header, exactly as the Havenite node's
 * CBlockHeader::GetYespowerHash(). Each mining thread keeps its own working memory. */
#include <stdlib.h>
#include "yespower.h"

static const yespower_params_t havn = {
    YESPOWER_1_0, 2048, 32, (const uint8_t *)"Havenite/Yespower/v1", 20
};

void *mh_yespower_havn_new(void)
{
    yespower_local_t *l = malloc(sizeof(*l));
    if (!l) return NULL;
    if (yespower_init_local(l)) { free(l); return NULL; }
    return l;
}

/* 0 on success */
int mh_yespower_havn(void *local, const uint8_t *in, size_t len, uint8_t *out32)
{
    return yespower((yespower_local_t *)local, in, len, &havn, (yespower_binary_t *)out32);
}

void mh_yespower_havn_free(void *local)
{
    if (!local) return;
    yespower_free_local((yespower_local_t *)local);
    free(local);
}

/* Korsh (KSH): Yespower 1.0, N=256, r=8, no personalization, over the 80-byte header. */
static const yespower_params_t korsh = {
    YESPOWER_1_0, 256, 8, NULL, 0
};

void *mh_yespower_korsh_new(void)
{
    yespower_local_t *l = malloc(sizeof(*l));
    if (!l) return NULL;
    if (yespower_init_local(l)) { free(l); return NULL; }
    return l;
}

int mh_yespower_korsh(void *local, const uint8_t *in, size_t len, uint8_t *out32)
{
    return yespower((yespower_local_t *)local, in, len, &korsh, (yespower_binary_t *)out32);
}

void mh_yespower_korsh_free(void *local)
{
    if (!local) return;
    yespower_free_local((yespower_local_t *)local);
    free(local);
}

/* MinotaurX (ObiDoge): Yespower 1.0, N=2048, r=8, personalization "et in arcadia ego" over a
 * 64-byte input. Used by the MinotaurX hash (native/sph/minotaurx.c). */
static const yespower_params_t minotaurx = {
    YESPOWER_1_0, 2048, 8, (const uint8_t *)"et in arcadia ego", 17
};

void mh_yespower_minotaurx(const void *in, void *out32)
{
    yespower_tls((const uint8_t *)in, 64, &minotaurx, (yespower_binary_t *)out32);
}
