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
