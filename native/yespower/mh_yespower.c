/* Miners Haven miner: Havenite Yespower hash wrapper.
 * yespower 1.0, N=2048, r=32, personalization "Havenite/Yespower/v1" — identical
 * to the daemon's CBlockHeader::GetYespowerHash and the pool's yespowerhavenite. */
#include <stdint.h>
#include "yespower.h"

int mhyp_hash(const uint8_t *data, uint32_t len, uint8_t *out)
{
    static const yespower_params_t p = {
        YESPOWER_1_0, 2048, 32, (const uint8_t *)"Havenite/Yespower/v1", 20
    };
    return yespower_tls(data, len, &p, (yespower_binary_t *)out);
}
